#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
pipeline.py -- 断点续传驱动的闭环迭代编排器

设计要点 (随时可取消、重启不丢数据):
  1. 每个原子步骤 (选样 / 快照 / 训练 / 评估 / 打分 / 账本) 完成后立即写盘 state,
     进程在任意时刻被 kill, 重启后从未完成的步骤继续, 已完成步骤直接跳过 (幂等)。
  2. 阶段判定同时看 state 记录与磁盘产物 (manifest.json / best.pt / scores_*.json),
    state 丢了也能从磁盘产物反推, 避免重复训练或选样漂移。
  3. 训练支持从 models/<ver>/run/weights/last.pt 续训 (见 train_eval.train),
     中断最多损失一个未保存 epoch。
  4. v2 被中断时快照已生成, 重启复用其 manifest 的 added_ids, 不重新选样,
     保证数据集版本不变 (可复现三元组的第一项稳定)。

用法: python pipeline.py --stage all | rounds | control | ledger [--budget 60]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import dataset_versioning as dv
import train_eval as te

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
VER = ROOT / "data" / "versions"


def _state() -> dict:
    p = RESULTS / "pipeline_state.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _save_state(s: dict) -> None:
    # 原子写: 先写临时文件再替换, 防止 kill 时写坏 state
    import os
    RESULTS.mkdir(parents=True, exist_ok=True)
    p = RESULTS / "pipeline_state.json"
    tmp = RESULTS / ".pipeline_state.tmp"
    tmp.write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, p)


def _plan() -> dict:
    return json.loads((dv.RAW / "split.json").read_text(encoding="utf-8"))


def _manifest(version: str) -> dict | None:
    """读取磁盘 manifest; 不存在返回 None。用于从产物反推版本状态。"""
    p = VER / version / "manifest.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _manifest_ids(version: str) -> list[str] | None:
    """从磁盘 manifest 反推版本样本 id; 不存在返回 None。"""
    man = _manifest(version)
    return [s["id"] for s in man["samples"]] if man else None


def _train_complete(version: str) -> bool:
    """训练是否真正完成: 稳定权重 best.pt 存在, 且 results.csv 跑满 epochs。"""
    w = MODELS / version / "best.pt"
    csv = MODELS / version / "run" / "results.csv"
    if not w.exists() or not csv.exists():
        return False
    epochs = te.load_cfg()["epochs"]
    rows = [l for l in csv.read_text(encoding="utf-8").splitlines() if l.strip()]
    return len(rows) >= epochs  # 含表头


def ensure_version(version: str, parent: str | None, strategy: str,
                   add_ids: list[str] | None = None, budget: int = 60,
                   score_parent: str | None = None) -> dict:
    """
    幂等地把一个版本推进到 '已打分' 终态。每一步完成即写盘。
    返回该版本的 state 条目。
    """
    state = _state()
    plan = _plan()
    st = dict(state.get(version, {}))

    # --- 阶段 1: 选样 + 快照 ---
    disk_ids = _manifest_ids(version)
    if disk_ids is not None:
        # 快照已存在 (含被中断版本的磁盘产物): 复用其样本与 added_ids, 绝不重新选样
        man = _manifest(version) or {}
        st["ids"] = disk_ids
        st["added"] = man.get("added_ids", add_ids or [])
        st["parent"] = man.get("parent", parent)
        st["strategy"] = man.get("strategy", strategy)
    else:
        prior = set(state.get(parent, {}).get("ids", plan["cold_start"])) if parent else set()
        if add_ids is None:
            if strategy == "feedback":
                # 反馈轮: 排除所有已用样本, 保证每轮新增样本不重复
                used = set()
                for v in state.values():
                    used.update(v.get("ids", []))
                pool = [i for i in plan["candidate_pool"]
                        if i not in used and i not in prior]
                scores = RESULTS / f"scores_{score_parent or parent}.json"
                add_ids = dv.select_feedback(pool, scores, budget)
            else:
                # 对照轮: 与 v1_feedback 面对完全相同的候选池 (只排除冷启动),
                # 唯一变量是选样策略, 否则对照实验失去可比性
                pool = [i for i in plan["candidate_pool"] if i not in prior]
                add_ids = dv.select_random(pool, 2026, budget)
        ids = sorted(prior | set(add_ids))
        dv.snapshot(version, ids, parent, strategy, added=add_ids)
        st = {"ids": ids, "added": add_ids, "parent": parent, "strategy": strategy}
    st.setdefault("parent", parent)
    st.setdefault("strategy", strategy)
    state[version] = st
    _save_state(state)

    # --- 阶段 2: 训练 (支持续训) ---
    if "train" not in st or not _train_complete(version):
        resume = (MODELS / version / "run" / "weights" / "last.pt").exists()
        if st.get("train") and _train_complete(version):
            pass  # state 与磁盘一致, 无需训练
        else:
            print(f"[train] {version}: {'resume from last.pt' if resume else 'fresh'}", flush=True)
            tr = te.train(version, resume=resume)
            st["train"] = tr
            state[version] = st
            _save_state(state)  # 训练一结束立刻落盘

    # --- 阶段 3: 锁定测试集评估 ---
    if "eval" not in st:
        print(f"[eval]  {version}: locked test", flush=True)
        ev = te.evaluate(version)
        st["eval"] = ev
        state[version] = st
        _save_state(state)

    # --- 阶段 4: 候选池打分 (供下一轮选样) ---
    score_file = RESULTS / f"scores_{version}.json"
    if not score_file.exists():
        print(f"[score] {version}: candidate pool", flush=True)
        te.score_candidates(version, f"scores_{version}.json")
    _save_state(state)
    return st


def rounds(budget: int = 60) -> None:
    state = _state()
    plan = _plan()
    if "v0_cold" not in state:
        # v0 的权重与快照通常已由 setup 生成; 若 state 缺失则补齐评估与打分
        if _train_complete("v0_cold") and _manifest_ids("v0_cold"):
            st = {"ids": _manifest_ids("v0_cold"), "added": [], "parent": None,
                  "strategy": "cold_start",
                  "train": {"version": "v0_cold", "train_sec": 0,
                            "best": str(MODELS / "v0_cold" / "best.pt")}}
            state["v0_cold"] = st
            _save_state(state)
    for version in ("v0_cold",):
        if version in state:
            ensure_version(version, None, "cold_start", add_ids=[],
                           budget=budget, score_parent=version)

    for rnd, parent in enumerate(["v0_cold", "v1_feedback", "v2_feedback"], start=1):
        ver = f"v{rnd}_feedback"
        st = ensure_version(ver, parent, "feedback", budget=budget,
                            score_parent=parent)
        print(f"[round {rnd}] {ver}: mAP50={st['eval']['mAP50']}", flush=True)


def control(budget: int = 60) -> None:
    st = ensure_version("v1_random", "v0_cold", "random", budget=budget,
                        score_parent="v0_cold")
    print(f"[control] v1_random: mAP50={st['eval']['mAP50']}", flush=True)


def ledger() -> None:
    state = _state()
    rows = []
    for v in ["v0_cold", "v1_feedback", "v2_feedback", "v3_feedback", "v1_random"]:
        if v not in state or "eval" not in state[v]:
            continue
        ev = state[v]["eval"]
        rows.append({"version": v, "data_version": v, "strategy": state[v]["strategy"],
                     "n_samples": len(state[v]["ids"]), "mAP50": ev["mAP50"],
                     "ap50_per_class": ev["ap50_per_class"],
                     "latency_ms": ev["latency_ms"], "size_mb": ev["size_mb"]})
    for i, r in enumerate(rows):
        r["delta_mAP50"] = round(r["mAP50"] - rows[i - 1]["mAP50"], 4) if i else 0.0
    (RESULTS / "evolution_ledger.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(rows, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["rounds", "control", "ledger", "all"], default="all")
    ap.add_argument("--budget", type=int, default=60)
    args = ap.parse_args()
    if args.stage in ("rounds", "all"):
        rounds(args.budget)
    if args.stage in ("control", "all"):
        control(args.budget)
    if args.stage in ("ledger", "all"):
        ledger()
