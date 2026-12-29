#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
dataset_versioning.py -- 数据集版本化与数据契约实现

核心职责 (对应大作业"数据资产化"与"数据契约"要求):
  1. 划分: 冷启动集 / 候选池 / 锁定测试集, 测试集一经划分永不参与训练与调参;
  2. 快照: 每个训练版本 snapshot 时写入 manifest.json, 含
       - 版本id / 父版本 / 样本列表(含sha256) / 来源构成统计 / 难样本分布;
  3. 选样: 实现 feedback (按模型不确定性+错误类型优先) 与 random 两种策略,
       保证对照实验在同一预算下比较, 分离"选样策略"的贡献。

数据契约三元组: 数据集版本 + 训练配置 + 代码版本 => 可复现历史模型。
本文件产出的数据集快照即三元组中的第一项。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
VER = ROOT / "data" / "versions"
LOCKED = ROOT / "data" / "locked_test"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest() -> list[dict]:
    return json.loads((RAW / "manifest.json").read_text(encoding="utf-8"))


def split(seed: int = 2026, n_cold: int = 30, n_test: int = 120) -> None:
    """一次性划分, 结果写入 split.json; 重复调用同 seed 结果不变。"""
    rng = random.Random(seed)
    items = [m["image_id"] for m in load_manifest()]
    rng.shuffle(items)
    plan = {
        "seed": seed,
        "cold_start": items[:n_cold],
        "candidate_pool": items[n_cold:n_cold + len(items) - n_cold - n_test],
        "locked_test": items[len(items) - n_test:],
    }
    (RAW / "split.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    # 锁定测试集单独复制一份物理隔离目录, 训练脚本只从 versions/ 读取, 杜绝误用
    (LOCKED / "images").mkdir(parents=True, exist_ok=True)
    (LOCKED / "labels").mkdir(parents=True, exist_ok=True)
    for iid in plan["locked_test"]:
        shutil.copy(RAW / "images" / f"{iid}.jpg", LOCKED / "images" / f"{iid}.jpg")
        shutil.copy(RAW / "labels" / f"{iid}.txt", LOCKED / "labels" / f"{iid}.txt")
    print(f"split done: cold={n_cold} candidate={len(plan['candidate_pool'])} test={n_test}")


def _write_yolo_data_yaml(root: Path, name: str) -> None:
    # 使用绝对路径, 避免 ultralytics 相对 cwd 解析导致找不到数据 (已踩坑)
    yaml = (
        f"path: {root.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "nc: 4\n"
        "names: ['item','price','qty','total']\n"
    )
    (root / name).write_text(yaml, encoding="utf-8")


def snapshot(version: str, ids: list[str], parent: str | None,
             strategy: str, added: list[str] | None = None) -> dict:
    """生成一个数据集版本快照: 目录含 images/{train,val}, labels/{train,val}, manifest。"""
    meta = {m["image_id"]: m for m in load_manifest()}
    plan = json.loads((RAW / "split.json").read_text(encoding="utf-8"))
    # val 固定用冷启动集中 6 张, 所有版本一致 => 可比
    val_ids = plan["cold_start"][:6]
    train_ids = [i for i in ids if i not in val_ids]

    d = VER / version
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    for iid in train_ids:
        shutil.copy(RAW / "images" / f"{iid}.jpg", d / "images" / "train" / f"{iid}.jpg")
        shutil.copy(RAW / "labels" / f"{iid}.txt", d / "labels" / "train" / f"{iid}.txt")
    for iid in val_ids:
        shutil.copy(RAW / "images" / f"{iid}.jpg", d / "images" / "val" / f"{iid}.jpg")
        shutil.copy(RAW / "labels" / f"{iid}.txt", d / "labels" / "val" / f"{iid}.txt")
    _write_yolo_data_yaml(d, "data.yaml")

    # 审计统计: 来源构成 + 难样本类型分布 + 成像条件覆盖
    stats = {
        "total": len(ids),
        "train": len(train_ids),
        "val": len(val_ids),
        "source_composition": dict(Counter(meta[i]["source"] for i in ids)),
        "hard_type_distribution": dict(Counter(meta[i]["hard_type"] for i in ids)),
        "light_coverage": dict(Counter(meta[i]["light"] for i in ids)),
        "angle_coverage": dict(Counter(meta[i]["angle"] for i in ids)),
        "background_coverage": dict(Counter(meta[i]["background"] for i in ids)),
    }
    manifest = {
        "version": version,
        "parent": parent,
        "strategy": strategy,
        "seed": 2026,
        "added_ids": added or [],
        "stats": stats,
        "samples": [
            {"id": i, "sha256": sha256(RAW / "images" / f"{i}.jpg"),
             "meta": meta[i]}
            for i in ids
        ],
    }
    (d / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"snapshot {version}: {stats['total']} samples, hard={stats['hard_type_distribution']}")
    return manifest


def select_feedback(candidate_ids: list[str], scores_path: Path, budget: int) -> list[str]:
    """
    反馈选样策略: 依据 v_prev 模型在候选池上的不确定性 (1-maxconf) 与
    错误类型标签, 优先选择"模型最可能错"的样本。
    scores.json 格式: {image_id: {"maxconf": float, "nbox": int, "err_type": str}}
    评分: uncertain=1-maxconf; 漏检倾向 = nbox<4 额外加权; hard_type 加权。
    """
    meta = {m["image_id"]: m for m in load_manifest()}
    scores = json.loads(scores_path.read_text(encoding="utf-8"))
    ranked = []
    for iid in candidate_ids:
        s = scores.get(iid, {"maxconf": 1.0, "nbox": 4})
        uncertain = 1.0 - float(s.get("maxconf", 1.0))
        miss_penalty = 0.25 if int(s.get("nbox", 4)) < 4 else 0.0
        hard_bonus = 0.20 if meta[iid]["hard_type"] != "none" else 0.0
        ranked.append((uncertain + miss_penalty + hard_bonus, iid))
    ranked.sort(reverse=True)
    return [i for _, i in ranked[:budget]]


def select_random(candidate_ids: list[str], seed: int, budget: int) -> list[str]:
    """对照策略: 同预算纯随机选样, 用于分离'选样策略'贡献。"""
    rng = random.Random(seed)
    pool = list(candidate_ids)
    rng.shuffle(pool)
    return pool[:budget]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--op", choices=["split", "snapshot"], default="split")
    args = ap.parse_args()
    if args.op == "split":
        split()
    else:
        raise SystemExit("use import snapshot() / select_*() from pipeline")


if __name__ == "__main__":
    main()
