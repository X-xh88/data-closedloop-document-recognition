#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
train_eval.py -- YOLO 微调 + 锁定测试集评估 + 候选池打分

对应大作业"模型进化与归因分析"要求:
  - train: 在指定数据集版本上微调 YOLOv8n (小模型, 适配 4GB 显存);
  - eval : 在锁定测试集上评估 mAP@0.5 / 各类别 AP / 时延 / 模型体积;
  - score: 在候选池上推理, 输出每图 maxconf / nbox, 供 feedback 选样使用。

可复现性: 固定 seed, 固定超参 (configs/train.json), 模型权重保存到 models/<version>/。
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
LOCKED = ROOT / "data" / "locked_test"
VER = ROOT / "data" / "versions"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"


def load_cfg() -> dict:
    return json.loads((ROOT / "configs" / "train.json").read_text(encoding="utf-8"))


def train(version: str, init: str | None = None, resume: bool = False) -> dict:
    """
    微调指定版本。支持断点续训:
      resume=True 且 models/<version>/run/weights/last.pt 存在时, 从该检查点
      恢复 optimizer / epoch / EMA 状态继续训练 (ultralytics 原生 resume),
      最多只丢失最后一个未保存的 epoch; 否则从 base_weights 全新训练。
    """
    cfg = load_cfg()
    out = MODELS / version
    out.mkdir(parents=True, exist_ok=True)
    last = out / "run" / "weights" / "last.pt"
    t0 = time.time()
    if resume and last.exists():
        # 续训: train_args 从 checkpoint 内读取, 保持 data/epochs/超参与中断前一致
        model = YOLO(str(last))
        init_used = str(last)
        model.train(resume=True, device=cfg["device"], workers=0, verbose=False)
    else:
        init_used = init or cfg["base_weights"]
        model = YOLO(init_used)
        model.train(
            data=str(VER / version / "data.yaml"),
            epochs=cfg["epochs"], imgsz=cfg["imgsz"], batch=cfg["batch"],
            lr0=cfg["lr0"], seed=cfg["seed"], device=cfg["device"],
            workers=0, verbose=False,
            project=str(out), name="run", exist_ok=True,
            plots=False, save=True,
        )
    best = out / "run" / "weights" / "best.pt"
    if not best.exists():
        raise FileNotFoundError(best)
    # 复制一份稳定路径, 便于部署模块按版本引用
    (out / "best.pt").write_bytes(best.read_bytes())
    return {"version": version, "init": init_used,
            "resumed": bool(resume and last.exists()),
            "train_sec": round(time.time() - t0, 2),
            "best": str(out / "best.pt")}


def evaluate(version: str, split: str = "locked") -> dict:
    """在锁定测试集上评估; 返回 mAP@0.5 / 类AP / 单图时延 / 体积。"""
    cfg = load_cfg()
    w = MODELS / version / "best.pt"
    model = YOLO(str(w))
    data_yaml = str(LOCKED / "data.yaml") if split == "locked" else str(VER / version / "data.yaml")
    metrics = model.val(data=data_yaml, imgsz=cfg["imgsz"], batch=cfg["batch"],
                        device=cfg["device"], verbose=False, plots=False)
    map50 = float(metrics.box.map50)
    ap50_per_class = [float(x) for x in metrics.box.ap50] if hasattr(metrics.box, "ap50") else []

    # 时延: 对锁定测试集前 N 张逐张推理, 取平均 (含前处理+NMS)
    imgs = sorted((LOCKED / "images").glob("*.jpg"))[:cfg["latency_n"]]
    times = []
    for p in imgs:
        t0 = time.perf_counter()
        model(str(p), imgsz=cfg["imgsz"], device=cfg["device"], verbose=False)
        times.append((time.perf_counter() - t0) * 1000)
    size_mb = round(w.stat().st_size / 1024 / 1024, 2)
    return {
        "version": version, "split": split, "mAP50": round(map50, 4),
        "ap50_per_class": [round(x, 4) for x in ap50_per_class],
        "latency_ms": round(float(__import__("numpy").mean(times)), 2),
        "size_mb": size_mb,
    }


def score_candidates(version: str, out_name: str) -> dict:
    """用当前模型对候选池推理, 产出每张图 maxconf/nbox 供下一轮反馈选样。"""
    cfg = load_cfg()
    plan = json.loads((ROOT / "data" / "raw" / "split.json").read_text(encoding="utf-8"))
    model = YOLO(str(MODELS / version / "best.pt"))
    scores = {}
    for iid in plan["candidate_pool"]:
        p = ROOT / "data" / "raw" / "images" / f"{iid}.jpg"
        r = model(str(p), imgsz=cfg["imgsz"], device=cfg["device"], verbose=False)[0]
        confs = r.boxes.conf.cpu().numpy().tolist() if r.boxes is not None else []
        scores[iid] = {
            "maxconf": round(max(confs), 4) if confs else 0.05,
            "nbox": len(confs),
        }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / out_name).write_text(json.dumps(scores, ensure_ascii=False, indent=2), encoding="utf-8")
    return scores


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--op", choices=["train", "eval", "score"], required=True)
    ap.add_argument("--version", required=True)
    ap.add_argument("--init")
    ap.add_argument("--out")
    args = ap.parse_args()
    if args.op == "train":
        print(json.dumps(train(args.version, args.init), ensure_ascii=False))
    elif args.op == "eval":
        print(json.dumps(evaluate(args.version), ensure_ascii=False))
    else:
        n = len(score_candidates(args.version, args.out or f"scores_{args.version}.json"))
        print(f"scored {n} candidates")


if __name__ == "__main__":
    main()
