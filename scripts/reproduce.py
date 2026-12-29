#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
reproduce.py -- 答辩现场重放: 用三元组复现历史模型并评估

三元组 = 数据集版本 + 训练配置 + 代码版本
用法: python reproduce.py --version v1_feedback
流程: 校验 manifest -> 按 train.json 重新训练 -> 在锁定测试集评估 -> 与历史账本比对
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_eval as te  # noqa: E402


def main():
    """按三元组打印血缘、按需重训，并在锁定测试集重放评估与账本比对。

    --no-retrain 仅重放评估，用于答辩现场快速核对历史指标（默认 v1_feedback）。
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v1_feedback")
    ap.add_argument("--no-retrain", action="store_true", help="仅重放评估, 不重训")
    args = ap.parse_args()
    v = args.version

    # 三元组凭据：manifest 标识数据集版本，train.json 同时提供训练配置与 code_version
    mf = ROOT / "data" / "versions" / v / "manifest.json"
    cfg = json.loads((ROOT / "configs" / "train.json").read_text(encoding="utf-8"))
    m = json.loads(mf.read_text(encoding="utf-8"))
    print("三元组:")
    print("  数据集版本:", m["version"], "父版本:", m["parent"],
          "策略:", m["strategy"], "样本:", m["stats"]["total"])
    print("  训练配置:", {k: cfg[k] for k in ("seed", "epochs", "imgsz", "batch", "lr0", "base_weights")})
    print("  代码版本:", cfg["code_version"])

    if not args.no_retrain:
        # 重训: 若 v0 用官方权重, v1+ 从父版本权重继续微调 (与 pipeline 一致)
        parent = m.get("parent")
        init = f"models/{parent}/best.pt" if parent and (ROOT / "models" / parent / "best.pt").exists() \
            else cfg["base_weights"]
        print("  从", init, "微调")
        te.train(v, init=init)

    # 只在物理隔离的 locked_test 上评估；重放结果与账本差值 < 0.02 视为一致
    ev = te.evaluate(v)
    print("  锁定测试集重放评估:", json.dumps(ev, ensure_ascii=False))
    ledger = json.loads((ROOT / "results" / "evolution_ledger.json").read_text(encoding="utf-8"))
    hist = next((r for r in ledger if r["version"] == v), None)
    if hist:
        print("  历史账本 mAP50:", hist["mAP50"],
              "重放 mAP50:", ev["mAP50"],
              "一致:", abs(hist["mAP50"] - ev["mAP50"]) < 0.02)


if __name__ == "__main__":
    main()
