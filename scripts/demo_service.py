#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
demo_service.py -- 现场演示脚本: 一次识别 + 一次错误上报 + 一次回流任务生成

通过 HTTP 调用在线服务 (默认 http://localhost:8000), 完整复现答辩演示流程,
并把每一步的输入输出写入 results/demo_trace.json 作为证据。
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
BASE = "http://localhost:8000"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=BASE)
    # 默认使用真实 CORD 小票，避免历史合成图文件名（syn_*）造成演示歧义
    ap.add_argument("--image", default=str(ROOT / "data" / "locked_test" / "images" / "cord_0002.jpg"))
    args = ap.parse_args()

    trace = {"steps": [], "ts": time.time()}
    img = Path(args.image)
    if not img.exists():
        img = sorted((ROOT / "data" / "locked_test" / "images").glob("*.jpg"))[0]

    # Step 0: 服务状态 & 版本
    v = requests.get(args.base + "/api/version", timeout=10).json()
    trace["steps"].append({"step": "version", "out": v})

    # Step 1: 识别
    with open(img, "rb") as f:
        r = requests.post(args.base + "/api/recognize", files={"file": (img.name, f)},
                          timeout=60).json()
    trace["steps"].append({"step": "recognize",
                           "in": {"image": img.name},
                           "out": {"version": r["version"], "latency_ms": r["latency_ms"],
                                   "detections": [{k: d[k] for k in ("cls", "conf", "box", "text")}
                                                  for d in r["detections"]],
                                   "image_id": r["image_id"]}})
    print("[1] 识别:", r["version"], len(r["detections"]), "框", r["latency_ms"], "ms")

    # Step 2: 错误上报 (模拟用户标记"错字")
    fb = {"image_id": r["image_id"], "prediction": r["detections"], "mark": "有误",
          "error_type": "错字", "corrected_text": "Chicken HCC 1Pcs"}
    res = requests.post(args.base + "/api/feedback", json=fb, timeout=10).json()
    trace["steps"].append({"step": "feedback", "in": fb, "out": res})
    print("[2] 上报:", res)

    # Step 2b: 重复上报 -> 验证去重
    res2 = requests.post(args.base + "/api/feedback", json=fb, timeout=10).json()
    trace["steps"].append({"step": "feedback_duplicate", "out": res2})
    print("[2b] 重复上报去重:", res2.get("dedup"))

    # Step 3: 待处理统计 & 队列 (回流任务生成)
    st = requests.get(args.base + "/api/stats", timeout=10).json()
    q = requests.get(args.base + "/api/queue", timeout=10).json()
    trace["steps"].append({"step": "reflow", "out": {"stats": st,
                           "top_task": q["items"][0] if q["items"] else None}})
    print("[3] 待处理:", st["pending"], "队列任务:", q["items"][0]["task_id"] if q["items"] else "none")

    (ROOT / "results" / "demo_trace.json").write_text(
        json.dumps(trace, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
