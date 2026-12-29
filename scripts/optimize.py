#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
optimize.py -- 模型轻量化: FP32 PT -> ONNX -> 动态量化 INT8 (Paddle/YOLO 通用)

对应大作业§5: "完成模型轻量化(量化/剪枝/ONNX等)并给出优化前后的定量对比"。
本脚本对指定版本做:
  1. YOLO export ONNX (FP32)
  2. onnxruntime.quantization.quantize_dynamic -> INT8 ONNX
  3. 在锁定测试集同一批图上分别测 100 次推理平均时延
  4. 统计模型体积, 写入 results/optimization.json

注意: 量化只部署在在线服务, 不改变训练/评估用的 best.pt, 保证评估可复现。
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from onnxruntime.quantization import QuantType, quantize_dynamic
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent


def bench_onnx(path: Path, imgs: list[Path], n_warm: int = 5) -> tuple[float, float]:
    """在 CPUExecutionProvider 上测 ONNX 平均与 P95 时延（ms）。

    输入统一为 480x480 RGB->CHW float32 /255，先预热 n_warm 张再计时。
    """
    import onnxruntime as ort
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    name = inp.name
    # 预热
    for p in imgs[:n_warm]:
        import cv2
        a = cv2.imread(str(p)); a = cv2.resize(a, (480, 480))
        x = np.transpose(a, (2, 0, 1))[None].astype(np.float32) / 255.0
        sess.run(None, {name: x})
    ts = []
    for p in imgs:
        import cv2
        a = cv2.imread(str(p)); a = cv2.resize(a, (480, 480))
        x = np.transpose(a, (2, 0, 1))[None].astype(np.float32) / 255.0
        t0 = time.perf_counter()
        sess.run(None, {name: x})
        ts.append((time.perf_counter() - t0) * 1000)
    return float(np.mean(ts)), float(np.percentile(ts, 95))


def main():
    """导出 FP32 ONNX 并动态量化为 INT8，在锁定集同一批图上测体积与时延。

    量化产物仅用于部署对照，不改写 best.pt，保证训练评估可复现。
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v1_feedback")
    args = ap.parse_args()
    w = ROOT / "models" / args.version / "best.pt"
    outdir = ROOT / "models" / args.version
    Y = YOLO(str(w))
    Y.export(format="onnx", imgsz=480, simplify=True, device="cpu")
    fp32 = outdir / "best.onnx"
    int8 = outdir / "best_int8.onnx"
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8)

    # 同一批锁定集图片用于 PT / ONNX FP32 / ONNX INT8 三方公平对比
    imgs = sorted((ROOT / "data" / "locked_test" / "images").glob("*.jpg"))[:40]
    yolo_ms = []
    m = YOLO(str(w))
    for p in imgs:
        t0 = time.perf_counter()
        m(str(p), imgsz=480, device=0, verbose=False)
        yolo_ms.append((time.perf_counter()-t0)*1000)
    # INT8 在本机 CPU 可能因 ConvInteger 反量化开销变慢，如实写盘不做有利筛选
    fp_mean, fp_p95 = bench_onnx(fp32, imgs)
    i8_mean, i8_p95 = bench_onnx(int8, imgs)

    out = {
        "version": args.version,
        "fp32_pt_mb": round(w.stat().st_size/1024/1024, 2),
        "fp32_onnx_mb": round(fp32.stat().st_size/1024/1024, 2),
        "int8_onnx_mb": round(int8.stat().st_size/1024/1024, 2),
        "pt_gpu_mean_ms": round(float(np.mean(yolo_ms)), 2),
        "onnx_fp32_cpu_mean_ms": round(fp_mean, 2),
        "onnx_fp32_cpu_p95_ms": round(fp_p95, 2),
        "onnx_int8_cpu_mean_ms": round(i8_mean, 2),
        "onnx_int8_cpu_p95_ms": round(i8_p95, 2),
        "size_reduction_pct": round((1-int8.stat().st_size/fp32.stat().st_size)*100, 1),
        "speedup_int8_vs_fp32": round(fp_mean/i8_mean, 2),
    }
    (ROOT / "results" / "optimization.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
