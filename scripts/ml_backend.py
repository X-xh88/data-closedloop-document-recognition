#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ml_backend.py -- Label Studio ML Backend 兼容预测后端

实现 Label Studio ML Backend 协议:
  GET  /health       -> {"status": "UP"}
  POST /predict      -> {"predictions": [{"result": [...], "score": float}]}
  POST /setup        -> 版本切换 (加载指定模型版本)

标注员打开任务时, 前端自动调用 /predict, 框已画好, 只做改错。
本后端同时提供 /stats 用于统计预标注采纳率 (量化预标注价值)。
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from PIL import Image
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
app = FastAPI(title="ClosedLoop ML Backend")

CURRENT_VERSION = os.environ.get("MODEL_VERSION", "v0_cold")
_model = None


def get_model():
    global _model
    p = MODELS / CURRENT_VERSION / "best.pt"
    if not p.exists():
        # 回退: 若未训练完成, 用官方预训练权重演示协议
        p = Path("yolov8n.pt")
    _model = YOLO(str(p))
    return _model


@app.get("/health")
def health():
    return {"status": "UP", "model_version": CURRENT_VERSION}


@app.post("/setup")
async def setup(req: Request):
    global CURRENT_VERSION, _model
    body = await req.json()
    CURRENT_VERSION = body.get("model_version", CURRENT_VERSION)
    _model = get_model()
    return {"loaded": CURRENT_VERSION}


@app.post("/predict")
async def predict(req: Request):
    """
    Label Studio ML Backend 标准入参: {"tasks": [{"data": {"image": "<url>"}}]}
    出参: {"predictions": [{"result": [...], "score": ...}]}
    """
    body = await req.json()
    tasks = body.get("tasks", [])
    out = []
    model = get_model()
    for task in tasks:
        data = task.get("data", {})
        img_url = data.get("image", "")
        # 兼容: 本地路径 / base64 / http URL 由标注平台提供
        if img_url.startswith("data:image"):
            img = Image.open(io.BytesIO(base64.b64decode(img_url.split(",", 1)[1])))
        else:
            # 直接从本地 images 目录按 image_id 取 (离线演示)
            iid = data.get("image_id", Path(img_url).stem)
            p = ROOT / "data" / "raw" / "images" / f"{iid}.jpg"
            img = Image.open(p) if p.exists() else Image.new("RGB", (480, 640), "white")
        results = []
        r = model(np.asarray(img), imgsz=480, verbose=False)[0]
        if r.boxes is not None:
            for box, conf, cls in zip(r.boxes.xyxy.cpu().numpy(),
                                      r.boxes.conf.cpu().numpy(),
                                      r.boxes.cls.cpu().numpy()):
                x1, y1, x2, y2 = [float(v) for v in box]
                results.append({
                    "type": "rectangle", "from_name": "bbox", "to_name": "image",
                    "value": {"x": float(x1 / img.width * 100),
                              "y": float(y1 / img.height * 100),
                              "width": float((x2 - x1) / img.width * 100),
                              "height": float((y2 - y1) / img.height * 100),
                              "rectanglelabels": [["item", "price", "qty", "total"][int(cls)]]},
                    "score": float(conf),
                })
        score = float(np.mean([x["score"] for x in results])) if results else 0.0
        out.append({"result": results, "score": score, "model_version": CURRENT_VERSION})
    return JSONResponse({"predictions": out})


@app.get("/stats")
def stats():
    p = ROOT / "results" / "prelabel_stats.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=9090)
    args = ap.parse_args()
    uvicorn.run(app, host="0.0.0.0", port=args.port)
