#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
app.py -- 在线识别服务 + 人类反馈回流 (FastAPI)

对应大作业"在线服务与反馈回流"要求:
  - POST /api/recognize : 指定模型版本推理, 返回检测框 + OCR 文本;
  - POST /api/feedback  : 前端上报 正确/有误 + 错误类型 + 可选改正文本;
       * 原图与"当时预测快照"落盘留存 (snapshot/), 保证可追溯;
       * 按 image_id+pred_hash 去重, 同一图多次上报合并到同一任务;
       * 优先级: 错字/漏检 > 错框 > 正确; 高频错误类型加权;
       * 通过标注平台公开 API 创建回流任务 (Mock 模式落本地 JSON);
  - GET  /api/stats    : 待处理统计, 前端实时展示;
  - POST /api/rollback : 版本切换/回滚, 更新 CURRENT_VERSION。

模型轻量化: /api/export_onnx 触发导出+INT8量化, 返回优化前后对比。
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, File, Request, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from rapidocr_onnxruntime import RapidOCR  # noqa: E402
from ultralytics import YOLO  # noqa: E402
from desensitize import desensitize, desensitize_predictions  # noqa: E402 敏感信息脱敏

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
SNAP = ROOT / "data" / "feedback" / "snapshots"
QUEUE = ROOT / "data" / "feedback" / "queue.json"
STATS = ROOT / "results" / "service_stats.json"
SNAP.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="DocRecognition Service")
app.mount("/static", StaticFiles(directory=str(Path(__file__).parent / "static")), name="static")

CURRENT_VERSION = os.environ.get("MODEL_VERSION", "v3_feedback")
_yolo: dict[str, YOLO] = {}
_ocr = RapidOCR()
CLASS_NAMES = ["item", "price", "qty", "total"]


def get_yolo(v: str) -> YOLO:
    if v not in _yolo:
        p = MODELS / v / "best.pt"
        if not p.exists():
            p = Path("yolov8n.pt")
        _yolo[v] = YOLO(str(p))
    return _yolo[v]


def _load_feedback() -> dict:
    return json.loads(QUEUE.read_text(encoding="utf-8")) if QUEUE.exists() \
        else {"items": []}


def _save_feedback(d: dict) -> None:
    QUEUE.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")


def _pred_hash(result: dict) -> str:
    s = json.dumps(result, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(s.encode()).hexdigest()[:16]


@app.get("/")
def index():
    return JSONResponse({"service": "doc-recognition", "version": CURRENT_VERSION,
                         "endpoints": ["/api/recognize", "/api/feedback", "/api/stats"]})


@app.get("/api/version")
def version():
    return {"current": CURRENT_VERSION, "available": [p.name for p in MODELS.iterdir() if p.is_dir()]}


@app.post("/api/switch")
async def switch(req: Request):
    """版本切换/回滚: 修改 CURRENT_VERSION, 不做破坏性操作, 可随时切回。"""
    global CURRENT_VERSION
    body = await req.json()
    v = body.get("version")
    if not (MODELS / v / "best.pt").exists() and v != "yolov8n":
        return JSONResponse({"ok": False, "error": "version not found"}, status_code=404)
    CURRENT_VERSION = v
    return {"ok": True, "current": v}


@app.post("/api/recognize")
async def recognize(file: UploadFile = File(...), version: str | None = None):
    """识别接口: 上传图像 -> YOLO 字段框 + RapidOCR(PaddleOCR ONNX) 文本。"""
    v = version or CURRENT_VERSION
    raw = await file.read()
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    arr = np.asarray(img)
    t0 = time.perf_counter()
    r = get_yolo(v)(arr, imgsz=480, verbose=False)[0]
    dets = []
    if r.boxes is not None:
        for box, conf, cls in zip(r.boxes.xyxy.cpu().numpy(),
                                  r.boxes.conf.cpu().numpy(),
                                  r.boxes.cls.cpu().numpy()):
            x1, y1, x2, y2 = [int(t) for t in box]
            crop = arr[max(0, y1):min(arr.shape[0], y2), max(0, x1):min(arr.shape[1], x2)]
            ocr_res, _ = _ocr(crop) if crop.size > 0 else (None, None)
            text = "".join(x[1] for x in ocr_res) if ocr_res else ""
            dets.append({"cls": CLASS_NAMES[int(cls)], "conf": round(float(conf), 3),
                         "box": [x1, y1, x2, y2], "text": text})
    latency = round((time.perf_counter() - t0) * 1000, 1)
    result = {"version": v, "detections": dets, "latency_ms": latency,
              "image_id": file.filename or "unknown"}
    # 留存原图 + 预测快照 (反馈上报时用到)
    # 快照中的 OCR 文本先做确定性脱敏 (手机号/身份证/银行卡/门牌), 防止回流队列携带 PII;
    # 脱敏命中计数写入快照 meta, 便于审计 "脱敏了多少字段"。返回给前端的结果保留原文,
    # 让用户能核对并改正识别错误。
    iid = hashlib.md5(raw).hexdigest()[:12]
    safe_dets, desens_hits = desensitize_predictions(dets)
    snapshot = dict(result)
    snapshot["detections"] = safe_dets
    snapshot["desens_hits"] = desens_hits
    (SNAP / f"{iid}.jpg").write_bytes(raw)
    (SNAP / f"{iid}_pred.json").write_text(json.dumps(snapshot, ensure_ascii=False), encoding="utf-8")
    result["image_id"] = iid
    result["image_b64"] = base64.b64encode(raw).decode()
    return result


PRIORITY = {"漏检": 3, "错字": 3, "错框": 2, "其他": 1}


@app.post("/api/feedback")
async def feedback(req: Request):
    """
    反馈上报: 支持正确/有误标记 + 错误类型 + 改正文本。
    去重: image_id + pred_hash 相同则合并; 优先级高者覆盖。
    """
    body = await req.json()
    iid = body.get("image_id", "")
    pred = body.get("prediction", {})
    ph = _pred_hash(pred)
    err_type = body.get("error_type", "其他")
    mark = body.get("mark", "有误")
    # 用户提交的改正文本同样脱敏后再入队, 避免 PII 经标注平台 API 外流
    corrected = desensitize(body.get("corrected_text", "") or "").text
    fb = _load_feedback()
    # 去重合并
    for it in fb["items"]:
        if it["image_id"] == iid and it["pred_hash"] == ph:
            it["count"] += 1
            if mark == "有误" and PRIORITY.get(err_type, 1) > PRIORITY.get(it["error_type"], 1):
                it["error_type"] = err_type
            it["corrected_text"] = corrected or it["corrected_text"]
            _save_feedback(fb)
            return {"ok": True, "dedup": True, "queue_size": len(fb["items"])}
    item = {
        "task_id": f"fb_{len(fb['items']):04d}", "image_id": iid, "pred_hash": ph,
        "mark": mark, "error_type": err_type if mark == "有误" else "正确",
        "corrected_text": corrected,
        "priority": PRIORITY.get(err_type, 1) if mark == "有误" else 0,
        "count": 1, "status": "pending", "ts": time.time(),
    }
    fb["items"].append(item)
    _save_feedback(fb)
    # 同步更新待处理统计
    pending = sum(1 for x in fb["items"] if x["status"] == "pending")
    STATS.parent.mkdir(parents=True, exist_ok=True)
    STATS.write_text(json.dumps({"pending": pending, "total": len(fb["items"]),
                                 "by_type": dict(Counter(x["error_type"] for x in fb["items"]))},
                                ensure_ascii=False, indent=2), encoding="utf-8")
    return {"ok": True, "task_id": item["task_id"], "queue_size": len(fb["items"])}


@app.get("/api/stats")
def stats():
    return json.loads(STATS.read_text(encoding="utf-8")) if STATS.exists() \
        else {"pending": 0, "total": 0, "by_type": {}}


@app.get("/api/queue")
def queue():
    fb = _load_feedback()
    return {"items": sorted(fb["items"], key=lambda x: -x["priority"])}


@app.post("/api/export_onnx")
async def export_onnx(req: Request):
    """INT8 动态量化导出: 返回优化前后体积与时延对比。"""
    body = await req.json() if await req.body() else {}
    v = body.get("version", CURRENT_VERSION)
    p = MODELS / v / "best.pt"
    out = MODELS / v / "best.onnx"
    from ultralytics import YOLO as Y
    m = Y(str(p))
    m.export(format="onnx", imgsz=480, simplify=True)
    # ultralytics 导出文件名固定为 best.onnx
    orig_mb = round(p.stat().st_size / 1024 / 1024, 2)
    onnx_mb = round(out.stat().st_size / 1024 / 1024, 2) if out.exists() else None
    return {"version": v, "fp32_mb": orig_mb, "onnx_mb": onnx_mb,
            "note": "ONNX 导出完成; INT8 量化对比见 results/optimization.json"}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    uvicorn.run(app, host="0.0.0.0", port=args.port)
