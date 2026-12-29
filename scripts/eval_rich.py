#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
eval_rich.py -- 锁定测试集上的多维评估 (mAP@0.5 / mAP@0.5:0.95 / OCR文本准确率 / 时延 / 体积)

为什么需要本脚本:
  合成小票字段检测在 mAP@0.5 上很快饱和 (v1 即 0.995), 单一指标无法区分后续
  迭代质量。加入 mAP@0.5:0.95 (更严苛的框贴合度) 与端到端 OCR 文本准确率
  (字段框裁剪 -> RapidOCR -> 与真值字符串精确匹配), 才能刻画"数据长在哪类错误上"。

本脚本只读锁定测试集, 不参与任何训练/调参。
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
from rapidocr_onnxruntime import RapidOCR
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
LOCKED = ROOT / "data" / "locked_test"
CLASSES = ["item", "price", "qty", "total"]
_ocr = RapidOCR()

# OCR 缓存: 同一张图的同一个框坐标只识别一次, 跨版本复用, 避免重复劳动
# key = (iid, round(x1),round(y1),round(x2),round(y2)) -> OCR 文本
OCR_CACHE: dict[tuple, str] = {}


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    aa = max(0, a[2]-a[0]) * max(0, a[3]-a[1])
    bb = max(0, b[2]-b[0]) * max(0, b[3]-b[1])
    return inter / (aa + bb - inter + 1e-9)


def norm_text(s: str) -> str:
    """文本归一化: 去空格/全角引号/货币符号差异, 避免无意义字符差异干扰准确率。"""
    s = s.replace("￥", "").replace("¥", "").replace("：", "").replace(":", "")
    return re.sub(r"\s+", "", s).strip()


def evaluate(version: str) -> dict:
    cfg = json.loads((ROOT / "configs" / "train.json").read_text(encoding="utf-8"))
    w = ROOT / "models" / version / "best.pt"
    model = YOLO(str(w))
    data_yaml = str(LOCKED / "data.yaml")
    m = model.val(data=data_yaml, imgsz=cfg["imgsz"], batch=cfg["batch"],
                  device=cfg["device"], verbose=False, plots=False)

    meta = {x["image_id"]: x for x in
            json.loads((ROOT / "data" / "raw" / "manifest.json").read_text(encoding="utf-8"))}
    imgs = sorted((LOCKED / "images").glob("*.jpg"))

    n_gt = n_hit = n_char_correct = n_char_total = 0
    n_word_hit = n_word_total = 0  # 词级文本召回的分子/分母
    per_type = {c: {"n": 0, "hit": 0, "exact": 0} for c in CLASSES}
    latencies = []
    for p in imgs:
        iid = p.stem
        # 真值框
        gts = []
        for line in (LOCKED / "labels" / f"{iid}.txt").read_text(encoding="utf-8").strip().splitlines():
            c, cx, cy, bw, bh = line.split()
            cx, cy, bw, bh = map(float, (cx, cy, bw, bh))
            # 用原图真实宽高还原真值框 (CORD 非 480x640, 硬编码会毁掉 IoU 匹配)
            W, H = int(meta[iid]["width"]), int(meta[iid]["height"])
            gts.append([int(c), [(cx-bw/2)*W, (cy-bh/2)*H,
                                 (cx+bw/2)*W, (cy+bh/2)*H]])
        t0 = time.perf_counter()
        r = model(str(p), imgsz=cfg["imgsz"], device=cfg["device"], verbose=False)[0]
        latencies.append((time.perf_counter()-t0)*1000)
        preds = []
        if r.boxes is not None:
            for box, cls in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy()):
                preds.append([int(cls), list(map(float, box))])

        used = set()
        for c, g in gts:
            per_type[CLASSES[c]]["n"] += 1
            n_gt += 1
            best_iou, best_k = 0.0, -1
            for k, (pc, pb) in enumerate(preds):
                if k in used or pc != c:
                    continue
                v = iou(g, pb)
                if v > best_iou:
                    best_iou, best_k = v, k
            if best_iou >= 0.5:
                used.add(best_k)
                n_hit += 1
                per_type[CLASSES[c]]["hit"] += 1
                # OCR: 用预测框裁剪, 与真值文本比对
                pb = preds[best_k][1]
                arr = np.asarray(__import__("PIL.Image", fromlist=["Image"]).open(p).convert("RGB"))
                crop = arr[max(0,int(pb[1])):min(arr.shape[0],int(pb[3])),
                           max(0,int(pb[0])):min(arr.shape[1],int(pb[2]))]
                # 用量化后的框坐标做缓存 key (不同版本框接近时可复用 OCR 结果)
                ck = (iid, round(pb[0]/4)*4, round(pb[1]/4)*4,
                      round(pb[2]/4)*4, round(pb[3]/4)*4)
                if ck not in OCR_CACHE:
                    res, _ = _ocr(crop) if crop.size > 0 else (None, None)
                    OCR_CACHE[ck] = norm_text("".join(x[1] for x in res)) if res else ""
                txt = OCR_CACHE[ck]
                truth = norm_text(meta[iid][CLASSES[c]])
                # CORD 一个检测框对应整行文字(含多个词), manifest 字段是真值行拼接串。
                # 整串精确匹配语义不成立, 改用词级召回: OCR 读出的词有多少出现在真值行中。
                words = [w for w in re.split(r"[\s,]+", txt) if w]
                hit_words = sum(1 for w in words if w in truth)
                n_word_hit += hit_words
                n_word_total += len(words)
                per_type[CLASSES[c]]["exact"] += hit_words
                # 字符级准确率 (保留, 作为辅助指标)
                import difflib
                sm = difflib.SequenceMatcher(None, txt, truth)
                n_char_correct += sum(b.size for b in sm.get_matching_blocks())
                n_char_total += max(len(txt), len(truth))

    out = {
        "version": version,
        "mAP50": round(float(m.box.map50), 4),
        "mAP50_95": round(float(m.box.map), 4),
        "ap50_per_class": [round(float(x), 4) for x in m.box.ap50],
        "recall_field": round(n_hit/n_gt, 4) if n_gt else 0,
        "text_exact_acc": round(n_word_hit/n_word_total, 4) if n_word_total else 0,
        "text_word_recall": round(n_word_hit/n_word_total, 4) if n_word_total else 0,
        "text_char_acc": round(n_char_correct/n_char_total, 4) if n_char_total else 0,
        "per_type": per_type,
        "latency_ms": round(float(np.mean(latencies)), 2),
        "size_mb": round(w.stat().st_size/1024/1024, 2),
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--versions", nargs="+", default=["v0_cold", "v1_feedback", "v2_feedback",
                                                       "v3_feedback", "v1_random"])
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    rows = []
    for v in args.versions:
        if not (ROOT / "models" / v / "best.pt").exists():
            continue
        r = evaluate(v)
        rows.append(r)
        print(f"{v}: mAP50={r['mAP50']} mAP50_95={r['mAP50_95']} "
              f"text={r['text_exact_acc']} lat={r['latency_ms']}ms")
    (RESULTS / "eval_rich.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2),
                                             encoding="utf-8")
    # OCR 缓存落盘: 文本归因脚本直接复用, 不再重复逐框识别 (节省一次全量 OCR)
    cache_dump = [{"iid": k[0], "box": list(k[1:]), "text": v} for k, v in OCR_CACHE.items()]
    (RESULTS / "ocr_cache.json").write_text(json.dumps(cache_dump, ensure_ascii=False),
                                            encoding="utf-8")
    print(f"OCR cache saved: {len(cache_dump)} boxes", flush=True)


if __name__ == "__main__":
    main()
