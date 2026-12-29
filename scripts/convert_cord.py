#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
convert_cord.py -- 把 CORD-v2 真实小票数据集转换为本项目的 YOLO + OCR 字段格式

CORD-v2 实际 schema（已实测 parquet）:
  - image            : dict {bytes: JPEG, path: ...}
  - ground_truth     : JSON 字符串, 解析后键为
      valid_line[]   : 每个文本行 {words:[{quad:{x1..y4}, text, is_key, row_id}],
                                   category: 'menu.nm' 等行级类别}
      gt_parse       : {menu:{nm,num,cnt,price,itemsubtotal}, sub_total:{...}, total:{...}}
      meta, roi, repeating_symbol, dontcare

4 类字段体系（跟随 CORD 原生语义, 不伪造 shop/date）:
  - item   <- menu.nm / menu.sub.nm
  - price  <- menu.price / menu.unitprice / menu.sub.price
  - qty    <- menu.cnt / menu.sub.cnt / menu.num
  - total  <- total.total_price / total.cashprice / sub_total.subtotal_price

为什么不用原来的 shop/date/amount/item:
  CORD 是餐厅小票, 标注里没有店名与日期字段。强行把 menu.num 当 shop、
  menu.cnt 当 date 属于语义造假, 答辩经不起追问。真实数据必须跟随真实类别。
  这一变更涉及全项目类别名, 见 docs/ 报告 §3.1 的说明。

设计取舍（答辩要讲）:
  1. CORD 是英文/印尼语小票, 但为真实拍照（倾斜/反光/热敏纸褪色）, 比合成数据
     更能验证闭环在真实噪声下的行为。中文场景可后续换 SCID 跑同一管线。
  2. 词框 quad 取轴对齐外接矩形, 与 YOLO 标签兼容。同一行多词合并为一个框。
  3. 每类取所有同类框的并集外接矩形作为一个字段区域, 与"每类一框"契约一致。
  4. source 统一为 "public", manifest.source_composition 真实反映公开数据来源。
  5. hard_type/light/angle/background 由图像统计启发式标注, 供选样与审计, 非人工真值。

用法:
    python convert_cord.py --src data/cord --out data/raw --max 0
"""
from __future__ import annotations

import argparse
import io
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

CLASSES = ["item", "price", "qty", "total"]
CLASS2ID = {c: i for i, c in enumerate(CLASSES)}

# CORD 行级 category -> 本项目 4 类字段
CAT2CLASS = {
    "menu.nm": "item", "menu.sub.nm": "item", "menu.etc": "item",
    "menu.price": "price", "menu.unitprice": "price", "menu.sub.price": "price",
    "menu.discountprice": "price", "menu.itemsubtotal": "price",
    "menu.cnt": "qty", "menu.sub.cnt": "qty", "menu.num": "qty",
    "total.total_price": "total", "total.cashprice": "total",
    "total.changeprice": "total", "total.creditcardprice": "total",
    "total.menuqty_cnt": "total", "total.total_etc": "total",
    "sub_total.subtotal_price": "total", "sub_total.tax_price": "total",
    "sub_total.discount_price": "total", "sub_total.service_price": "total",
    "sub_total.etc": "total",
}


def gt_fields(gt: dict) -> dict[str, str]:
    """从 gt_parse 结构化字段兜底补齐文本（不补框, 避免伪造定位真值）。"""
    out: dict[str, str] = {}
    gp = gt.get("gt_parse") or {}
    if not isinstance(gp, dict):
        return out
    menu = gp.get("menu") or {}
    if isinstance(menu, dict):
        if menu.get("nm"):
            out["item"] = str(menu["nm"])
        if menu.get("cnt"):
            out["qty"] = str(menu["cnt"])
        if menu.get("price"):
            out["price"] = str(menu["price"])
    total = gp.get("total") or {}
    if isinstance(total, dict) and total.get("total_price"):
        out["total"] = str(total["total_price"])
    sub = gp.get("sub_total") or {}
    if isinstance(sub, dict):
        if sub.get("subtotal_price"):
            out.setdefault("total", str(sub["subtotal_price"]))
        if sub.get("tax_price"):
            out.setdefault("price", str(sub["tax_price"]))
    return out


def quad_bbox(q) -> tuple[float, float, float, float] | None:
    """CORD quad 是 dict{x1,y1,...,x4,y4} -> 轴对齐外接矩形。"""
    if not isinstance(q, dict):
        return None
    try:
        xs = [float(q[f"x{i}"]) for i in range(1, 5)]
        ys = [float(q[f"y{i}"]) for i in range(1, 5)]
    except (KeyError, TypeError, ValueError):
        return None
    return min(xs), min(ys), max(xs), max(ys)


def estimate_conditions(arr: np.ndarray) -> dict:
    """图像统计启发式估计成像条件（非人工真值）。"""
    gray = arr.mean(axis=2)
    brightness, contrast = float(gray.mean()), float(gray.std())
    if brightness < 90:
        light = "dim"
    elif brightness > 200:
        light = "bright"
    elif contrast < 35:
        light = "glare"
    else:
        light = "normal"
    gx = np.abs(np.diff(gray.astype(np.float32), axis=1)).mean()
    gy = np.abs(np.diff(gray.astype(np.float32), axis=0)).mean()
    ratio = gx / (gy + 1e-6)
    angle = 12 if ratio > 1.6 else (-12 if ratio < 0.65 else 0)
    hard_type = "none" if contrast > 45 else "boxshift"
    return {"light": light, "angle": angle, "background": "thermal",
            "hard_type": hard_type}


def convert_row(row: dict, idx: int, out: Path) -> dict | None:
    """把单条 CORD parquet 记录转换为图像、YOLO 标签与字段真值 meta。

    长边超过 960 时等比缩放，词框同步按 sx/sy 缩放后再按图像尺寸归一化；
    返回 None 表示该行缺图、缺真值或无有效字段，直接跳过。
    """
    img_spec = row.get("image") or {}
    raw = img_spec.get("bytes") if isinstance(img_spec, dict) else None
    gt_raw = row.get("ground_truth")
    if not raw or not gt_raw:
        return None
    try:
        gt = json.loads(gt_raw) if isinstance(gt_raw, str) else gt_raw
        img = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        return None
    w, h = img.size
    scale = min(1.0, 960 / max(w, h))
    if scale < 1.0:
        img = img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
        sw, sh = img.size
    else:
        sw, sh = w, h
    sx, sy = sw / w, sh / h

    boxes: dict[str, list[tuple[float, float, float, float]]] = {c: [] for c in CLASSES}
    texts: dict[str, list[str]] = {c: [] for c in CLASSES}
    for line in (gt.get("valid_line") or []):
        cls = CAT2CLASS.get(str(line.get("category", "")))
        if not cls:
            continue
        for word in (line.get("words") or []):
            b = quad_bbox(word.get("quad"))
            if b is None:
                continue
            x1, y1, x2, y2 = b
            boxes[cls].append((x1 * sx, y1 * sy, x2 * sx, y2 * sy))
            if word.get("text"):
                texts[cls].append(str(word["text"]))

    fallback = gt_fields(gt)
    for cls in CLASSES:
        if not texts[cls] and fallback.get(cls):
            texts[cls] = [fallback[cls]]
    if not any(texts[c] for c in CLASSES):
        return None

    # 稳定 id 由转换顺序确定（seed 固定则集合稳定），落盘 JPEG 供训练与标注共用
    img_id = f"cord_{idx:04d}"
    img.save(out / "images" / f"{img_id}.jpg", quality=92)

    # 每类取同类全部词框的并集外接矩形，归一化到 [0,1]，与 data.yaml 的 4 类一一对应
    label_lines = []
    for cls in CLASSES:
        if not boxes[cls]:
            continue
        x1 = max(0.0, min(sw - 1, min(b[0] for b in boxes[cls])))
        y1 = max(0.0, min(sh - 1, min(b[1] for b in boxes[cls])))
        x2 = max(1.0, min(sw, max(b[2] for b in boxes[cls])))
        y2 = max(1.0, min(sh, max(b[3] for b in boxes[cls])))
        if x2 <= x1 or y2 <= y1:
            continue
        cx, cy = (x1 + x2) / 2 / sw, (y1 + y2) / 2 / sh
        bw, bh = (x2 - x1) / sw, (y2 - y1) / sh
        label_lines.append(f"{CLASS2ID[cls]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    (out / "labels" / f"{img_id}.txt").write_text("\n".join(label_lines) + "\n", encoding="utf-8")

    # meta 进入 manifest.json：四类真值文本 + 原图尺寸 + 成像条件启发式标签
    meta = {
        "image_id": img_id,
        "source": "public",
        "item": " ".join(texts["item"])[:120],
        "price": " ".join(texts["price"])[:40],
        "qty": " ".join(texts["qty"])[:40],
        "total": " ".join(texts["total"])[:40],
        "width": sw, "height": sh,
        **estimate_conditions(np.asarray(img)),
    }
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/cord")
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--max", type=int, default=0)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    root = Path(__file__).resolve().parent.parent
    src = Path(args.src) if Path(args.src).is_absolute() else root / args.src
    out = Path(args.out) if Path(args.out).is_absolute() else root / args.out
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)

    import pyarrow.parquet as pq
    parquets = sorted(src.rglob("*.parquet"))
    if not parquets:
        raise SystemExit(f"no parquet under {src}")

    manifest, rng = [], random.Random(args.seed)
    for pqf in parquets:
        rows = pq.read_table(pqf).to_pylist()
        rng.shuffle(rows)
        for row in rows:
            if args.max and len(manifest) >= args.max:
                break
            m = convert_row(row, len(manifest), out)
            if m:
                manifest.append(m)
        if args.max and len(manifest) >= args.max:
            break

    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
    print(f"converted {len(manifest)} -> {out}")
    print("source:", dict(Counter(m["source"] for m in manifest)))
    print("hard_type:", dict(Counter(m["hard_type"] for m in manifest)))
    print("fields present:", dict(Counter(c for m in manifest for c in CLASSES if m[c])))


if __name__ == "__main__":
    main()
