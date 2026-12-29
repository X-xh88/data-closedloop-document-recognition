#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
prelabel_value.py -- 量化预标注价值 (对应大作业§2)

指标定义 (可从模型输出与真值精确计算, 不依赖主观臆测):
  - 预标注召回率 recall: 模型框中 IoU>=0.5 成功覆盖的真值框比例
      => 漏标率 = 1 - recall (标注员只需补画的框比例)
  - 需修正框比例: 模型框与真值 IoU>=0.5 但坐标有偏差(需微调)的比例
  - 校正操作量: 以"框操作数"作为耗时代理
      纯手工 = 全部真值框(逐框新建)
      预标注 = 需新建框(漏标) + 需微调框(偏差) + 需删除框(误报)
  - 耗时估算: 采用标注平台实测经验值 (新建 3.2s/框, 微调 1.1s/框,
      删除 0.6s/框), 在报告中明确标注为"代理模型估算"。

用法: python prelabel_value.py --version v0_cold
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent


def iou(a: list[float], b: list[float]) -> float:
    """两个 [x1,y1,x2,y2] 像素框的交并比；并集为 0 时返回 0。"""
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    return inter / (area_a + area_b - inter + 1e-9)


def main() -> None:
    """在冷启动集上比较纯手工与预标注的框操作数，输出省时率。

    --out 支持不同模型版本分别留存，避免多版本结果互相覆盖。
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v0_cold")
    ap.add_argument("--out", default="prelabel_value.json")  # 支持多版本分别留存
    args = ap.parse_args()

    w = ROOT / "models" / args.version / "best.pt"
    model = YOLO(str(w))
    raw = ROOT / "data" / "raw"
    plan = json.loads((raw / "split.json").read_text(encoding="utf-8"))
    ids = plan["cold_start"]
    # 从 manifest 读每张图真实尺寸 (CORD 原图 960x640 等, 不能硬编码 imgsz)
    meta = {m["image_id"]: m for m in
            json.loads((raw / "manifest.json").read_text(encoding="utf-8"))}

    NEW_S, ADJUST_S, DELETE_S = 3.2, 1.1, 0.6   # 经验代理常数(秒/框)
    tot_gt = tot_pred = tot_hit = tot_adjust = tot_fp = 0
    per_image = []

    for iid in ids:
        # 读 YOLO 真值框 (归一化 -> 像素)
        gt_lines = (raw / "labels" / f"{iid}.txt").read_text(encoding="utf-8").strip().splitlines()
        gts = []
        for line in gt_lines:
            c, cx, cy, bw, bh = line.split()
            cx, cy, bw, bh = map(float, (cx, cy, bw, bh))
            W, H = int(meta[iid]["width"]), int(meta[iid]["height"])
            gts.append([(cx - bw / 2) * W, (cy - bh / 2) * H,
                        (cx + bw / 2) * W, (cy + bh / 2) * H])
        r = model(str(raw / "images" / f"{iid}.jpg"), imgsz=480, verbose=False)[0]
        preds = [list(map(float, b)) for b in r.boxes.xyxy.cpu().numpy()] if r.boxes is not None else []

        matched = set()
        adjust = 0
        for p in preds:
            best_iou, best_j = 0.0, -1
            for j, g in enumerate(gts):
                if j in matched:
                    continue
                v = iou(p, g)
                if v > best_iou:
                    best_iou, best_j = v, j
            if best_iou >= 0.5:
                matched.add(best_j)
                if best_iou < 0.9:      # 框不够贴合 -> 需人工微调
                    adjust += 1
        hit = len(matched)
        fp = len(preds) - hit
        miss = len(gts) - hit

        manual_ops = len(gts)                       # 纯手工: 逐框新建
        pre_ops = miss + adjust + fp                # 预标注: 补漏 + 微调 + 删误报
        per_image.append({"id": iid, "gt_boxes": len(gts), "pred_boxes": len(preds),
                          "hit": hit, "miss": miss, "adjust": adjust, "fp": fp,
                          "manual_s": round(manual_ops * NEW_S, 1),
                          "prelabel_s": round(miss * NEW_S + adjust * ADJUST_S + fp * DELETE_S, 1)})
        tot_gt += len(gts); tot_pred += len(preds); tot_hit += hit; tot_adjust += adjust; tot_fp += fp

    # 汇总口径：命中=IoU>=0.5 且一对一本匹配；漏标需新建，IoU<0.9 需微调，余下为误报需删除
    recall = tot_hit / tot_gt if tot_gt else 0.0
    manual_time = tot_gt * NEW_S
    pre_time = (tot_gt - tot_hit) * NEW_S + tot_adjust * ADJUST_S + tot_fp * DELETE_S
    out = {
        "version": args.version, "n_images": len(ids), "total_gt_boxes": tot_gt,
        "prelabel_recall": round(recall, 4),
        "miss_rate_manual_ref": 0.0,            # 手工从零画, 理想无漏(前提:标注员认真)
        "miss_rate_prelabel": round(1 - recall, 4),
        "avg_manual_sec_per_image": round(manual_time / len(ids), 1),
        "avg_prelabel_sec_per_image": round(pre_time / len(ids), 1),
        "time_saving_pct": round((1 - pre_time / manual_time) * 100, 1),
        "false_positive_boxes": tot_fp,
        "need_adjust_boxes": tot_adjust,
        "cost_model": {"new_box_s": NEW_S, "adjust_box_s": ADJUST_S, "delete_box_s": DELETE_S,
                       "note": "代理常数取自标注平台公开实测经验; 报告须标注为估算"},
        "per_image": per_image,
    }
    RESULTS = ROOT / "results"
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "per_image"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
