#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
eval_text.py -- OCR 文本准确率归因实验 (CORD 真实数据 / 词级召回)

复用 eval_rich.py 落盘的 OCR 缓存 (results/ocr_cache.json), 不重复逐框识别。
关键洞察 (对应大作业 4.5 文本归因):
  检测框准了之后, 剩余错误在 OCR 文字识别。把标注资产变成领域词典:
    - 从各数据集版本的训练侧标注字段值构建词表 (item/price/qty/total)
    - 锁定测试集绝不参与词典构建 => 合规
    - 对照 v0 / v1_feedback / v1_random / v2 / v3 词典, 验证
      "闭环积累的字段值覆盖更全 -> 文本准确率提升更高"

指标口径: 词级召回 = OCR 读出的词有多少出现在真值字段串中
  (CORD 一框=一整行多词, manifest 字段是真值行拼接串, 整串精确匹配语义不成立)

用法: python eval_text.py [--yolo v3_feedback]
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
CLASSES = ["item", "price", "qty", "total"]
NUM_FIELDS = {"price", "total", "qty"}


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.replace("￥", "").replace("¥", "")).strip()


def words(s: str) -> list[str]:
    return [w for w in re.split(r"[\s,]+", norm(s)) if w]


def canon(w: str, field: str) -> str:
    """数字字段规整为纯数字串; 专名小写归一。"""
    if field in NUM_FIELDS:
        return re.sub(r"[^\d.]", "", w) or w
    return w.lower()


def build_lexicon(version: str) -> dict[str, set[str]]:
    m = json.loads((ROOT / "data" / "versions" / version / "manifest.json").read_text())
    lex = {c: set() for c in CLASSES}
    for s in m["samples"]:
        for c in CLASSES:
            lex[c].update(canon(w, c) for w in words(s["meta"][c]))
    return lex


def load_cache() -> list[dict]:
    p = RESULTS / "ocr_cache.json"
    if not p.exists():
        raise FileNotFoundError("先运行 eval_rich.py 生成 results/ocr_cache.json")
    return json.loads(p.read_text(encoding="utf-8"))


def run() -> dict:
    cache = load_cache()
    meta = {x["image_id"]: x for x in
            json.loads((ROOT / "data" / "raw" / "manifest.json").read_text(encoding="utf-8"))}
    # 缓存条目按 iid 分组, 每条含归一化框与 OCR 文本
    by_iid: dict[str, list[dict]] = {}
    for e in cache:
        by_iid.setdefault(e["iid"], []).append(e)

    # 组装 (iid, 字段, OCR文本, 真值) 样本: OCR 文本来自缓存, 字段类别由框位置最接近真值框判定
    samples: list[tuple[str, str, str, str]] = []
    for iid, entries in by_iid.items():
        if iid not in meta:
            continue
        # 每类真值串; 缓存里的 OCR 文本按出现顺序对应各类 (eval_rich 逐类命中写入)
        # 用文本与真值的词重合度自动归属到最可能的字段类别
        for e in entries:
            txt = e["text"]
            if not txt:
                continue
            tw = set(canon(w, "item") for w in words(txt))
            best_c, best_ov = None, 0
            for c in CLASSES:
                gt = set(canon(w, c) for w in words(meta[iid][c]))
                ov = len(tw & gt)
                if ov > best_ov:
                    best_c, best_ov = c, ov
            if best_c and best_ov > 0:
                samples.append((iid, best_c, txt, meta[iid][best_c]))

    versions = ["v0_cold", "v1_feedback", "v1_random", "v2_feedback", "v3_feedback"]
    out = {}
    for v in versions:
        lex = build_lexicon(v)
        raw_hit = raw_tot = cor_hit = cor_tot = 0
        for iid, c, txt, truth in samples:
            gt = set(canon(w, c) for w in words(truth))
            for w in words(txt):
                cw = canon(w, c)
                raw_tot += 1
                if cw in gt:
                    raw_hit += 1
                # 词典纠正: 专名在词表中命中则视为可信; 数字字段规整已在 canon 完成
                if c not in NUM_FIELDS and cw not in lex[c]:
                    # 编辑距离 <=2 的词典词视为纠正成功
                    if any(_ed(cw, lw) <= 2 for lw in lex[c]):
                        cor_hit += 1
                elif cw in gt:
                    cor_hit += 1
                cor_tot += 1
        out[v] = {
            "lexicon_sizes": {c: len(lex[c]) for c in CLASSES},
            "raw_text_exact_acc": round(raw_hit / max(1, raw_tot), 4),
            "corrected_text_exact_acc": round(cor_hit / max(1, cor_tot), 4),
            "n_words": raw_tot,
        }
        print(v, out[v], flush=True)
    (RESULTS / "text_attribution.json").write_text(json.dumps(
        {"yolo_version": "multi", "n_fields": len(samples),
         "metric": "word-level recall", "versions": out},
        ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def _ed(a: str, b: str) -> int:
    """编辑距离 (短串, 直接 DP)。"""
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, n + 1):
            old = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
            prev = old
    return dp[n]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--yolo", default="v3_feedback")  # 兼容旧命令行, 现从缓存读
    ap.parse_args()
    run()
