#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
desensitize.py -- 反馈回流链路的敏感信息脱敏工具

对应大作业评分点: "记录每轮版本中样本的来源构成与敏感信息脱敏方式"。

设计要点:
  1. 脱敏发生在两个边界:
     a) 预测快照落盘前 (app.py /api/recognize): 对 OCR 文本字段脱敏;
     b) 反馈任务入队前 (app.py /api/feedback): 对用户改正文本脱敏。
  2. 原图仍保留, 但图中的敏感文字由字段级脱敏文本覆盖; 若需原始图像,
     须由数据管理员在受控环境访问 snapshots/, 标注员只能看到脱敏副本。
  3. 规则为可审计的确定性正则替换 (不依赖外部服务), 便于复现:
     手机号 / 身份证 / 银行卡 / 详细门牌地址。
  4. 脱敏计数写入 metadata, 供 manifest 审计 "脱敏了多少字段"。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# 规则顺序重要: 长模式在前, 避免身份证被银行卡规则先截断
PATTERNS: list[tuple[str, re.Pattern, str]] = [
    # 中国大陆手机号: 1[3-9] 开头 11 位
    ("phone", re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"), "<PHONE>"),
    # 18 位身份证 (末位可为 X)
    ("idcard", re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)"), "<IDCARD>"),
    # 银行卡: 16-19 位连续数字
    ("bankcard", re.compile(r"(?<!\d)\d{16,19}(?!\d)"), "<CARD>"),
    # 详细门牌: 省/市/区之后的具体地址片段 (保守匹配, 只遮盖 号/栋/室 前的门牌)
    ("address", re.compile(r"([\u4e00-\u9fa5]{2,8}(?:路|街|大道|巷))\s*\d{1,5}\s*(?:号|栋|室)"),
     r"\1<ADDR>"),
]


@dataclass
class DesensResult:
    """脱敏结果: 文本 + 命中的规则计数 (供审计)."""
    text: str
    hits: dict[str, int] = field(default_factory=dict)


def desensitize(text: str) -> DesensResult:
    """
    对单段文本做确定性脱敏, 返回脱敏文本与规则命中计数。

    用法:
        r = desensitize("电话13812345678, 卡号6222021234567890123")
        r.text  -> "电话<PHONE>, 卡号<CARD>"
        r.hits  -> {"phone": 1, "bankcard": 1}
    """
    if not text:
        return DesensResult(text="")
    out = str(text)
    hits: dict[str, int] = {}
    for name, pat, repl in PATTERNS:
        out, n = pat.subn(repl, out)
        if n:
            hits[name] = hits.get(name, 0) + n
    return DesensResult(text=out, hits=hits)


def desensitize_predictions(dets: list[dict]) -> tuple[list[dict], dict[str, int]]:
    """对预测结果列表中的 text 字段逐项脱敏, 汇总命中计数。"""
    total: dict[str, int] = {}
    cleaned = []
    for d in dets:
        item = dict(d)  # 不修改调用方对象
        if "text" in item:
            r = desensitize(item["text"])
            item["text"] = r.text
            for k, v in r.hits.items():
                total[k] = total.get(k, 0) + v
        cleaned.append(item)
    return cleaned, total


if __name__ == "__main__":
    # 自测: 覆盖四类规则 + 无命中场景
    cases = [
        "联系电话 13812345678",
        "身份证 11010119900307123X",
        "卡号 6222021234567890123",
        "地址 科技园路 88 号",
        "店名: 星巴克  金额: 23.50",  # 无敏感信息, 应原样保留
    ]
    for s in cases:
        r = desensitize(s)
        print(f"{s!r} -> {r.text!r} hits={r.hits}")
