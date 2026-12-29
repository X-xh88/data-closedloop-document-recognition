#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
make_figures.py -- 从真实实验数据生成全部论文图表

数据来源: results/eval_rich.json, evolution_ledger.json, prelabel_value.json,
          text_attribution.json, pipeline_state.json, versions/*/manifest.json
所有图表数值直接从 JSON 读取, 不硬编码指标。
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "SimSun"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIG = RESULTS / "figures"
FIG.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, GREEN, RED, GRAY = "#2b6cb0", "#dd6b20", "#38a169", "#e53e3e", "#a0aec0"


def load(n):
    """读取 results 下的 JSON；文件缺失时返回 None，使单图缺数不阻塞其余图。"""
    p = RESULTS / n
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def fig_evolution(ev):
    """图1：四个反馈版本在锁定集上的 mAP@0.5 与 mAP@0.5:0.95 进化曲线。"""
    if not ev:
        return
    rows = [r for r in ev if r["version"] != "v1_random"]
    order = ["v0_cold", "v1_feedback", "v2_feedback", "v3_feedback"]
    rows = [next((r for r in rows if r["version"] == v), None) for v in order]
    rows = [r for r in rows if r]
    labels = ["V0\n冷启动30", "V1\n+60反馈", "V2\n+60反馈", "V3\n+60反馈"]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for key, color, marker, name in [("mAP50", BLUE, "o", "mAP@0.5"),
                                     ("mAP50_95", GREEN, "s", "mAP@0.5:0.95")]:
        y = [r[key] for r in rows]
        ax.plot(labels, y, marker=marker, linewidth=2.2, color=color, label=name)
        for i, v in enumerate(y):
            ax.annotate(f"{v:.3f}", (i, v), xytext=(0, 9),
                        textcoords="offset points", ha="center", fontsize=9, color=color)
    lo = max(0, min(r[k] for r in rows for k in ("mAP50", "mAP50_95")) - 0.06)
    ax.set_ylim(lo, 1.0); ax.set_ylabel("精度"); ax.set_title("锁定测试集上的三轮进化（CORD 真实数据）")
    ax.grid(alpha=0.3); ax.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(FIG / "fig1_evolution.png", dpi=160); plt.close(fig)


def fig_control(ev):
    """图6：同预算对照（v1_feedback vs v1_random）双指标分组柱状图。"""
    if not ev:
        return
    fb = next((r for r in ev if r["version"] == "v1_feedback"), None)
    rd = next((r for r in ev if r["version"] == "v1_random"), None)
    if not fb or not rd:
        return
    fig, ax = plt.subplots(figsize=(7, 4.4))
    metrics = [("mAP@0.5", "mAP50"), ("mAP@0.5:0.95", "mAP50_95")]
    x = np.arange(2); w = 0.34
    for i, (lab, key) in enumerate(metrics):
        ax.bar(x[i] - w/2, fb[key], w, color=BLUE,
               label="反馈选样" if i == 0 else None)
        ax.bar(x[i] + w/2, rd[key], w, color=GRAY,
               label="随机补样" if i == 0 else None)
        ax.text(x[i] - w/2, fb[key], f"{fb[key]:.3f}", ha="center", va="bottom", fontsize=10)
        ax.text(x[i] + w/2, rd[key], f"{rd[key]:.3f}", ha="center", va="bottom", fontsize=10)
    ax.set_xticks(x); ax.set_xticklabels([m[0] for m in metrics])
    lo = max(0, min(fb[k] for _, k in metrics) - 0.08)
    ax.set_ylim(lo, max(fb[k] for _, k in metrics) + 0.06); ax.set_ylabel("精度")
    ax.set_title("同预算对照实验：反馈选样 vs 随机补样（各60张）")
    ax.legend(); ax.grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(FIG / "fig3_control.png", dpi=160); plt.close(fig)


def fig_prelabel():
    """预标注价值随闭环进化: v0/v1/v3 三版本的省时率与召回。

    耗时代理常数见 prelabel_value.py；省时率与召回分左右两子图展示。
    """
    vers = [("v0_cold", "V0\n冷启动"), ("v1_feedback", "V1"), ("v3_feedback", "V3")]
    data = [(lab, load(f"prelabel_{v}.json")) for v, lab in vers]
    data = [(lab, d) for lab, d in data if d]
    if not data:
        return
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
    labs = [d[0] for d in data]
    saving = [d[1]["time_saving_pct"] for d in data]
    recall = [d[1]["prelabel_recall"] * 100 for d in data]
    axs[0].bar(labs, saving, color=[GRAY, BLUE, GREEN][:len(data)])
    for i, v in enumerate(saving):
        axs[0].text(i, v, f"{v:.1f}%", ha="center", va="bottom", fontsize=10)
    axs[0].set_ylabel("节省校正耗时 (%)"); axs[0].set_title("预标注价值随模型进化提升")
    axs[0].set_ylim(0, max(saving) + 12); axs[0].grid(alpha=0.3, axis="y")
    axs[1].bar(labs, recall, color=[GRAY, BLUE, GREEN][:len(data)])
    for i, v in enumerate(recall):
        axs[1].text(i, v, f"{v:.1f}%", ha="center", va="bottom", fontsize=10)
    axs[1].set_ylabel("预标注召回率 (%)"); axs[1].set_title("模型越准，预标注覆盖越全")
    axs[1].set_ylim(0, 100); axs[1].grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(FIG / "fig4_prelabel.png", dpi=160); plt.close(fig)


def fig_speed_acc(ev):
    """图8：精度—时延散点，按选样策略着色，展示端到端推理代价。"""
    if not ev:
        return
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    col = {"feedback": BLUE, "random": RED, "cold_start": GREEN}
    for r in ev:
        ax.scatter(r["latency_ms"], r["mAP50_95"], s=120,
                   color=col.get(r["strategy"], GRAY), alpha=0.85, zorder=3)
        ax.annotate(r["version"], (r["latency_ms"], r["mAP50_95"]),
                    xytext=(6, 5), textcoords="offset points", fontsize=9)
    ax.set_xlabel("单图推理时延 (ms)"); ax.set_ylabel("mAP@0.5:0.95")
    ax.set_title("精度—时延权衡（含 OCR 端到端）"); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(FIG / "fig5_speed_acc.png", dpi=160); plt.close(fig)


def fig_error_dist():
    """图5：各版本难样本构成堆叠柱状图，数据直接来自 manifest.stats。"""
    versions = ["v0_cold", "v1_feedback", "v2_feedback", "v3_feedback"]
    labels = ["V0", "V1", "V2", "V3"]
    data = []
    for v in versions:
        p = ROOT / "data" / "versions" / v / "manifest.json"
        if p.exists():
            data.append(json.loads(p.read_text(encoding="utf-8"))["stats"]["hard_type_distribution"])
        else:
            data.append({})
    # CORD 转换器只产出两类难度标签: none=常规, boxshift=框偏移/版式难样本
    types = [("boxshift", "框偏移/版式难样本", ORANGE), ("none", "常规", GRAY)]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    bottom = np.zeros(len(data))
    for t, name, c in types:
        vals = np.array([d.get(t, 0) for d in data])
        ax.bar(labels, vals, bottom=bottom, label=name, color=c)
        bottom += vals
    ax.set_ylabel("样本数"); ax.set_title("各版本难样本构成：数据长在哪类错误上")
    ax.legend(); fig.tight_layout()
    fig.savefig(FIG / "fig2_error_dist.png", dpi=160); plt.close(fig)


def fig_text(ta):
    """图7：词级召回口径下领域词典纠正前后对比（224 框归因子集，增益为零）。"""
    if not ta:
        return
    data = ta["versions"]
    order = ["v0_cold", "v1_feedback", "v1_random", "v2_feedback", "v3_feedback"]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    raw = [data[v]["raw_text_exact_acc"] for v in order if v in data]
    cor = [data[v]["corrected_text_exact_acc"] for v in order if v in data]
    labs = [v.replace("_feedback", "-FB").replace("_random", "-RD").replace("_cold", "-C")
            for v in order if v in data]
    x = np.arange(len(labs)); w = 0.35
    ax.bar(x-w/2, raw, w, label="OCR原始", color=GRAY)
    ax.bar(x+w/2, cor, w, label="词典纠正后", color=BLUE)
    ax.set_xticks(x); ax.set_xticklabels(labs)
    ax.set_ylabel("词级召回率"); ax.set_ylim(0, 1)
    ax.set_title("领域词典对 OCR 词级召回的贡献（CORD）"); ax.legend(); ax.grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(FIG / "fig6_text.png", dpi=160); plt.close(fig)


def main():
    ev = load("eval_rich.json") or []
    # eval_rich 不含 strategy 字段, 从版本名派生 (保持与 pipeline 一致)
    for r in ev:
        r["strategy"] = ("random" if "random" in r["version"] else
                         "cold_start" if "cold" in r["version"] else "feedback")
    fig_evolution(ev); fig_control(ev); fig_speed_acc(ev)
    fig_prelabel()
    fig_error_dist(); fig_text(load("text_attribution.json"))
    print("figures ->", FIG)


if __name__ == "__main__":
    main()
