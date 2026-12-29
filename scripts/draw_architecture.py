#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""绘制闭环架构图与数据流图 (论文用, matplotlib)。

输出 results/figures/fig0_architecture.png 与 fig0_dataflow.png，
与报告图1、图2对应；外部标注平台只画在边界框内，强调公开 API 交互。
"""
from __future__ import annotations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False
ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def box(ax, x, y, w, h, text, fc, fs=10):
    """在归一化坐标系中绘制圆角矩形节点。"""
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                       linewidth=1.4, edgecolor="#2d3748", facecolor=fc)
    ax.add_patch(p)
    ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=fs, linespacing=1.5)


def arrow(ax, x1, y1, x2, y2, color="#2d3748", style="-|>", rad=0):
    """绘制带箭头连线；rad!=0 时用于回流虚弧线。"""
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                 mutation_scale=14, linewidth=1.6, color=color,
                                 connectionstyle=f"arc3,rad={rad}"))


def architecture():
    """图1：五环节闭环主链路 + 回流弧线 + 外部服务/版本仓库/锁定集三边界。"""
    fig, ax = plt.subplots(figsize=(12, 6.6))
    ax.set_xlim(0, 12); ax.set_ylim(0, 6.6); ax.axis("off")

    # 五个环节
    stages = [
        (0.3, "① 冷启动\n≤30张+预训练\n输出: v0数据集", "#bee3f8"),
        (2.6, "② 预标注\nML Backend /predict\n只改错，不重画", "#c6f6d5"),
        (4.9, "③ 数据资产化\nAPI导出→YOLO/OCR格式\n版本快照+清单", "#fef3c7"),
        (7.2, "④ 进化与验收\n训练·评估·准入\nmAP/文本/时延", "#fed7aa"),
        (9.5, "⑤ 上线与回流\n版本切换/回滚\n反馈→重标注队列", "#e9d8fd"),
    ]
    for x, t, c in stages:
        box(ax, x, 3.6, 2.0, 1.5, t, c, 9.5)
    for i in range(4):
        arrow(ax, stages[i][0] + 2.0, 4.35, stages[i+1][0], 4.35)

    # 回流虚线
    arrow(ax, 10.5, 3.6, 3.6, 3.6, color="#c05621", rad=-0.42)
    ax.text(6.8, 2.35, "回流：线上异常样本（原图+预测快照）→去重/定优先级 → 下一轮标注与训练输入",
            ha="center", fontsize=10, color="#c05621")

    # 外部服务边界
    box(ax, 0.3, 0.5, 3.4, 1.0, "外部服务: Label Studio\n仅通过公开 REST API / ML Backend 协议交互", "#e2e8f0", 9)
    box(ax, 4.1, 0.5, 3.4, 1.0, "版本仓库: 数据集版本+训练配置+代码版本\n→ 三元组复现历史模型", "#e2e8f0", 9)
    box(ax, 7.9, 0.5, 3.8, 1.0, "锁定测试集: 仅评估\n绝不参与训练/调参/选样", "#fed7d7", 9)
    arrow(ax, 2.0, 3.6, 2.0, 1.5, color="#718096")
    arrow(ax, 5.8, 3.6, 5.8, 1.5, color="#718096")
    arrow(ax, 9.8, 1.5, 8.2, 3.6, color="#718096")

    ax.set_title("图1  数据闭环系统架构与接口边界", fontsize=14, fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(FIG / "fig0_architecture.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def dataflow():
    """图2：原图流、标注流、版本流、反馈流四条数据载体链。"""
    fig, ax = plt.subplots(figsize=(12, 4.2))
    ax.set_xlim(0, 12); ax.set_ylim(0, 4.2); ax.axis("off")
    rows = [
        ("原图流", ["客户端采集", "Label Studio API 导入", "预标注任务", "标注结果 API 导出", "版本快照"], "#bee3f8"),
        ("标注流", ["预测快照", "改错(框/类/文本)", "YOLO标签+OCR真值", "manifest.json", "训练集/验证集"], "#c6f6d5"),
        ("版本流", ["v0", "v1_feedback", "v2_feedback", "v3_feedback", "模型权重 best.pt"], "#fef3c7"),
        ("反馈流", ["用户上报有误", "去重/优先级", "回流队列", "生成新标注任务", "待处理统计"], "#e9d8fd"),
    ]
    for ri, (name, cells, color) in enumerate(rows):
        y = 3.4 - ri * 0.85
        ax.text(0.1, y + 0.28, name, fontsize=10, fontweight="bold")
        for ci, c in enumerate(cells):
            box(ax, 1.3 + ci*2.12, y, 1.9, 0.58, c, color, 8.5)
            if ci < 4:
                arrow(ax, 1.3 + ci*2.12 + 1.9, y+0.29, 1.3 + (ci+1)*2.12, y+0.29)
    ax.set_title("图2  数据流图（四类数据及其载体）", fontsize=13, fontweight="bold", pad=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig0_dataflow.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    architecture(); dataflow()
    print("architecture figures done")
