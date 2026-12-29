#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
generate_dataset.py -- 合成小票/票据数据集生成器

设计目标（对应大作业"冷启动与采集规范"要求）:
  1. 可控成像条件: 光照(4档) x 角度(5档) x 背景(4类) x 模糊(3档), 保证覆盖多样性;
  2. 精确 ground truth: 每张图同时产出
       - YOLO 检测标签 (字段框: shop/date/amount/item, 4类)
       - OCR 文本真值 (每字段对应字符串)
       - 元数据 (来源/光照/角度/背景/模糊/是否注入错误), 写入 manifest;
  3. 可复现: 全部随机性由 --seed 控制; 相同 seed 产出完全一致的图像与标签。

为什么用合成数据而非自采:
  本项目声称"数据闭环"而非"数据采集"。合成数据让采集条件可枚举、可审计,
  且能精确制造"难样本"(漏检/错框/错字), 用于验证反馈选样策略的贡献。
  真实自采可作为 --source real 的扩展入口 (预留接口, 不在本实验中启用)。

用法:
  python generate_dataset.py --out ../data/raw --seed 2026 --split all
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
from dataclasses import dataclass, asdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

# ---------------------------------------------------------------- 常量配置
CLASSES = ["shop", "date", "amount", "item"]          # YOLO 类别 id = 索引
CLASS2ID = {c: i for i, c in enumerate(CLASSES)}
IMG_W, IMG_H = 480, 640                                # 统一分辨率, 便于定长对比

FONT_CANDIDATES = [
    r"C:\Windows\Fonts\simhei.ttf",                        # 黑体: 印刷体主字体
    r"C:\Windows\Fonts\msyh.ttc",                          # 微软雅黑
    r"C:\Windows\Fonts\simsun.ttc",                        # 宋体
]
SHOP_NAMES = ["华强北便利店", "深圳市第三人民医院", "全家便利店", "永辉超市",
              "美团外卖", "京东到家", "华润万家", "麦当劳", "星巴克", "菜鸟驿站"]
ITEMS = ["矿泉水", "统一方便面", "蒙牛纯牛奶", "旺仔牛奶", "双汇火腿肠",
         "农夫山泉", "康师傅饼干", "清风纸巾", "可口可乐", "海天酱油"]
DATES = ["2026-09-14", "2026-10-03", "2026-11-21", "2026-12-01", "2026-12-12"]
BACKGROUNDS = ["white", "thermal", "grid", "wood"]       # 4类背景
LIGHT_LEVELS = ["bright", "normal", "dim", "glare"]       # 4档光照
ANGLES = [-12, -6, 0, 6, 12]                              # 5档角度(度)
BLURS = ["none", "motion", "gauss"]                       # 3档模糊
HARD_TYPES = ["none", "miss", "boxshift", "charconfuse"]  # 难样本/错误注入类型


@dataclass
class SampleMeta:
    """单张图像的元数据: 数据契约要求审计'数据长在哪类错误上'。"""
    image_id: str
    source: str            # synthetic / public / online_feedback
    shop: str
    date: str
    amount: str
    item: str
    background: str
    light: str
    angle: int
    blur: str
    hard_type: str
    width: int = IMG_W
    height: int = IMG_H


def _font(size: int, rng: random.Random) -> ImageFont.FreeTypeFont:
    path = rng.choice([p for p in FONT_CANDIDATES if os.path.exists(p)]) \
        if any(os.path.exists(p) for p in FONT_CANDIDATES) else None
    if path is None:
        return ImageFont.load_default()
    # .ttc 需要指定索引; PIL 对 ttc 默认 index=0 可用
    return ImageFont.truetype(path, size)


def _make_background(kind: str, rng: random.Random) -> Image.Image:
    """生成 4 类背景底图。"""
    if kind == "white":
        base = np.full((IMG_H, IMG_W, 3), 245, np.uint8)
    elif kind == "thermal":                       # 热敏纸: 微黄 + 纵向纹理
        base = np.full((IMG_H, IMG_W, 3), 238, np.uint8)
        base[..., 0] += 6
        noise = np.random.default_rng(abs(rng.random() * 1e9).__int__()).integers(0, 4, (IMG_H, IMG_W, 1)).astype(np.uint8)
        base = np.clip(base.astype(np.int16) - noise, 0, 255).astype(np.uint8)
    elif kind == "grid":                          # 表格票据: 灰白 + 横竖线
        base = np.full((IMG_H, IMG_W, 3), 232, np.uint8)
        for y in range(60, IMG_H, 48):
            cv2.line(base, (40, y), (IMG_W - 40, y), (200, 200, 200), 1)
        for x in range(60, IMG_W, 60):
            cv2.line(base, (x, 55), (x, IMG_H - 40), (210, 210, 210), 1)
    else:                                          # wood: 木质桌面, 低频条纹
        base = np.zeros((IMG_H, IMG_W, 3), np.uint8)
        for y in range(IMG_H):
            v = 150 + int(18 * math.sin(y / 9.0)) + rng.randint(-4, 4)
            base[y, :, :] = (min(v + 20, 255), v, max(v - 25, 0))
    return Image.fromarray(cv2.cvtColor(base, cv2.COLOR_BGR2RGB))


def _apply_light(img: Image.Image, light: str, rng: random.Random) -> Image.Image:
    a = np.asarray(img).astype(np.float32)
    if light == "bright":
        a = np.clip(a * 1.18, 0, 255)
    elif light == "dim":
        a = np.clip(a * 0.62 + 12, 0, 255)
    elif light == "glare":                         # 局部强反光条带
        y0 = rng.randint(120, 420)
        a[y0:y0 + 90, :] = np.clip(a[y0:y0 + 90, :] * 0.4 + 190, 0, 255)
    return Image.fromarray(a.astype(np.uint8))


def _apply_blur(img: Image.Image, blur: str, rng: random.Random) -> Image.Image:
    if blur == "gauss":
        return img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(1.0, 2.0)))
    if blur == "motion":
        a = np.asarray(img)
        k = np.zeros((7, 7), np.uint8)
        k[3, :] = np.ones(7, np.uint8)
        k = k / 7.0
        return Image.fromarray(cv2.filter2D(a, -1, k))
    return img


def _rotate_with_boxes(img: Image.Image, boxes: list[list[int]],
                       angle: int) -> tuple[Image.Image, list[list[int]]]:
    """旋转整图并同步变换框坐标 (用 cv2 旋转矩阵, 保证框与文字一致)。"""
    if angle == 0:
        return img, boxes
    a = np.asarray(img)
    h, w = a.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    m[0, 2] += nw / 2 - w / 2
    m[1, 2] += nh / 2 - h / 2
    rot = cv2.warpAffine(a, m, (nw, nh), borderValue=(210, 210, 210))
    new_boxes = []
    for x1, y1, x2, y2 in boxes:
        pts = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float32)
        t = pts @ m[:, :2].T + m[:, 2]
        new_boxes.append([int(t[:, 0].min()), int(t[:, 1].min()),
                          int(t[:, 0].max()), int(t[:, 1].max())])
    # 居中裁剪回 IMG_W x IMG_H (小角度下字段不会丢失)
    x0, y0 = (nw - IMG_W) // 2, (nh - IMG_H) // 2
    crop = rot[y0:y0 + IMG_H, x0:x0 + IMG_W]
    for b in new_boxes:
        b[0] -= x0; b[2] -= x0; b[1] -= y0; b[3] -= y0
    return Image.fromarray(crop), new_boxes


def render_one(idx: int, rng: random.Random, hard_type: str = "none") \
        -> tuple[Image.Image, dict[str, list[int]], dict[str, str], dict]:
    """渲染单张小票, 返回 (图, 字段名->[x1,y1,x2,y2], 字段名->文本, 成像条件dict)。"""
    bg = rng.choice(BACKGROUNDS)
    light = rng.choice(LIGHT_LEVELS)
    angle = rng.choice(ANGLES)
    blur = rng.choice(BLURS)

    shop = rng.choice(SHOP_NAMES)
    date = rng.choice(DATES)
    amount = f"{rng.uniform(8, 268):.2f}"
    item = rng.choice(ITEMS)

    img = _make_background(bg, rng)
    d = ImageDraw.Draw(img)
    f_title = _font(30, rng)
    f_body = _font(24, rng)

    y = 46
    fields: dict[str, list[int]] = {}
    texts = {"shop": shop, "date": date, "amount": amount, "item": item}

    # 店名 (居中大标题)
    bbox = d.textbbox((0, 0), shop, font=f_title)
    tw = bbox[2] - bbox[0]
    tx = (IMG_W - tw) // 2
    d.text((tx, y), shop, font=f_title, fill=(20, 20, 20))
    fields["shop"] = [tx - 4, y - 2, tx + tw + 4, y + 34]
    y += 62

    # 日期
    d.text((52, y), "日期:", font=f_body, fill=(30, 30, 30))
    label_w = d.textbbox((0, 0), "日期:", font=f_body)[2]
    dx = 52 + label_w + 12
    d.text((dx, y), date, font=f_body, fill=(20, 20, 20))
    dw = d.textbbox((0, 0), date, font=f_body)[2]
    fields["date"] = [dx - 4, y - 2, dx + dw + 4, y + 30]
    y += 54

    # 商品 + 金额 (金额右对齐)
    d.text((52, y), item, font=f_body, fill=(20, 20, 20))
    iw = d.textbbox((0, 0), item, font=f_body)[2]
    fields["item"] = [48, y - 2, 52 + iw + 4, y + 30]
    d.text((IMG_W - 130, y), f"￥{amount}", font=f_body, fill=(20, 20, 20))
    aw = d.textbbox((0, 0), f"￥{amount}", font=f_body)[2]
    fields["amount"] = [IMG_W - 134, y - 2, IMG_W - 130 + aw + 4, y + 30]
    y += 54

    # 分隔线与合计(不标注, 仅装饰)
    d.line((40, y, IMG_W - 40, y), fill=(150, 150, 150), width=2)
    d.text((52, y + 12), "合计", font=f_body, fill=(20, 20, 20))
    d.text((IMG_W - 130, y + 12), f"￥{amount}", font=f_body, fill=(20, 20, 20))

    # 难样本注入: 通过成像退化制造"错误类型", 供归因分析
    cond = dict(background=bg, light=light, angle=angle, blur=blur, hard_type=hard_type)
    if hard_type == "charconfuse":                # 低对比 -> 易错字
        img = Image.blend(img, Image.new("RGB", img.size, (255, 255, 255)), 0.45)
    elif hard_type == "miss":                     # 强模糊 -> 易漏检
        blur = "gauss"
        img = img.filter(ImageFilter.GaussianBlur(radius=3.0))
        cond["blur"] = "gauss(heavy)"
    elif hard_type == "boxshift":                 # 大角度 -> 框偏移
        angle = rng.choice([-14, 14])
        cond["angle"] = angle

    img = _apply_light(img, light, rng)
    img = _apply_blur(img, blur, rng)
    img, fields = _rotate_with_boxes(img, list(fields.values()), angle)
    fields = {name: b for name, b in zip(["shop", "date", "item", "amount"], fields)}

    # 裁剪到图像范围内, 防止越界标签
    for k, b in fields.items():
        b[0] = max(0, b[0]); b[1] = max(0, b[1])
        b[2] = min(IMG_W, b[2]); b[3] = min(IMG_H, b[3])

    #  gaussian 噪声 (统一轻微, 模拟相机噪声)
    arr = np.asarray(img).astype(np.int16) + np.random.default_rng(idx).integers(-3, 4, (IMG_H, IMG_W, 3))
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    return img, fields, texts, cond


def write_yolo_label(path: Path, fields: dict[str, list[int]]) -> None:
    """写出 YOLO 格式标签: <class_id> <cx> <cy> <w> <h>, 全部归一化。"""
    lines = []
    for name, (x1, y1, x2, y2) in fields.items():
        cx, cy = (x1 + x2) / 2 / IMG_W, (y1 + y2) / 2 / IMG_H
        w, h = (x2 - x1) / IMG_W, (y2 - y1) / IMG_H
        if w <= 0 or h <= 0:
            continue
        lines.append(f"{CLASS2ID[name]} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="../data/raw")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--n", type=int, default=520, help="总生成数量")
    ap.add_argument("--split", default="all", choices=["all", "cold", "candidate", "test"])
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)

    manifest = []
    # 难样本占比: 30% hard, 用于反馈选样实验
    for i in range(args.n):
        hard = rng.random() < 0.30
        hard_type = rng.choice(["miss", "boxshift", "charconfuse"]) if hard else "none"
        img_id = f"syn_{i:04d}"
        img, fields, texts, cond = render_one(i, rng, hard_type)
        img.save(out / "images" / f"{img_id}.jpg", quality=92)
        write_yolo_label(out / "labels" / f"{img_id}.txt", fields)
        meta = SampleMeta(image_id=img_id, source="synthetic", **texts, **cond)
        manifest.append(asdict(meta))

    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"generated {len(manifest)} samples -> {out}")


if __name__ == "__main__":
    main()
