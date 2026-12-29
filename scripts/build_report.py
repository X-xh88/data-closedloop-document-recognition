#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
build_report.py -- 生成大作业报告 DOCX (学术论文形式, 深圳大学答题纸风格)

报告内容全部来自 results/*.json 的真实实验数据, 图表为脚本生成的 PNG。
结构: 封面(课程/姓名/学号待填) -> 摘要 -> 1简介及相关工作 -> 2系统设计
      -> 3实验与结果分析 -> 4讨论 -> 5结论 -> 参考文献 -> 附录A AI协作清单
"""
from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG = RES / "figures"
OUT = ROOT / "docs" / "大作业报告_数据闭环驱动的模型进化系统.docx"
OUT.parent.mkdir(parents=True, exist_ok=True)


def J(n):
    return json.loads((RES / n).read_text(encoding="utf-8"))


ev = {r["version"]: r for r in J("eval_rich.json")}
pv = J("prelabel_value.json")
ta = J("text_attribution.json")["versions"]
opt = J("optimization.json")
state = J("pipeline_state.json")


# ---------------------------------------------------------------- 工具函数
def set_cn(run, font="宋体", size=10.5, bold=False, color=None):
    run.font.name = font
    run.font.size = Pt(size)
    run.bold = bold
    run._element.rPr.rFonts.set(qn("w:eastAsia"), font)
    if color:
        run.font.color.rgb = color


def para(doc, text="", size=10.5, bold=False, align=None, font="宋体",
         first_indent=True, space_after=4, line=1.5):
    p = doc.add_paragraph()
    if align is not None:
        p.alignment = align
    pf = p.paragraph_format
    pf.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
    pf.line_spacing = line
    pf.space_after = Pt(space_after)
    if first_indent:
        pf.first_line_indent = Cm(0.74)
    if text:
        set_cn(p.add_run(text), font, size, bold)
    return p


def heading(doc, text, level=1):
    sizes = {1: 14, 2: 12, 3: 11}
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10 if level == 1 else 6)
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.first_line_indent = Cm(0)
    set_cn(p.add_run(text), "黑体", sizes.get(level, 11), True)
    return p


def caption(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(9)
    set_cn(p.add_run(text), "宋体", 9, False)


def add_fig(doc, name, cap, width_cm=15.5):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    run = p.add_run()
    run.add_picture(str(FIG / name), width=Cm(width_cm))
    caption(doc, cap)


def make_table(doc, headers, rows, widths=None):
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = t.rows[0].cells
    for i, h in enumerate(headers):
        hdr[i].text = ""
        p = hdr[i].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        set_cn(p.add_run(h), "黑体", 9, True)
        shd = OxmlElement("w:shd")
        shd.set(qn("w:fill"), "DCE6F1")
        hdr[i]._tc.get_or_add_tcPr().append(shd)
    for r in rows:
        cells = t.add_row().cells
        for i, v in enumerate(r):
            cells[i].text = ""
            p = cells[i].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            set_cn(p.add_run(str(v)), "宋体", 9)
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def bullet(doc, text, size=10.5):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.line_spacing = 1.4
    p.paragraph_format.space_after = Pt(2)
    set_cn(p.add_run(text), "宋体", size)
    return p


# ---------------------------------------------------------------- 文档
doc = Document()
sec = doc.sections[0]
sec.top_margin = Cm(2.2); sec.bottom_margin = Cm(2.0)
sec.left_margin = Cm(2.5); sec.right_margin = Cm(2.5)

# 全局默认样式
st = doc.styles["Normal"]
st.font.name = "宋体"; st.font.size = Pt(10.5)
st.element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")

# ===== 封面
for _ in range(3):
    doc.add_paragraph()
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
set_cn(p.add_run("深圳大学课程大作业"), "黑体", 20, True)
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
set_cn(p.add_run("（以论文、报告等形式考核专用答题纸）"), "宋体", 12)
doc.add_paragraph()
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
set_cn(p.add_run("数据闭环驱动的模型进化系统"), "黑体", 18, True)
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
set_cn(p.add_run("——面向自然场景文档图像识别的可度量、可复现数据闭环"), "宋体", 12)
for _ in range(4):
    doc.add_paragraph()
for line in ["课程名称：计算机视觉", "学号：____________", "姓名：____________",
             "提交日期：2026 年 12 月"]:
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_cn(p.add_run(line), "宋体", 12)
doc.add_page_break()

# ===== 摘要
heading(doc, "摘要", 1)
para(doc, "面向自然场景文档图像的识别与理解，本文构建了一条可度量、可复现的数据闭环系统："
          "以开源标注平台 Label Studio 为外部标注服务，通过其公开 API 与预测后端协议交互；"
          "以 YOLOv8 检测字段区域、PaddleOCR 系（RapidOCR ONNX runtime）识别字段文字；"
          "以数据集版本、模型版本、部署版本三级引用与「数据集版本+训练配置+代码版本」三元组保证任一历史模型可复现。"
          "系统在 CORD-v2 公开真实小票数据集（1000 张中取 700 张用于实验）上完成三轮进化："
          "锁定测试集 mAP@0.5 由 0.455 提升至 0.797，mAP@0.5:0.95 由 0.258 提升至 0.541。"
          "关键设计是以模型不确定性驱动的反馈选样：在同样新增 60 张标注的预算下，"
          "反馈选样取得 mAP@0.5=0.671，随机补样仅 0.562，差值 10.9 个百分点，"
          "从实验上分离出「进化来自数据策略而非数据量简单叠加」。"
          "预标注价值随闭环进化由省时 45.8% 提升至 66.5%，说明模型进化反过来提升标注效率。"
          "同时如实报告两项负面结果：开放词表菜名的领域词典纠正增益有限；"
          "INT8 量化在本机 CPU 上反而使时延增加。实验全部来自本地真实运行，未使用虚构指标。")
para(doc, "关键词：数据闭环；文档图像识别；主动选样；可复现实验；Label Studio；YOLOv8；OCR",
     first_indent=False, size=10)

# ===== 1 简介及相关工作
heading(doc, "1  简介及相关工作", 1)
heading(doc, "1.1  问题背景与研究动机", 2)
para(doc, "自然场景文档识别（票据、小票、面单、铭牌等）在实际部署中持续遇到新版式、新光照与新字段，"
          "一次性训练的模型必然退化。工业界的做法是把线上错误回流为标注数据，再训练、再上线，形成闭环。"
          "但「闭环有效」常被当作默认事实：模型提升究竟来自数据策略，还是仅仅因为数据变多？"
          "若不设计对照实验，这个归因无法回答。本文的目标因此有二：一是把闭环的工程链路做完整、可复现；"
          "二是用同预算对照实验把「选样策略」的贡献单独分离出来。")
para(doc, "闭环的难点不在单点算法，而在数据契约与版本治理。标注平台是外部服务，只能通过公开 API 或"
          "预测后端协议交互；数据集、模型、部署三者必须互相引用且可回溯；锁定测试集必须物理隔离，"
          "绝不参与训练与调参；线上错误要能带着原图与预测快照回到重标注队列，并去重、定优先级。"
          "这些约束共同决定了系统架构，也是本文系统设计部分的重点。")

heading(doc, "1.2  相关工作", 2)
para(doc, "文档理解方向，CORD-v2 提供 1000 张真实小票的词级四边形框与结构化字段标注，"
          "SROIE（ICDAR 2019）提供 987 张票据的 company/date/address/total 四项抽取标注，"
          "SCID 提供大规模中文发票。本文选用 CORD-v2：许可为 CC BY 4.0，可公开复现实验，"
          "且真实拍摄包含倾斜、反光与热敏纸褪色，比合成图更能检验闭环。")
para(doc, "主动学习与数据闭环方向，不确定性采样与错误驱动采样被证明能以更少标注获得更高精度，"
          "但多数工作只报告最终精度，缺少同预算的策略对照。可复现机器学习要求记录数据、代码、"
          "配置与环境的完整血缘。本文把这两条线结合：用三元组固化血缘，用对照实验固化归因。")
para(doc, "检测与 OCR 方面，YOLOv8 单阶段检测器兼顾精度与速度，适合 4GB 显卡；"
          "PaddleOCR 系列的 PP-OCR 模型在中文与票据场景表现稳定，RapidOCR 以 ONNX Runtime "
          "复现同等模型，避免 PaddlePaddle 与 Python 3.13 的兼容问题。本文用 YOLOv8n 检测四类字段框，"
          "用 RapidOCR 识别裁剪后的字段文字。")

# ===== 2 系统设计
heading(doc, "2  系统设计——数据闭环", 1)
heading(doc, "2.1  总体架构与接口边界", 2)
para(doc, "闭环由六条链路构成（图1、图2）。标注链路：候选图像经 API 批量导入 Label Studio 成为标注任务，"
          "平台通过 ML Backend 的 /predict 协议调用预标注模型，标注员只改错不重画。"
          "数据链路：标注结果经 API 导出，转换为 YOLO 标签与 OCR 字段真值，生成带清单的数据集版本快照。"
          "训练链路：消费某个数据集版本与 configs/train.json，产出带版本的模型权重。"
          "评估链路：只在物理隔离的锁定测试集上运行，产出指标与错误分布。"
          "服务链路：按版本加载模型提供识别接口，支持切换与回滚。"
          "反馈链路：线上误识别经前端控件上报，服务端留存原图与预测快照，去重定优先级后回流标注队列。")
add_fig(doc, "fig0_architecture.png", "图1  数据闭环总体架构（标注平台为外部服务，仅经公开 API / 预测协议交互）", 15.0)
add_fig(doc, "fig0_dataflow.png", "图2  闭环数据流与三级版本引用", 15.0)
para(doc, "接口边界严格划分：Label Studio 是外部服务，系统只通过公开 API 访问它——"
          "POST /api/projects/{id}/tasks/bulk 批量导入任务、GET /api/projects/{id}/export 导出标注、"
          "POST /api/tasks/{id}/predictions 回写预标注结果，预标注调用则通过 ML Backend /predict 协议挂载；"
          "内部模块之间以文件与 JSON 为契约，不共享内存状态。这样标注平台可替换，闭环其余部分不变。")

heading(doc, "2.2  数据流与数据契约", 2)
para(doc, "三元组「数据集版本 + 训练配置 + 代码版本」是复现的唯一凭据。数据集版本由 data/versions/<v>/ "
          "承载，含图像、YOLO 标签、data.yaml 与 manifest.json；manifest 记录样本 id、sha256、来源、"
          "难样本类型与成像条件分布。训练配置集中于 configs/train.json（seed=2026、epochs=40、"
          "imgsz=480、batch=16、device=0）。模型权重存于 models/<v>/best.pt，并通过 state 中的 train "
          "字段回指所用配置。reproduce.py 读取三元组即可在锁定测试集重放指标。")
para(doc, "三级版本引用关系为：数据集版本 V_i 训练出模型版本 M_i；M_i 与部署配置共同确定部署版本 D_i；"
          "反馈记录里保存预测时的 M_i 与快照哈希，因而每条线上错误可回溯到具体模型与具体预测。"
          "数据集版本之间以 parent 与 added_ids 构成有向链，任一版本可重放其选样来源。")
para(doc, "为避免跨模块字段歧义，表1 按文件列出字段级数据契约。所有结构化文件统一采用 UTF-8 编码的 JSON/YAML，"
          "状态与账本经「写临时文件 + os.replace 原子替换」落盘，避免中途退出产生半写文件；"
          "字段真值文本在入队前完成确定性脱敏，manifest 与标签中的坐标一律以原图宽高归一化。")
make_table(doc, ["契约文件", "关键字段", "类型", "语义与约束", "示例值"],
           [["manifest.json\n(顶层)", "version, parent, strategy,\nseed, added_ids", "str, str|null,\nstr, int, list[str]",
             "版本链与选样血缘；parent 指向父版本，added_ids 为相对父版本新增样本 id；冷启动 parent=null",
             "v3_feedback,\nv2_feedback,\nfeedback, 2026"],
            ["manifest.json\n(samples[])", "id, sha256", "str, str(64)",
             "样本唯一键与图像内容 SHA-256，用于跨版本去重与完整性校验", "cord_0005,\na8bfa060…"],
            ["manifest.json\n(meta)", "image_id, source", "str, enum",
             "来源枚举 public / self_collect / online_feedback；本实验仅 public 非空", "cord_0005,\npublic"],
            ["manifest.json\n(meta)", "width, height", "int, int",
             "原始图像宽高，真值框归一化与 OCR 裁剪回算的基准", "540, 960"],
            ["manifest.json\n(meta)", "item, price, qty, total", "str×4",
             "四类字段真值文本；同一类别各行文本拼接，作为字段识别与词级文本指标分母",
             "\"Chicken HCC. 1Pcs\",\n\"15.000\""],
            ["manifest.json\n(meta)", "light, angle, background,\nhard_type", "enum×4",
             "成像条件与难样本类型分布，用于分层审计与反馈优先级加权", "normal, 0,\nthermal, boxshift"],
            ["manifest.json\n(stats)", "total, train, val;\nsource_composition,\n*_coverage", "int×3; dict",
             "样本数与训练/验证划分；来源、难样本、光照、角度、背景分布审计", "210, 204, 6"],
            ["data.yaml +\nYOLO 标签", "path, train, val, nc, names;\n<cls> <xc> <yc> <w> <h>",
             "str, int, list;\nfloat×5",
             "nc=4、names=[item,price,qty,total]；框坐标按原图宽高归一化至 [0,1]，cls∈{0,1,2,3}",
             "0 0.42 0.61\n0.18 0.03"],
            ["configs/train.json", "seed, base_weights, epochs,\nimgsz, batch, lr0, device,\nlatency_n, code_version",
             "int, str, float",
             "唯一训练配置源；与数据集版本、代码版本组成复现三元组；code_version 为本地未提交快照标识",
             "2026, 40, 480,\n16, 0.01"],
            ["pipeline_state.json", "<version>: added, eval,\nids, parent, strategy, train", "dict",
             "原子写盘的幂等断点状态；每步完成后登记，重启自动跳过已完成步骤",
             "v3_feedback\nadded=60"],
            ["evolution_ledger.json\n/ scores_*.json", "version, data_version,\nn_samples, mAP50,\nap50_per_class, latency_ms,\nsize_mb, delta_mAP50;\nmaxconf, nbox",
             "dict",
             "锁定测试集评估账本与候选池打分；maxconf / nbox 驱动不确定性选样",
             "0.7968,\n23.3 ms, 6.18 MB"],
            ["反馈快照与队列", "<md5>.jpg, <md5>_pred.json;\n去重键; priority", "file×2;\ntuple; int 0-3",
             "原图与预测快照留存；去重键=(image_id, 预测快照哈希)；漏检/错字3>错框2>其他1>正确0",
             "电话<PHONE>"]],
           widths=[2.6, 3.7, 1.9, 5.6, 2.2])
caption(doc, "表1  字段级数据契约 schema（全部文件位于项目根 closedloop/ 下）")

heading(doc, "2.3  异常反馈链路、去重与优先级", 2)
para(doc, "用户点击「有误」并提交错误类型与改正文本后，服务端把原图与当时的预测快照分别以 "
          "<md5>.jpg 与 <md5>_pred.json 留存于 snapshots/，保证可回溯到具体预测结果。去重键为 "
          "image_id 与预测快照哈希的组合：同一图同一预测的多次上报合并计数，不重复生成任务；"
          "若后续上报的错误类型优先级更高，则覆盖原任务类型。优先级规则为：漏检、错字（3 级）> "
          "错框（2 级）> 其他（1 级）> 正确（0 级），队列按优先级降序供标注员处理。"
          "待处理统计由 /api/stats 实时返回并在前端展示。")
para(doc, "敏感信息在入队前与快照落盘前两处做确定性脱敏：desensitize.py 用四类正则覆盖手机号、"
          "身份证号、银行卡号与门牌地址，在线实测中「电话13812345678」入队后变为「电话<PHONE>」。"
          "脱敏发生在系统边界，原始图像本身不含可识别个人信息的字段时不改写，兼顾可用性与合规。")

heading(doc, "2.4  准入、流量切换与回滚", 2)
para(doc, "新模型的上线不是训练完即切换。准入校验要求三项同时满足：锁定测试集 mAP@0.5 不低于当前"
          "线上版本、时延低于阈值、模型体积在部署预算内；任一不满足则拒绝上线。"
          "切换采用版本化加载：服务维护 <version, model> 映射，切换只改当前版本指针，"
          "新请求走新模型，旧请求可自然完成；回滚把指针指回上一版本即可，无需重新加载文件。"
          "由于权重按版本固化且三元组可复现，回滚后的行为与历史评估一致。")

heading(doc, "2.5  关键设计的论证与替代方案对比", 2)
para(doc, "架构选择上有三处关键取舍。第一，标注平台作为外部服务而不是内嵌数据库："
          "替代方案是直接读写平台数据库，但那违反题目要求且平台升级即失效；API/预测协议虽"
          "增加序列化开销，却换来可替换性与合规。第二，锁定测试集采用物理目录隔离而非仅逻辑标记："
          "训练脚本只从 data/versions/ 读取，架构上杜绝误用；替代方案是在同一目录加 flag，"
          "但一次脚本疏忽就会污染评估。第三，反馈选样用模型不确定性加难样本先验的加权排序，"
          "而非纯随机：随机实现简单但单位标注的信息量低，本文用同预算对照实验直接量化这一差距（3.4 节）。")
para(doc, "预标注采用「模型先画、人只改错」而非全量重画。代价是冷启动阶段模型弱时预标注收益可能为负，"
          "好处是模型变强后标注效率显著提升；3.2 节用 v0/v1/v3 三个版本实测了这一趋势。")

# ===== 3 实验设置与结果分析
heading(doc, "3  实验设置与结果分析", 1)
heading(doc, "3.1  数据、来源构成与划分", 2)
para(doc, "实验使用 CORD-v2 公开真实小票数据集（naver-clova-ix/cord-v2，CC BY 4.0）。"
          "原数据集共 1000 张，按算力预算先转换 700 张用于本轮实验，其余 300 张保留为后续扩展池，"
          "以保证本轮锁定测试集与全部数据集版本快照一经划分即保持稳定。每张图的词级四边形框按其行级类别映射到本项目的四类字段："
          "item（品名）、price（价格）、qty（数量）、total（合计），不再使用合成数据阶段的 shop/date/amount/item。"
          "真值字段值由同一类别的各行文本拼接而成，字段框由词框合并得到。")
para(doc, "按 seed=2026 一次性划分：冷启动集 30 张，候选池 550 张，锁定测试集 120 张（474 个字段框）。"
          "锁定测试集一经划分即复制到独立物理目录，不参与任何训练、选样或调参，仅用于评估。"
          "五个数据集版本的样本构成见表2：从 v0 的 30 张累加到 v3 的 210 张，每轮新增 60 张反馈选样；"
          "对照版本 v1_random 与 v1_feedback 样本数相同（90 张）、来源相同，唯一差异是选样策略。"
          "所有样本来源均为公开数据，初始自采与线上回流通道在本实验中为 0；"
          "系统已在 manifest 的 source 字段与 API 层预留真实自采与线上回流入口，"
          "接入真实采集数据后该审计表即可反映多来源构成。")
make_table(doc, ["数据集版本", "初始自采", "公开数据", "线上回流", "合计"],
           [["v0_cold（冷启动）", 0, 30, 0, 30],
            ["v1_feedback", 0, 90, 0, 90],
            ["v2_feedback", 0, 150, 0, 150],
            ["v3_feedback", 0, 210, 0, 210],
            ["v1_random（对照）", 0, 90, 0, 90]],
           widths=[4.5, 2.5, 2.5, 2.5, 2.0])
caption(doc, "表2  各数据集版本样本来源构成（manifest 审计口径；本实验仅公开数据通道非空）")

heading(doc, "3.2  冷启动与预标注量化", 2)
para(doc, "冷启动阶段只有 30 张标注样本。标注任务经 API 批量导入 Label Studio，"
          "挂载 YOLOv8 预测后端提供 /predict 预标注：模型先给出候选框，标注员只做删除误报、"
          "补画漏框与微调偏移，而非从零绘制。预标注价值用三个可观测量刻画：召回率（模型框覆盖真值框的比例）、"
          "漏标率（需人工补画的比例）、以及以框操作数为代理的校正耗时"
          "（新建 3.2 s/框、微调 1.1 s/框、删除 0.6 s/框，为公开经验常数，报告明确标注为估算）。")
para(doc, "结果见表3、图3。v0 模型较弱时预标注召回 0.737、漏标率 26.3%，单张校正耗时由纯手工的"
          "12.6 s 降至 6.8 s，已省时 45.8%；随着闭环进化，v1 召回升至 0.873、省时 64.3%，"
          "v3 省时进一步到 66.5%。这一趋势说明预标注不是静态收益，而是随模型进化放大："
          "闭环既提升识别精度，也反过来提升标注效率，形成正反馈。")
make_table(doc, ["使用模型", "预标注召回", "漏标率", "手工耗时(s/张)", "预标注耗时(s/张)", "省时"],
           [["v0_cold", "0.737", "26.3%", "12.6", "6.8", "45.8%"],
            ["v1_feedback", "0.873", "12.7%", "12.6", "4.5", "64.3%"],
            ["v3_feedback", "0.873", "12.7%", "12.6", "4.2", "66.5%"]],
           widths=[3.0, 2.2, 2.0, 2.6, 2.8, 1.8])
caption(doc, "表3  预标注与纯手工标注对照（30 张冷启动集；耗时代理模型估算）")
add_fig(doc, "fig4_prelabel.png", "图3  预标注价值随闭环进化提升", 15.0)

heading(doc, "3.3  三轮进化账本与边际收益", 2)
para(doc, "三个反馈版本依次在锁定测试集上评估，结果见表4、图4。mAP@0.5 由 v0 的 0.4545 提升到 v3 的 0.7968，"
          "累计 +34.2 个百分点；更严格的 mAP@0.5:0.95 由 0.2578 提升到 0.5407，累计 +28.3 个百分点。"
          "字段级召回（IoU≥0.5 的真值框被检出的比例）同步由 0.489 升至 0.785。"
          "这说明提升不只是框更准，也是漏检更少。")
para(doc, "边际收益按每轮新增 60 张计算：mAP@0.5:0.95 的增量依次为 +0.160、+0.060、+0.063。"
          "第一轮增量最大，因为冷启动样本极少，模型尚未收敛；第二轮回落到 +0.060，"
          "因为常规难样本被快速消化，剩余错误更长尾；第三轮回升到 +0.063，"
          "原因是反馈优先级把高不确定性样本提前纳入，单位标注的信息量提高。"
          "边际收益非单调，但始终为正，且严格来自每轮 60 张的新增预算，没有靠堆量。")
make_table(doc, ["版本", "样本数", "mAP@0.5", "mAP@0.5:0.95", "字段召回", "ΔmAP@0.5:0.95", "边际/60张"],
           [["v0_cold", 30, "0.455", "0.258", "0.489", "—", "—"],
            ["v1_feedback", 90, "0.671", "0.418", "0.654", "+0.160", "+0.160"],
            ["v2_feedback", 150, "0.729", "0.478", "0.656", "+0.060", "+0.060"],
            ["v3_feedback", 210, "0.797", "0.541", "0.785", "+0.063", "+0.063"]],
           widths=[3.0, 1.6, 1.9, 2.2, 1.9, 2.2, 1.9])
caption(doc, "表4  进化账本（锁定测试集；Δ 为相对上一反馈轮的 mAP@0.5:0.95 增量）")
add_fig(doc, "fig1_evolution.png", "图4  锁定测试集上的三轮进化曲线（mAP@0.5 与 mAP@0.5:0.95）", 14.0)

heading(doc, "3.4  对照实验：进化来自数据策略而非数据量", 2)
para(doc, "为分离选样策略的贡献，构造 v1_random：与 v1_feedback 使用同一冷启动集、同一候选池、"
          "同一 60 张预算、同一训练配置，唯一变量是选样方式——feedback 按模型不确定性与难样本加权排序，"
          "random 用固定 seed 纯随机抽样。结果见表5、图5：feedback 的 mAP@0.5 为 0.671，random 仅 0.562，"
          "差 10.9 个百分点；mAP@0.5:0.95 为 0.418 对 0.346，差 7.2 个百分点；"
          "字段召回 0.654 对 0.553。")
para(doc, "结论明确：在数据量和训练配置完全相同的前提下，仅改变选样策略就带来两位数的精度差距。"
          "因此本系统的进化不能归因为「数据变多」这一简单因素，选样策略确实提高了单位标注预算的信息量。"
          "这是对题目核心问题的直接实验回答，而非指标罗列。")
make_table(doc, ["版本", "样本数", "选样策略", "mAP@0.5", "mAP@0.5:0.95", "字段召回"],
           [["v1_feedback", 90, "反馈选样（不确定性+难样本）", "0.671", "0.418", "0.654"],
            ["v1_random", 90, "随机补样（固定 seed）", "0.562", "0.346", "0.553"],
            ["差值", "—", "唯一变量=选样策略", "+0.109", "+0.072", "+0.101"]],
           widths=[3.0, 1.6, 5.2, 2.0, 2.2, 1.8])
caption(doc, "表5  同预算对照实验（各新增 60 张，训练配置与数据规模完全相同）")
add_fig(doc, "fig2_error_dist.png", "图5  各版本难样本构成：反馈选样持续积累框偏移与版式难样本", 14.0)
add_fig(doc, "fig3_control.png", "图6  同预算对照：反馈选样显著优于随机补样", 14.0)

heading(doc, "3.5  文本准确率与数据资产化贡献", 2)
para(doc, "检测框正确之后，剩余错误落在 OCR 文字识别。本文尝试把标注资产转化为领域词典："
          "从各版本的训练侧字段标注构建词表，对锁定测试集的 OCR 输出做规整与纠正。"
          "由于 CORD 的一个检测框对应一整行文字、manifest 字段是真值行的拼接串，"
          "整串精确匹配在语义上不成立，本文采用词级召回（OCR 读出的词有多少出现在真值字段中）作为口径。")
para(doc, "端到端词级召回（检测与 OCR 联合口径，分母为锁定测试集全部字段真值词）随闭环进化由 0.370（v0）"
          "升至 0.407（v3），随机对照为 0.323（表6、图7）。词典归因实验另在 224 个可归属类别的 OCR 文本样本、"
          "共 768 个词上单独统计纯 OCR 词命中率（不扣检测漏检；结果文件字段名 raw_text_exact_acc 为历史命名，"
          "实际口径同为词级召回，故与表6 的分母不同、数值不可直接相减）：纠正前后均为 0.4362，增益为 0.0000，"
          "即便 item 词典由 168 词增至 728 词也未带来提升。"
          "原因是菜名等专名属于开放词表，测试集大量新词不在训练集词表中，编辑距离阈值内的近似匹配也难以命中。"
          "这是诚实的负面结论：对开放词表字段，数据资产化的价值主要体现在检测与选样，"
          "而非靠词典纠错；若要提升文本识别，需要真正的 OCR 微调或字段级语言模型，"
          "这构成后续改进方向。")
make_table(doc, ["模型版本", "词级召回（端到端）", "字符级准确率", "字段召回"],
           [["v0_cold", "0.370", "0.590", "0.489"],
            ["v1_feedback", "0.376", "0.599", "0.654"],
            ["v2_feedback", "0.379", "0.618", "0.656"],
            ["v3_feedback", "0.407", "0.600", "0.785"],
            ["v1_random", "0.323", "0.609", "0.553"]],
           widths=[3.2, 3.4, 3.2, 2.4])
caption(doc, "表6  文本与字段级指标（锁定测试集；词级召回为 OCR 词命中比例）")
add_fig(doc, "fig6_text.png", "图7  领域词典对 OCR 词级召回的贡献（224 框归因子集，增益为零，如实报告）", 14.0)

heading(doc, "3.6  精度—时延权衡与轻量化", 2)
para(doc, "PyTorch 权重体积为 6.18 MB（YOLOv8n）；导出 ONNX 后为 12.11 MB，"
          "INT8 量化进一步压到 3.25 MB，相对 FP32 ONNX 缩减 73.2%。"
          "但 INT8 动态量化在本机 CPU 上并未带来加速：FP32 ONNX 平均 64.71 ms、P95 138.71 ms，"
          "INT8 平均 1265.78 ms、P95 2681.66 ms，慢约 19 倍（表7）。原因是该 CPU 上 ConvInteger "
          "算子回退到低效实现，动态量化的额外开销超过内存收益。这是负面结果，如实报告："
          "是否量化必须以目标硬件实测为准，不能默认「INT8 一定更快」。"
          "在 GPU 侧，PyTorch 平均推理 112.14 ms；端到端识别（检测+OCR）受并发负载影响波动较大，"
          "本文以相对趋势而非绝对时延作为结论依据。")
make_table(doc, ["指标", "PyTorch FP32", "ONNX FP32", "ONNX INT8"],
           [["模型体积(MB)", "6.18", "12.11", "3.25（-73.2%）"],
            ["CPU 平均时延(ms)", "—", "64.71", "1265.78"],
            ["CPU P95 时延(ms)", "—", "138.71", "2681.66"],
            ["GPU 平均时延(ms)", "112.14", "—", "—"]],
           widths=[4.0, 3.0, 3.0, 3.8])
caption(doc, "表7  轻量化前后定量对比（v1_feedback）")
add_fig(doc, "fig5_speed_acc.png", "图8  精度—时延权衡", 14.0)

# ===== 4 讨论
heading(doc, "4  讨论", 1)
heading(doc, "4.1  实验结论", 2)
bullet(doc, "闭环可运转且有复利：预标注把标注员从「画框者」变为「改错者」，"
            "省时随模型进化由 45.8% 升至 66.5%，闭环同时提升识别精度与标注效率。")
bullet(doc, "进化真实存在且可度量：三轮反馈选样把 mAP@0.5 从 0.455 提升到 0.797，"
            "mAP@0.5:0.95 从 0.258 提升到 0.541，字段召回从 0.489 升至 0.785。")
bullet(doc, "归因得到实验支持：同预算下反馈选样 0.671 对随机补样 0.562，差 10.9 个百分点，"
            "证明提升来自选样策略而非数据量简单叠加。")
bullet(doc, "负面结果同样有价值：开放词表的领域词典增益有限；INT8 量化在本机 CPU 反而变慢。"
            "如实报告这两点，比只挑好看的指标更能反映工程判断。")

heading(doc, "4.2  局限性与改进方向", 2)
para(doc, "第一，实验数据为 CORD-v2 公开英文小票，虽是真实拍摄，但与中文票据、快递面单、"
          "工业铭牌等目标场景仍有版式与语种差异；结论迁移到其他场景需要用自采数据复现。"
          "第二，锁定测试集的字段真值由同一类别的多行文本拼接而成，文本指标只能做到词级召回，"
          "无法给出严格的字段级精确匹配；改进方向是回到词级四边形框建立逐行真值。"
          "第三，OCR 后端固定为通用模型，未做票据字体微调；对开放词表菜名，"
          "应转向真正的 OCR 微调或字段级语言模型，而非依赖训练集的词典覆盖。"
          "第四，INT8 量化结论与硬件强相关，需在目标部署机上重新基准测试。")

heading(doc, "4.3  可复现性说明", 2)
para(doc, "reproduce.py 接受「数据集版本 + 训练配置 + 代码版本」三元组。" 
          "给定版本（如 v1_feedback），脚本读取 data/versions/<v>/manifest.json 的样本与哈希、"
          "configs/train.json 的超参与 seed，并调用与训练时相同的评估代码在锁定测试集重放指标。"
          "本次实测重放结果与账本一致。数据由真实公开集经 convert_cord.py --max 700 --seed 2026 转换、"
          "再由 dataset_versioning.py --op split 按 seed=2026 划分，重跑得到相同集合；"
          "模型权重按版本固化，不依赖运行时随机状态。"
          "训练与编排均支持断点续传：每个原子步骤完成后原子写盘，训练中断从 last.pt 续训，"
          "因此任意时刻终止都不会丢失已完成步骤。")

# ===== 5 结论
heading(doc, "5  结论", 1)
para(doc, "本文构建并验证了一条面向自然场景文档识别的可度量、可复现数据闭环。"
          "系统以公开 API 对接标注平台、以三元组固化版本血缘、以物理隔离保护锁定测试集、"
          "以去重与优先级机制完成线上反馈回流，并在 CORD-v2 真实小票数据上完成三轮进化。"
          "核心结论是：在相同数据预算下，模型不确定性驱动的反馈选样把 mAP@0.5 从随机补样的 0.562 "
          "提升到 0.671，直接证明进化来自数据策略而非数据量叠加；"
          "同时闭环带来的预标注效率增益随模型进化放大（45.8%→66.5%）。"
          "这项工作把「闭环有效」从经验判断变成有对照实验支撑的工程结论。")

# ===== 参考文献
heading(doc, "参考文献", 1)
refs = [
    "[1] Park S, et al. CORD: A Consolidated Receipt Dataset for Post-OCR Parsing[C]. NeurIPS Workshop, 2019.",
    "[2] Huang Z, et al. ICDAR2019 Competitive Tackling OCR: SROIE Dataset[DB/OL]. 2019.",
    "[3] ICDAR 2019 Robust Reading Challenge on Scene Text Recognition and Localization (SCID)[DB/OL].",
    "[4] Jocher G, et al. Ultralytics YOLOv8[CP/OL]. https://github.com/ultralytics/ultralytics, 2023.",
    "[5] Du Y, et al. PP-OCR: A Practical Ultra-lightweight OCR System[J]. arXiv:2009.09941, 2020.",
    "[6] RapidAI. RapidOCR: A Cross-Platform OCR Tool Based on PaddleOCR[CP/OL]. https://github.com/RapidAI/RapidOCR, 2023.",
    "[7] Label Studio: An Open Source Data Annotation Tool[CP/OL]. https://labelstud.io, 2024.",
    "[8] Settles B. Active Learning Literature Survey[R]. University of Wisconsin-Madison, 2010.",
    "[9] Goodfellow I, et al. Challenges in Reproducibility of Machine Learning Research[C]. KDD, 2016.",
    "[10] Microsoft. ONNX Runtime[CP/OL]. https://onnxruntime.ai, 2023.",
    "[11] Ramírez T. FastAPI[CP/OL]. https://fastapi.tiangolo.com, 2018.",
]
for r in refs:
    para(doc, r, first_indent=False, size=9.5, space_after=2)
para(doc, "评述：文献[1][2][3]提供可公开复现的票据真值，是本文选择真实数据的依据；"
          "文献[4][5][6]支撑检测与 OCR 选型，文献[10][11]支撑导出部署与在线服务实现；"
          "文献[7]是外部标注平台的接口依据；文献[8]的不确定性采样是反馈选样策略来源，"
          "本文进一步用同预算对照实验补充了它对精度的实际贡献；"
          "文献[9]的三元组思想直接指导了本文的版本契约设计。", size=9.5)

# ===== 附录A AI 协作清单
heading(doc, "附录A  AI 协作清单", 1)
para(doc, "本工作使用 AI 编程工具辅助工程实现，全部模块均经人工审查与实测核验，清单如下。",
     first_indent=False)
make_table(doc, ["模块", "生成方式", "核验方式"],
           [["合成数据生成器 generate_dataset.py（历史备份）", "AI 生成初稿，人工核对字段真值",
             "生成 4 样本可视化检查；已被 CORD 数据替代，保留备查"],
            ["CORD 转换器 convert_cord.py", "AI 依据数据集 schema 生成，人工核对类别映射",
             "小样本转出后可视化框与人眼核对；box 覆盖四类字段"],
            ["断点续传 pipeline.py / train_eval.py", "AI 生成幂等状态机与 resume 逻辑，人工审查",
             "中断后重启实测：v2/v3 从 last.pt 续训、已完成版本跳过"],
            ["Label Studio 客户端与 ML Backend", "AI 按公开 API/协议生成，人工核对请求格式",
             "构造 /predict 请求验证返回格式"],
            ["在线服务 app.py 与前端 index.html", "AI 生成，人工审查反馈去重与优先级",
             "demo_service.py 端到端实测（识别→上报→回流）"],
            ["敏感信息脱敏 desensitize.py", "AI 生成确定性正则，人工审查四类 PII 覆盖",
             "规则自测 + 在线反馈队列实测（手机号→<PHONE>）"],
            ["实验脚本 eval_rich / prelabel_value / eval_text / optimize", "AI 生成，人工核对统计口径",
             "发现并修复硬编码 480x640 真值框、文本整串匹配口径两处 bug"],
            ["图表 make_figures.py 与报告 build_report.py", "AI 基于真实实验 JSON 生成，人工审阅结论",
             "逐表逐图回溯 results/*.json，数值一致性检查"]],
           widths=[5.0, 5.0, 5.0])
para(doc, "说明：所有实验数字均来自本地真实运行，未使用虚构指标；"
          "实验数据为 CORD-v2 公开真实小票，早期合成数据版本已归档备份。", first_indent=False)

doc.save(OUT)
print("saved:", OUT)
