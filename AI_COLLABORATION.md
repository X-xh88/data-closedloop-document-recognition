# AI 协作清单（模块 / 生成方式 / 核验方式）

| 模块 | 生成方式 | 核验方式 |
|---|---|---|
| 合成数据生成器 `generate_dataset.py`（历史备份，未纳入本仓库） | AI 生成初稿，人工核对字段真值 | 生成 4 样本可视化检查；已被 CORD-v2 真实数据替代，仅保留备查 |
| CORD 转换器 `convert_cord.py` | AI 依据数据集 schema 生成，人工核对类别映射 | 小样本转出后可视化框与人眼核对；box 覆盖 item/price/qty/total 四类字段 |
| 断点续传 `pipeline.py` / `train_eval.py` | AI 生成幂等状态机与 resume 逻辑，人工审查 | 中断后重启实测：v2/v3 从 `last.pt` 续训、已完成版本跳过 |
| Label Studio 客户端与 ML Backend | AI 按公开 API / 预测协议生成，人工核对请求格式 | 构造 `/predict` 请求验证返回格式，实测 `/api/projects/{id}/tasks/bulk` 与导出 |
| 在线服务 `app.py` 与前端 `index.html` | AI 生成，人工审查反馈去重与优先级 | `demo_service.py` 端到端实测（识别 → 上报错字 → 重复上报去重 → 待处理统计） |
| 敏感信息脱敏 `desensitize.py` | AI 生成确定性正则，人工审查四类 PII 覆盖 | 规则自测 + 在线反馈队列实测（手机号 → `<PHONE>`） |
| 实验脚本 `eval_rich.py` / `prelabel_value.py` / `eval_text.py` / `optimize.py` | AI 生成，人工核对统计口径 | 发现并修复硬编码 480×640 真值框、文本整串精确匹配口径两处 bug |
| 图表 `make_figures.py` 与报告 `build_report.py` | AI 基于真实实验 JSON 生成，人工审阅结论 | 逐表逐图回溯 `results/*.json`，数值一致性检查 |

## 系统关键行为说明（答辩备查）
1. **闭环归因**：同预算下「错误驱动反馈」比「随机选样」高 10.9 个百分点，证明收益来自选样策略而非单纯数据量增加。
2. **反馈去重与分级**：按 `image_id + 预测哈希` 去重合并，按错误类型分级入回流队列，字段真值文本入队前确定性脱敏。
3. **可复现性**：三元组 + 原子写盘状态 + 锁定集物理隔离，`reproduce.py --version v1_feedback --no-retrain` 实测重放 0.6706，一致。
4. **诚实报告**：词典纠正增益≈0、INT8 本机 CPU 慢约 19 倍、无真实用户流量，均如实披露。
