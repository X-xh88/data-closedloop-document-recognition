# 三元组复现与锁定测试集隔离说明

## 三元组定义
任一历史模型由以下三元组唯一确定：

| 维度 | 凭据 |
|---|---|
| 数据集版本 | `data/versions/<version>/manifest.json`（本仓库样例见 `evidence/manifest_v1_feedback.json`，含 `version`、`parent`、`added_ids`、`seed` 与字段真值） |
| 训练配置 | `configs/train.json`（`seed=2026`、`epochs=40`、`imgsz=480`、`batch=16`、`lr0=0.01`、`device=0`） |
| 代码版本 | `configs/train.json` 中 `code_version`，配合 `environment.yml` 中 23 个固定 pip 版本与 18 个源码文件的 sha256 快照 |

三级版本引用：`数据集版本 V_i → 模型版本 M_i → 部署版本 D_i`；每条反馈记录保存预测时的 `M_i` 与快照哈希，可回溯到具体模型与预测。

## 锁定测试集隔离
- 120 张锁定测试图在 `dataset_versioning.py --op split` 阶段切出，仅用于评估，不参与任何版本选样、训练、早停或调参。
- 已核验：锁定集与 v0/v1_feedback/v2_feedback/v3_feedback/v1_random 全部训练样本的交集为 0。
- 锁定集清单样例见 `evidence/manifest_locked_test.json`。

## 现场重放评估（不需重新训练）
```bash
# 环境：conda activate pytorch2（或按 environment.yml 还原）
cd scripts
python reproduce.py --version v1_feedback --no-retrain
```
- 读取三元组 → 在锁定测试集重放检测与 OCR 指标 → 与 `evidence/evolution_ledger.json` 比对。
- 实测输出：`mAP@0.5 = 0.6706`，与账本差值 `< 0.02`，判定「一致: True」，耗时约 35 秒。
- 如需重训而非重放，去掉 `--no-retrain`；训练脚本支持 `resume=True`，中断后从 `last.pt` 恢复 optimizer/epoch/EMA，状态经「临时文件 + `os.replace`」原子写盘，随时可停且最多丢一个未保存 epoch。

## 完整闭环复现（需准备 CORD-v2 原始数据与 GPU）
```bash
cd scripts
python convert_cord.py --src data/cord --out data/raw --max 700 --seed 2026
python dataset_versioning.py --op split
python pipeline.py --stage all --budget 60
```
上述命令从 30 张冷启动出发，经三轮错误驱动反馈选样（每轮 60 张）与一次同预算随机对照，生成全部 `scores_*.json` 与 `evolution_ledger.json`。
