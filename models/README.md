# 模型权重与导出文件

本目录存放五个实验版本的可复现模型权重及 v1_feedback 的 ONNX 导出，供答辩查验；报告与本地提交包不含权重文件。
原始数据（CORD-v2）不随仓库分发，请按 README.md 从 Hugging Face 公开数据集下载后用 scripts/convert_cord.py 复现。

| 文件 | 体积(MB) | SHA-256 |
|---|---:|---|
| `v0_cold/best.pt` | 6.18 | `45c8f50e218e1ec7afe42ef42a98ba9ad671b345506ec69e85f0a8b94e6f7f0b` |
| `v1_feedback/best.pt` | 6.18 | `a640cb99f6017a825f93ec012dcfe1a4835047caf080d8ed89464d7a6591b6a2` |
| `v1_feedback/best.onnx` | 12.11 | `0c6cf3413af5ad6401eb2da8a33f13aa35109404b70f6d676e96e7802ee7253a` |
| `v1_feedback/best_int8.onnx` | 3.25 | `ba5971d10d23805e13caf050b3363c9e2a6e8ce5578061328bd0db1326003df7` |
| `v1_random/best.pt` | 6.18 | `00ee8ef81d56fa2fdf29222632e58ecbac3a6eca037afb325ac1d8d4e0f31028` |
| `v2_feedback/best.pt` | 6.18 | `ad334dd495f55df747cff5f1190b8c008151cb50c54b6c9411490c62c1faaa7f` |
| `v3_feedback/best.pt` | 6.18 | `a602eb6ca8cdb1acc90036f5fa29ded29098a7f9e41f3da28bc26bdce3b488dc` |

版本指标（锁定测试集 120 张，见 evidence/scores_*.json）：

- `v0_cold`：mAP@0.5 0.4545 / mAP@0.5:0.95 0.2578
- `v1_feedback`：mAP@0.5 0.6706 / mAP@0.5:0.95 0.4179（ONNX FP32 12.11MB，CPU 64.71ms；INT8 3.25MB，CPU 1265.78ms）
- `v2_feedback`：mAP@0.5 0.7287 / mAP@0.5:0.95 0.4776
- `v3_feedback`：mAP@0.5 0.7968 / mAP@0.5:0.95 0.5407
- `v1_random`：mAP@0.5 0.5617 / mAP@0.5:0.95 0.3465（同预算随机对照）
