# 阶段性成果说明

本文档记录当前阶段可以上传/提交的有效成果，以及不建议提交的本地大文件。

## 当前代码成果

- `factor.py`：统一因子构造入口，目前包含价格形态、收益/动量、波动率、成交量、价格偏离等基础因子。
- `train_lgbm.py`：LightGBM 训练主脚本，支持按市场组训练、IC 评估、rank target transform、可选 residual reweight、可选因子选择文件。
- `select_factors_by_corr.py`：因子相关性筛查脚本，当前默认相关性阈值为 `0.90`。
- `run_corr_selected_training.py`：一条命令串联相关性筛查和 LightGBM 训练。
- `feature_shuffle_importance.py`：Feature Shuffling 因子重要性脚本，用于识别打乱后 IC 下降或上升的因子。

## 文档成果

- `README.md`：题目说明和项目入口。
- `数据说明.md`：数据字段、数据集划分和本地数据说明。
- `factor_explained.md`：`factor.py` 因子逐段解释。
- `train_lgbm_explained.md`：`train_lgbm.py` 训练逻辑解释。
- `sample_weighting_design.md`：residual reweight 样本加权方案设计与结论。

## 当前实验结论

### dataset20-29：A股科创板组

当前最有效路线是分组训练后的 stage1 baseline。验证集四项 IC 全部为正：

| 指标 | IC |
| --- | ---: |
| normal Ret5 | 0.119720 |
| normal Ret60 | 0.121004 |
| extreme Ret5 | 0.083626 |
| extreme Ret60 | 0.310052 |
| mean IC | 0.158600 |
| min IC | 0.083626 |

对应结果目录：`models_star_baseline/`。注意 residual stage2 后验证效果略降，因此当前应优先参考 stage1 结果。

### dataset6-19：Crypto 组

Crypto 组当前主要问题是 normal 行情 IC 为负，extreme 行情 IC 较强。相关性阈值 `0.90` 后，因子数从 112 降到 49：

| 指标 | IC |
| --- | ---: |
| normal Ret5 | -0.035920 |
| normal Ret60 | -0.065039 |
| extreme Ret5 | 0.225626 |
| extreme Ret60 | 0.357868 |
| mean IC | 0.120634 |
| min IC | -0.065039 |

对应结果目录：

- `factor_analysis_crypto_corr09/`：相关性筛查、单因子 IC、删除因子清单。
- `feature_shuffle_crypto_corr09/`：Feature Shuffling 结果。
- `models_crypto_corr09/`：基于 0.90 相关性筛选因子的模型。

结论：当前 crypto 因子池更擅长捕捉 extreme 行情，对 normal 行情存在系统性反向或噪声问题。下一阶段重点应是 crypto 专用特征工程，而不是继续调 residual reweight。

### dataset0-5：Unknown 组

Unknown 组验证结果较弱，Ret60 normal 仍为负：

| 指标 | IC |
| --- | ---: |
| normal Ret5 | 0.044936 |
| normal Ret60 | -0.020846 |
| extreme Ret5 | 0.028783 |
| extreme Ret60 | 0.126528 |
| mean IC | 0.044850 |
| min IC | -0.020846 |

对应结果目录：`models_unknown_baseline/`。

## 不建议提交的内容

- `train_dataset/`：本地训练数据，体积大，已被 `.gitignore` 忽略。
- `models/` 和 `models_*/`：本地模型产物，已被 `.gitignore` 忽略。若需要提交给评测系统，应另行打包。
- `__pycache__/`、`*smoke*` 输出目录：临时调试产物，已清理。

## 当前缺口

当前项目还不是最终评测提交包：尚未实现正式 `predict.py`，也未整理最终模型加载和实时信号输出逻辑。当前更适合作为阶段性代码和实验结果上传。
