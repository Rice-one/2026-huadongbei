# C 题：收益率预测问题

金融市场中，高波动标的常出现剧烈价格变化。本题从多个不同类型的交易市场中选取30支高波动标的，提供其1分钟OHLCV K线数据。

请基于OHLCV数据进行特征设计，建立模型预测未来5分钟和60分钟收益率，需兼顾普通行情和极端行情下的预测能力。撰写一篇论文，对特征、模型与结果进行分析。若有余力可进一步探索多市场、多标的数据的联合建模能力（可选）。

评测平台

http://118.196.107.100:8000

数据说明

每支标的提供1分钟频率数据：Open、High、Low、Close、Volume。价格字段已做统一的基准化处理，以减小不同标的价格量级差异带来的影响。同时提供未来5分钟收益率与未来60分钟收益率两个预测标签（已计算）。

提交要求

除论文外，参赛者还需在测评平台提交一个压缩包，包含特征生成脚本（Python）和预测脚本（Python），以及其他必要的辅助文件（如模型参数文件等）。评测平台支持的模型框架为scikit-learn、LightGBM、PyTorch，不兼容其他框架。详细的环境配置、输入输出格式、运行要求及其他补充说明，均以评测平台官方说明为准。

注

参赛者须同时提交训练脚本与随机种子，所有结果必须可严格复现。主办方将在统一评测平台远程执行并评分。以下行为一经发现，无论评分高低，直接取消成绩：

- 结果不可复现，或提交模型与训练过程不一致；
- 通过识别标的真实身份，获取外部数据违规纳入训练；
- 在特征构造或模型推理中引入未来函数（即使用当前时刻尚不可得的未来信息）；
- 提交的脚本中包含与赛题任务无关的操作（如探测平台环境、访问非授权资源、执行恶意代码等）；
- 其他破坏竞赛公平性的行为。

## 比赛说明

### 流程概述
在下方下载训练数据集，然后在本地完成特征构建和模型训练。
将代码和模型打包成单个 .tar.gz 或 .zip 文件，通过下方"提交"入口上传。
系统会在验证数据集上运行你的代码并计算 IC 分数。
每个 token 每小时只能提交一次，请先在本地充分测试后再提交。
单次执行最长 2 小时，超时会被自动终止。
⚠️ 行为规范：上传的代码会在我们的服务器上执行。任何恶意代码、沙箱逃逸或越权数据访问行为将导致立即取消比赛资格，我们保留进一步追究法律责任的权利。

### 提交包结构
你需要上传单个 .tar.gz 或 .zip 压缩包，至少包含以下两个入口脚本以及可选的任意模型文件：

submission.tar.gz  (或 submission.zip)
├── factor.py          # 必需 — 特征生成
├── predict.py         # 必需 — 信号生成
├── model1.pt          # 可选 — 你的模型文件（文件名/格式自定）
├── tree_model.txt     # 可选
└── ...
1. factor.py — 特征生成
必须定义且仅定义以下函数：

import numpy as np

def generate_factors(dataset_name: str, data: np.ndarray) -> np.ndarray:
    ...
    return factors  # np.ndarray, shape (T, F), dtype float32
系统会对每个 dataset 调用一次这个函数。你不需要自己读写文件，框架负责全部 I/O。

无状态要求：你的模块在每个 dataset 调用前都会重新加载。不要依赖全局变量、缓存或任何跨调用保留的状态 — 它们在 reload 后不会保留。

参数：

dataset_name — 匿名数据集 ID，如 "dataset0", "dataset1", ..., "dataset29"
data — np.ndarray, shape (T, 5), dtype float32
列顺序: [open, high, low, close, volume]
返回值：

np.ndarray, shape (T, F), dtype float32
F = 你计算的特征数量，最多 512
缺失/无效位置允许填 NaN
T 必须与输入完全一致
2. predict.py — 信号生成
必须定义且仅定义以下函数：

import numpy as np

def generate_signals(dataset_name: str, factors: np.ndarray) -> np.ndarray:
    ...
    return signals  # np.ndarray, shape (T, 2), dtype float32
这里是你加载模型、执行推理的地方。你可以自由决定如何使用特征 — 滑动窗口、直接输入、特征工程、多模型 ensemble 等都可以。

参数：

dataset_name — 与 factor.py 中相同的匿名数据集 ID
factors — np.ndarray, shape (T, F), dtype float32
你的 factor.py 为该 dataset 返回的特征
返回值：

np.ndarray, shape (T, 2), dtype float32
列 0 = Ret5（5-bar 前瞻收益，见下方数据说明）的预测信号
列 1 = Ret60（60-bar 前瞻收益，见下方数据说明）的预测信号
允许填 NaN / Inf，评估时会将 invalid 值替换为 0 后仍参与 IC 计算（详见下方 "IC 指标定义"）
T 必须与输入完全一致
加载模型：你的模型文件位于容器内的 /workspace/submission/，用绝对路径加载：

import torch
import numpy as np
from pathlib import Path

MODEL_DIR = Path("/workspace/submission")

def generate_signals(dataset_name: str, factors: np.ndarray) -> np.ndarray:
    # 加载你的模型
    torch_model = torch.jit.load(str(MODEL_DIR / "model1.pt"), map_location="cuda")
    torch_model.eval()
    # ... 你的推理逻辑 ...
    return signals  # (T, 2)
无状态要求：与 factor.py 相同 — 模块会为每个 dataset 重新加载。请把模型加载放在函数内部，不要放在模块顶层。

### 本地测试方式

#### 测试 factor.py
import numpy as np
from factor import generate_factors

mock_data = np.random.randn(1000, 5).astype(np.float32)
factors = generate_factors("dataset0", mock_data)

assert isinstance(factors, np.ndarray)
assert factors.ndim == 2 and factors.shape[0] == 1000
assert factors.shape[1] <= 512
print("factor.py OK:", factors.shape)

#### 测试 predict.py
from predict import generate_signals

signals = generate_signals("dataset0", factors)
assert signals.shape == (1000, 2)
print("predict.py OK:", signals.shape)
最简示例
factor.py:

import numpy as np

def generate_factors(dataset_name: str, data: np.ndarray) -> np.ndarray:
    # data 列: [open, high, low, close, volume]
    open_  = data[:, 0]
    close  = data[:, 3]
    volume = data[:, 4]

    momentum = close / np.where(open_ == 0, np.nan, open_) - 1
    log_vol  = np.log1p(volume)

    return np.stack([momentum, log_vol], axis=1)  # (T, 2)
predict.py:

import numpy as np

def generate_signals(dataset_name: str, factors: np.ndarray) -> np.ndarray:
    T = factors.shape[0]
    # 最简 baseline：直接用第一列特征作为 Ret5 和 Ret60 的信号
    sig = factors[:, 0] if factors.shape[1] > 0 else np.zeros(T)
    return np.stack([sig, sig], axis=1)  # (T, 2)
### 打包并提交（任选一种格式）：

#### tar.gz
tar czf submission.tar.gz factor.py predict.py model1.pt tree.txt

#### 或 zip
zip submission.zip factor.py predict.py model1.pt tree.txt

### 运行环境
你的代码运行在如下 Docker 容器中：

Python：3.12
GPU：1× NVIDIA RTX 4090（24 GB 显存），CUDA 12.4
已安装的库：
torch         2.4.0+cu124
numpy         2.4.4
pandas        3.0.2
scikit-learn  1.8.0
scipy         1.17.1
bottleneck    1.6.0
numba         0.65.0
statsmodels   0.14.6
TA-Lib        0.6.8
lightgbm      4.6.0
transformers  5.5.4
polars        1.39.3
容器内不允许联网，无法额外安装其他库。如果你的代码 import 了上述清单外的库，会以 ModuleNotFoundError 失败。
### 评估流程
Step 1  entrypoint.py        # 框架: 对每个 dataset 调用 factor.py 的 generate_factors(), 保存特征 .npy
Step 2  predict_entry.py     # 框架: 对每个 dataset 调用 predict.py 的 generate_signals(), 保存预测 .npy
Step 3  evaluate/evaluate.py # 系统: 对预测打分 → IC 结果
### IC 指标定义
本赛题使用的 IC（Information Coefficient）指标，定义为 同一样本集合上的预测信号与真实收益之间的 Pearson 相关系数。 给定某个 dataset、某个标签 y ∈ {Ret5, Ret60}、以及某个样本子集（normal 或 extreme）， 记对应行上的预测向量为 p = (p1, …, pn)，真实收益向量为 y = (y1, …, yn)，其均值为 p̄、ȳ，则：

            Σᵢ (pᵢ − p̄)(yᵢ − ȳ)
IC(p, y) = ───────────────────────────────────────────────
           √( Σᵢ (pᵢ − p̄)² · Σᵢ (yᵢ − ȳ)² )
#### 具体计算约定：

Invalid 值处理：任一位置出现 NaN / ±Inf（预测或真实收益任一侧）时，该位置会被替换为 0 后仍然参与计算，不会被剔除。也就是说，missing 的预测被当作"零信号"，同时该样本也会被算入均值 p̄、ȳ 与方差项里。因此，请尽量保证你的预测是有限数；把全段信号填 NaN 并不等同于"跳过该段"。
若样本数 n < 2，或替换后的分母为 0（预测全为同一常数、或真实收益全为同一常数），该 IC 记作 NaN。
IC 在每个 dataset 上独立计算；不同 dataset 的预测与收益不跨集合合并，避免尺度差异污染结果。
对每个 dataset 分别报告 4 个 IC：normal × Ret5、normal × Ret60、extreme × Ret5、extreme × Ret60。其中 extreme 子集 = 落入 extreme_intervals 任意闭区间内的行，normal 子集 = 其余行。
IC 取值范围为 [−1, 1]，绝对值越大表示预测与真实收益线性相关性越强；正负号由预测信号自身方向决定。
参考实现（与评测服务器逻辑一致）：

import numpy as np

def pearson_ic(predictions: np.ndarray, labels: np.ndarray) -> float:
    if predictions.shape[0] < 2:
        return float("nan")
    # Invalid → 0，然后整体参与相关系数计算
    p = np.nan_to_num(predictions.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    l = np.nan_to_num(labels.astype(np.float64),      nan=0.0, posinf=0.0, neginf=0.0)
    p = p - p.mean()
    l = l - l.mean()
    denom = np.sqrt((p**2).sum() * (l**2).sum())
    if denom == 0:
        return float("nan")
    return float((p * l).sum() / denom)
### 资源限制
容器内无网络
GPU：1× RTX 4090 (24 GB)  |  内存：96 GB  |  CPU：16 核  |  最长运行时间：2 小时
提交包大小：最大 200 MB
数据生命周期
每次提交相互独立，运行结束后：

你上传的提交包会从服务器删除。
执行过程中生成的特征和预测中间文件会被删除。
只保留 IC 分数和任务状态。
如果需要复现结果，请重新上传提交包。

### 数据说明
下载结构。压缩包包含 30 个数据集（dataset0 – dataset29），每个数据集两个 .npy 文件，共 60 个文件：

dataset0_train_ohlcv.npy
dataset0_train_extreme_intervals.npy
dataset1_train_ohlcv.npy
dataset1_train_extreme_intervals.npy
...
dataset29_train_ohlcv.npy
dataset29_train_extreme_intervals.npy
<dataset>_train_ohlcv.npy — shape (T, 8), dtype float32

[:, 0]  index — 整数编号，用于与 extreme_intervals 对齐；不是输入数据，不应作为预测特征
[:, 1]  open
[:, 2]  high
[:, 3]  low
[:, 4]  close
[:, 5]  volume
[:, 6]  Ret5  = log(close[i+5] / close[i])  — 5-bar 前瞻收益
[:, 7]  Ret60 = log(close[i+60] / close[i]) — 60-bar 前瞻收益
<dataset>_train_extreme_intervals.npy — shape (N, 2), dtype int64
每一行 [start, end] 是一个闭区间（与 ohlcv 数组的 [:, 0] 列 index 匹配），标记一段极端行情区间。

任务目标。设计特征与模型，最大化在正常（非极端）行情下以及极端行情区间下的信号预测 IC。
