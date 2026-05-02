# train_lgbm.py 代码详解

本文档解释 `train_lgbm.py` 的训练流程、采样方式、LightGBM 参数、验证指标和主要设计取舍。

## 脚本定位

`train_lgbm.py` 是本地训练脚本，不是提交入口。

比赛平台提交入口仍然是：

- `factor.py`：定义 `generate_factors(dataset_name, data)`，生成特征。
- `predict.py`：定义 `generate_signals(dataset_name, factors)`，加载模型并输出信号。

`train_lgbm.py` 的作用是：

1. 读取本地训练集 `.npy` 文件。
2. 调用 `factor.py` 中同一个 `generate_factors()` 生成训练特征。
3. 按时间切分训练集和验证集，避免未来信息泄漏。
4. 对 normal 和 extreme 样本做可控采样。
5. 训练两个 LightGBM 回归模型，分别预测 `Ret5` 和 `Ret60`。
6. 输出训练样本 IC、验证样本 IC、模型文件和训练元数据。

## 数据读取

脚本默认读取：

```text
c_dataset_config.json
train_dataset/
```

每个 dataset 对应两个文件：

```text
dataset{i}_train_ohlcv.npy
dataset{i}_train_extreme_intervals.npy
```

`ohlcv` 的列定义为：

```text
[:, 0] index
[:, 1] open
[:, 2] high
[:, 3] low
[:, 4] close
[:, 5] volume
[:, 6] Ret5
[:, 7] Ret60
```

训练特征只使用 `[:, 1:6]`，即 `[open, high, low, close, volume]`。

`index` 只用于对齐 extreme 区间，不作为特征。

`Ret5` 和 `Ret60` 只作为标签，不作为特征。

## 时间切分

每个 dataset 单独按时间顺序切分。

默认参数：

```text
--val-fraction 0.2
--gap 60
```

代码逻辑：

```python
n = ohlcv.shape[0]
val_start = int(n * (1.0 - val_fraction))
train_end = max(0, val_start - gap)
```

对应含义：

- `[0, train_end)`：可用于训练。
- `[train_end, val_start)`：隔离区，默认 60 行，不参与训练或验证。
- `[val_start, n)`：可用于验证。

设置 `gap=60` 是为了降低标签窗口重叠带来的泄漏风险。因为 `Ret60 = log(close[i+60] / close[i])`，如果训练样本和验证样本距离过近，训练标签可能覆盖到验证起始附近的价格。

## extreme 标记

`dataset{i}_train_extreme_intervals.npy` 中每行是闭区间：

```text
[start, end]
```

脚本用 `ohlcv[:, 0]` 的 index 与这些闭区间对齐，构造布尔数组：

```python
extreme[row] = True / False
```

实现函数是：

```python
build_extreme_mask(index_values, intervals)
```

它使用 `np.searchsorted()` 找到区间在当前 dataset 行索引中的位置，并把落入区间的行标记为 extreme。

## 标签过滤

训练和验证都只保留两个标签均为有限值的行：

```python
finite_labels = np.isfinite(labels).all(axis=1)
```

也就是说，只有 `Ret5` 和 `Ret60` 都不是 `NaN`、`Inf` 的行才进入训练或验证采样。

这样做的原因是当前脚本同时训练两个目标，并在同一套样本上评估两个目标。

## 训练采样方式

训练采样按 dataset 独立进行，且 normal 和 extreme 分开采样。

默认参数：

```text
--max-normal-train-per-dataset 40000
--max-extreme-train-per-dataset 10000
```

代码逻辑：

```python
train_base = (row_ids < train_end) & finite_labels

train_normal = sample_indices(
    train_base & ~extreme,
    max_normal_train_per_dataset,
    rng,
)

train_extreme = sample_indices(
    train_base & extreme,
    max_extreme_train_per_dataset,
    rng,
)

train_idx = np.sort(np.concatenate([train_normal, train_extreme]))
```

`sample_indices()` 的行为：

- 如果候选样本数小于等于上限，全部保留。
- 如果候选样本数大于上限，用随机数生成器无放回采样。
- 采样后排序，保留时间顺序。

随机种子默认：

```text
--seed 2026
```

因此同一参数下采样结果可复现。

### 为什么 normal 和 extreme 分开采样

extreme 样本在全数据中占比较低。如果直接从所有训练行中随机采样，样本会被 normal 主导，模型可能主要优化普通行情。

当前做法是：

- normal 最多采 `40000` 行。
- extreme 最多采 `10000` 行。

这样可以显著提高训练集中 extreme 的比例。

注意：如果某个 dataset 的 extreme 样本不足 `10000`，则全部保留。

## 验证采样方式

验证集也按 dataset 独立采样，但不区分 normal 和 extreme 分开设上限。

默认参数：

```text
--max-val-per-dataset 60000
```

代码逻辑：

```python
val_base = (row_ids >= val_start) & finite_labels
val_idx = sample_indices(val_base, max_val_per_dataset, rng)
```

验证 IC 会在采样后的验证行上计算，并继续按 normal/extreme 分组统计。

如果需要更接近全量验证，可以调大：

```bash
--max-val-per-dataset 200000
```

或设置为非正数，当前代码会解释为不限制数量：

```bash
--max-val-per-dataset 0
```

## 样本权重

默认参数：

```text
--extreme-weight 1.0
```

代码逻辑：

```python
weights = np.ones(len(train_idx), dtype=np.float32)
weights[extreme[train_idx]] = np.float32(extreme_weight)
```

即：

- normal 样本权重为 `1.0`
- extreme 样本权重为 `1.0`

这个权重只用于 LightGBM 训练，不影响 IC 计算。

这样设置的目的：

1. 缓解 extreme 样本少的问题。
2. 让模型在训练目标中更重视极端行情。
3. 与比赛指标中 normal/extreme 分开评价的结构更一致。

## 特征生成

每个 dataset 都会完整调用：

```python
inputs = np.asarray(ohlcv[:, 1:6], dtype=np.float32)
features = generate_factors(dataset, inputs)
```

当前 `factor.py` 输出：

```text
shape = (T, 112)
dtype = float32
```

训练和未来平台推理都使用同一个 `generate_factors()`，这是为了避免训练和提交环境中因子逻辑不一致。

## LightGBM 模型结构

脚本训练两个独立模型：

```text
lgb_ret5.txt
lgb_ret60.txt
```

对应目标：

- `Ret5`：未来 5 分钟收益率。
- `Ret60`：未来 60 分钟收益率。

训练循环：

```python
for target_idx, target_name in enumerate(("Ret5", "Ret60")):
    booster = train_one_model(...)
```

两个模型使用相同特征、相同样本、相同权重，但标签列不同。

## 目标变换

当前脚本支持对训练目标做变换，使训练目标更接近 IC 的排序性质。

命令行参数：

```text
--target-transform raw|zscore|rank
```

默认值：

```text
--target-transform rank
```

三种模式：

`raw`

直接使用原始 `Ret5` / `Ret60` 作为 LightGBM 回归标签。

`zscore`

每个 dataset、每个 target 单独用完整 `train_base` 计算均值和标准差，再映射采样训练行和验证行：

```text
y_model = clip((y_raw - mean_train) / std_train, -10, 10)
```

验证标签使用完整 `train_base` 的均值和标准差变换，不使用验证集统计量。

`rank`

每个 dataset、每个 target 单独用完整 `train_base` 的标签分布建立经验 CDF，再把采样训练行和验证行映射到 `[-1, 1]`：

```text
y_model = 2 * rank_percentile - 1
```

验证标签使用完整 `train_base` 的经验分布映射：

```text
val_percentile = count(train_y <= val_y) / len(train_y)
```

这样不会使用验证集分布信息。

### 为什么默认使用 rank

比赛指标是 IC，即预测信号和收益的 Pearson 相关性。模型输出的绝对尺度不重要，排序方向更重要。

原始收益率高度尖峰厚尾，且多数时间接近 0。直接用 L2 回归原始收益率时，LightGBM 容易倾向于接近均值的保守预测，并且 early stopping 往往很早停止。

`rank` 目标把问题改成学习收益排序关系，通常比直接回归原始收益更贴近 IC。

注意：最终 IC 评估仍然使用原始 `Ret5` / `Ret60` 标签。目标变换只影响训练标签；默认 early stopping 已改为使用原始收益率标签上的 IC。

## LightGBM 参数

默认参数如下：

```python
params = {
    "objective": "regression",
    "metric": "None",
    "boosting_type": "gbdt",
    "learning_rate": 0.02,
    "num_leaves": 31,
    "max_depth": 5,
    "min_data_in_leaf": 1000,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbosity": -1,
    "seed": 2026,
    "feature_fraction_seed": 2026,
    "bagging_seed": 2026,
    "data_random_seed": 2026,
    "num_threads": 16,
    "force_row_wise": True,
}
```

对应命令行参数：

```text
--learning-rate 0.02
--num-leaves 31
--max-depth 5
--min-data-in-leaf 1000
--feature-fraction 0.8
--bagging-fraction 0.8
--bagging-freq 1
--lambda-l2 1.0
--num-threads 16
```

### 参数含义

`objective = regression`

普通回归目标。标签是连续收益率。

`metric = None`

默认不使用 LightGBM 内置 L2 指标，而是使用脚本自定义的 Pearson IC 指标做验证和 early stopping。

可用命令行参数：

```text
--eval-metric ic|l2
```

默认：

```text
--eval-metric ic
```

`ic` 模式下，LightGBM 的训练目标仍然是 `regression`，但验证阶段使用原始收益率标签计算 Pearson IC，并用 IC 进行 early stopping。这样选择迭代轮数时更接近比赛指标。

`l2` 模式用于回退测试，会使用 LightGBM 内置验证集 L2 做 early stopping。

`boosting_type = gbdt`

标准梯度提升树。

`learning_rate = 0.02`

较小学习率，降低单棵树过拟合风险。

`num_leaves = 31`

控制单棵树复杂度。高频金融数据噪声较强，默认使用较浅的树。

`max_depth = 5`

限制树深度，避免 leaf-wise 生长方式过度拟合局部噪声。

`min_data_in_leaf = 1000`

叶子节点最少样本数。这个值偏大，目的是抑制高频金融数据中的噪声拟合。

`feature_fraction = 0.8`

每棵树随机使用 80% 特征，降低特征共线性带来的过拟合。

`bagging_fraction = 0.8` 和 `bagging_freq = 1`

每轮使用 80% 样本做 bagging，每轮执行一次。

`lambda_l2 = 1.0`

L2 正则化。

`seed / feature_fraction_seed / bagging_seed / data_random_seed`

固定随机性，保证训练可复现。

`force_row_wise = True`

指定 LightGBM 使用行式构建方式。当前训练矩阵是普通 NumPy 矩阵，这个设置通常更稳定，也避免 LightGBM 自动选择带来的额外开销。

## 训练轮数和早停

默认参数：

```text
--num-boost-round 1000
--early-stopping-rounds 80
```

训练调用：

```python
lgb.train(
    params=params,
    train_set=train_set,
    num_boost_round=num_boost_round,
    valid_sets=[valid_set],
    valid_names=["valid"],
    callbacks=[
        lgb.log_evaluation(period=25),
        lgb.early_stopping(stopping_rounds=early_stopping_rounds),
    ],
)
```

含义：

- 最多训练 1000 轮。
- 默认如果验证集 IC 连续 80 轮没有改善，则停止。
- 保存模型时只保存 `best_iteration`。

## IC 计算

IC 计算函数是：

```python
pearson_ic(predictions, labels)
```

逻辑与 README 中平台说明一致：

1. 将 `NaN`、`Inf` 替换为 `0`。
2. 对预测和标签分别去均值。
3. 计算 Pearson 相关系数。
4. 如果样本数小于 2 或分母为 0，则返回 `NaN`。

脚本输出两套 IC：

```text
[sampled_train_scores]
[validation_scores]
```

每套都包含：

```text
mean_normal_Ret5
mean_normal_Ret60
mean_extreme_Ret5
mean_extreme_Ret60
```

这里的 `mean` 是先对每个 dataset 分别计算 IC，再对 dataset 取平均。

## Regime 后处理

当前脚本额外实现了一个高波动 regime 后处理，用于测试“高波动保留模型方向、低波动调整方向”的方案。该逻辑默认关闭，只在显式传入 `--use-regime` 时启用。

命令行参数：

```text
--regime-quantile 0.9
--low-regime-action zero
--use-regime
```

`--regime-quantile` 控制高波动阈值。默认 `0.9` 表示每个 dataset 的训练样本中，高波动分数排名前 10% 的行被视为 high-regime。

`--low-regime-action` 控制低波动行怎么处理，默认 `zero`：

- `zero`：低波动行预测信号置零。
- `negate`：低波动行预测信号取反。该模式风险较高，不建议作为默认提交策略。

高波动分数来自以下因子列：

```text
ret_std_60
abs_ret_mean_60
range_mean_60
abs_vol_z_60
range_rel_60
ret_std_120
abs_ret_mean_120
range_mean_120
abs_vol_z_120
range_rel_120
```

这些因子来自 `factor.py` 中 60 和 120 分钟窗口的波动、振幅和成交量异常状态。

阈值拟合方式：

1. 每个 dataset 单独在 sampled training rows 上计算 regime 特征。
2. 对每个 regime 特征计算中位数和 75% 分位差作为标准化尺度。
3. 每行取标准化后各 regime 特征的最大值作为高波动分数。
4. 用 `--regime-quantile` 对训练分数取分位数，得到该 dataset 的高波动阈值。

启用 `--use-regime` 后会额外报告：

```text
[sampled_train_raw_scores]
[validation_raw_scores]
[sampled_train_regime_scores]
[validation_regime_scores]
[regime_stats]
```

其中 raw 是未经后处理的 LightGBM 预测，regime 是经过高/低波动处理后的预测。

`regime_stats` 包含：

```text
sampled_train_high_regime_rate
validation_high_regime_rate
sampled_train_high_regime_extreme_rate
validation_high_regime_extreme_rate
```

它用于判断高波动代理是否真的覆盖了 extreme 样本。如果 `validation_high_regime_extreme_rate` 很低，说明高波动代理漏掉了大量真实 extreme，低波动取反可能会伤害 extreme IC。

启用 `--use-regime` 时训练结束后会额外保存：

```text
models/regime_config.json
```

该文件后续可被 `predict.py` 复用。

## 输出文件

默认输出目录：

```text
models/
```

文件：

```text
models/lgb_ret5.txt
models/lgb_ret60.txt
models/training_metadata.json
```

`training_metadata.json` 包含：

- 随机种子
- 使用的 dataset 列表
- 特征数量
- 训练样本数
- 验证样本数
- 模型文件路径
- LightGBM 参数
- raw sampled training IC
- raw validation IC
- 每个 dataset 的明细 IC

如果启用 `--use-regime`，`training_metadata.json` 中还会包含 regime 后处理配置、regime sampled training IC 和 regime validation IC。

## 常用命令

快速 smoke test：

```bash
python train_lgbm.py --datasets 28,29 --models-dir models_smoke --max-normal-train-per-dataset 3000 --max-extreme-train-per-dataset 3000 --max-val-per-dataset 4000 --num-boost-round 30 --early-stopping-rounds 10 --num-threads 4
```

跑全部 dataset 的 baseline：

```bash
python train_lgbm.py --datasets all
```

增加每个 dataset 的训练采样量：

```bash
python train_lgbm.py --datasets all --max-normal-train-per-dataset 100000 --max-extreme-train-per-dataset 100000
```

减少训练时间：

```bash
python train_lgbm.py --datasets all --num-boost-round 200 --early-stopping-rounds 30 --max-normal-train-per-dataset 20000 --max-extreme-train-per-dataset 20000
```

## 当前实现的限制

1. 验证集 IC 是采样验证行上的 IC，不一定等于全量验证 IC。
2. 训练集 IC 是 sampled training rows 上的 IC，不是全量训练集 IC。
3. 每个 dataset 当前先完整生成特征，再抽样。这保证逻辑简单，但内存峰值较高。
4. LightGBM 的训练目标仍是 regression，不是直接优化 IC；当前只是用 IC 做 early stopping。
5. 两个目标分别训练，没有显式建模 Ret5 和 Ret60 之间的相关性。

## 后续可改进点

1. 增加全量验证 IC 评估脚本。
2. 针对 IC 目标做标签截尾或 rank transform。
3. 对 normal 和 extreme 分别训练模型，再做融合。
4. 调整采样比例，使 normal/extreme 的训练分布更接近最终评分权重。
5. 增加 `predict.py`，加载 `lgb_ret5.txt` 和 `lgb_ret60.txt`，生成平台要求的 `(T, 2)` 信号。
