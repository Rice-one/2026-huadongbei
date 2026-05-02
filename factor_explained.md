# factor.py 因子构造详解

本文档解释当前 `factor.py` 中 `generate_factors()` 的代码结构、辅助函数和最终输出的 112 个因子。所有因子都只使用当前行及历史行数据，不使用未来信息。

输入数据：

```text
data.shape = (T, 5)
columns = [open, high, low, close, volume]
```

输出数据：

```text
features.shape = (T, 112)
dtype = float32
```

## 1. 文件结构

```python
import re
import numpy as np
```

`re` 用于从 `dataset_name` 中提取 dataset 编号。  
`numpy` 用于向量化计算因子。

```python
def generate_factors(dataset_name: str, data: np.ndarray) -> np.ndarray:
```

这是比赛要求的唯一特征生成入口。评测系统会对每个 dataset 调用一次该函数。

## 2. 窗口设置

```python
momentum_windows = (1, 2, 3, 5, 10, 20, 30, 60, 120, 240, 480, 1440)
rolling_windows = (5, 10, 20, 30, 60, 120, 240, 480, 1440)
eps = np.float32(1e-12)
```

`momentum_windows` 用于计算不同周期的价格动量。  
`rolling_windows` 用于计算滚动均值、滚动波动率、滚动成交量异常等统计量。  
`eps` 用于避免除以 0。

这些窗口覆盖：

```text
极短期：1, 2, 3, 5
短期：10, 20, 30
中期：60, 120, 240
长期：480, 1440
```

对于 1 分钟 K 线，`1440` 大致对应一天。

## 3. 辅助函数

### 3.1 safe_log

```python
def safe_log(x: np.ndarray) -> np.ndarray:
    return np.where(x > 0.0, np.log(x), np.nan).astype(np.float32)
```

对正数取自然对数。若价格或成交量非正，则返回 NaN。

用途：

```text
log_open
log_high
log_low
log_close
```

价格取 log 后，差分可以近似表示收益率。

### 3.2 safe_divide

```python
def safe_divide(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    return np.divide(
        num,
        den,
        out=np.full_like(num, np.nan, dtype=np.float32),
        where=np.abs(den) > eps,
    ).astype(np.float32)
```

安全除法。只有分母绝对值大于 `eps` 时才执行除法，否则输出 NaN。

用途：

```text
位置类因子
标准化动量
成交量 z-score
range 相对强度
```

### 3.3 lag_diff

```python
def lag_diff(x: np.ndarray, lag: int) -> np.ndarray:
    out = np.full(x.shape[0], np.nan, dtype=np.float32)
    if lag < x.shape[0]:
        out[lag:] = x[lag:] - x[:-lag]
    return out
```

计算当前值与 `lag` 行之前的差。

若 `x = log_close`，则：

```text
lag_diff(log_close, k) = log(close_t) - log(close_{t-k})
                       = log(close_t / close_{t-k})
```

即过去 k 分钟收益率。

### 3.4 rolling_sum_and_count

```python
def rolling_sum_and_count(x: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    finite = np.isfinite(x)
    values = np.where(finite, x, 0.0).astype(np.float64)
    counts = finite.astype(np.float64)
    csum = np.concatenate(([0.0], np.cumsum(values)))
    ccount = np.concatenate(([0.0], np.cumsum(counts)))
    n = x.shape[0]
    starts = np.maximum(np.arange(n) + 1 - window, 0)
    ends = np.arange(n) + 1
    return csum[ends] - csum[starts], ccount[ends] - ccount[starts]
```

使用累积和高效计算滚动窗口内的：

```text
有效值总和
有效值数量
```

NaN 不参与滚动统计。

注意：窗口是向后看的，即第 t 行只使用 `[t-window+1, ..., t]`，没有未来函数。

### 3.5 rolling_mean

```python
def rolling_mean(x: np.ndarray, window: int, min_periods: int | None = None) -> np.ndarray:
    if min_periods is None:
        min_periods = max(2, window // 3)
    total, count = rolling_sum_and_count(x, window)
    out = np.full(x.shape[0], np.nan, dtype=np.float32)
    valid = count >= min_periods
    out[valid] = (total[valid] / count[valid]).astype(np.float32)
    return out
```

计算滚动均值。默认最少有效样本数：

```text
min_periods = max(2, window // 3)
```

这样可以在序列前段尽早产生因子，但不会用过少样本产生过于不稳定的结果。

### 3.6 rolling_std

```python
def rolling_std(x: np.ndarray, window: int, min_periods: int | None = None) -> np.ndarray:
    if min_periods is None:
        min_periods = max(2, window // 3)
    total, count = rolling_sum_and_count(x, window)
    total_sq, _ = rolling_sum_and_count((x.astype(np.float64) ** 2).astype(np.float32), window)
    out = np.full(x.shape[0], np.nan, dtype=np.float32)
    valid = count >= min_periods
    mean = np.zeros_like(total, dtype=np.float64)
    mean[valid] = total[valid] / count[valid]
    var = np.zeros_like(total, dtype=np.float64)
    var[valid] = total_sq[valid] / count[valid] - mean[valid] ** 2
    out[valid] = np.sqrt(np.maximum(var[valid], 0.0)).astype(np.float32)
    return out
```

计算滚动标准差：

```text
std = sqrt(E[x^2] - E[x]^2)
```

用于衡量收益率波动、成交量波动。

## 4. 输入检查与列拆分

```python
if data.ndim != 2 or data.shape[1] != 5:
    raise ValueError("data must have shape (T, 5): [open, high, low, close, volume]")
```

确保输入是 `(T, 5)`。

```python
data = data.astype(np.float32, copy=False)
open_ = data[:, 0]
high = data[:, 1]
low = data[:, 2]
close = data[:, 3]
volume = data[:, 4]
n = data.shape[0]
```

拆分 OHLCV 五列。

## 5. 基础 log 变量

```python
log_open = safe_log(open_)
log_high = safe_log(high)
log_low = safe_log(low)
log_close = safe_log(close)
log_volume = np.log1p(np.where(volume >= 0.0, volume, np.nan)).astype(np.float32)
```

构造：

```text
log_open
log_high
log_low
log_close
log_volume = log(1 + volume)
```

成交量允许为 0，因此用 `log1p(volume)`。

## 6. 单根 K 线形态变量

```python
high_low_range = log_high - log_low
close_open_ret = log_close - log_open
high_open_ret = log_high - log_open
low_open_ret = log_low - log_open
one_bar_ret = lag_diff(log_close, 1)
abs_one_bar_ret = np.abs(one_bar_ret).astype(np.float32)
```

含义：

```text
high_low_range : 单根 K 线振幅，log(high / low)
close_open_ret : 单根 K 线实体方向，log(close / open)
high_open_ret  : 最高价相对开盘涨幅，log(high / open)
low_open_ret   : 最低价相对开盘跌幅，log(low / open)
one_bar_ret    : close-to-close 的 1 分钟收益
abs_one_bar_ret: 1 分钟收益绝对值
```

## 7. K 线内部位置

```python
price_range = high - low
close_location = safe_divide(close - low, price_range)
body_to_range = safe_divide(np.abs(close - open_), price_range)
upper_wick_to_range = safe_divide(high - np.maximum(open_, close), price_range)
lower_wick_to_range = safe_divide(np.minimum(open_, close) - low, price_range)
```

含义：

```text
close_location       : close 在 [low, high] 中的位置
body_to_range        : K 线实体长度 / 全振幅
upper_wick_to_range  : 上影线长度 / 全振幅
lower_wick_to_range  : 下影线长度 / 全振幅
```

`close_location` 接近 1 表示收在高位，接近 0 表示收在低位。

## 8. dataset_id 因子

```python
match = re.search(r"(\d+)$", dataset_name)
dataset_id = np.nan if match is None else int(match.group(1)) / 29.0
```

从 `dataset_name` 中提取编号，例如：

```text
dataset0  -> 0 / 29
dataset29 -> 29 / 29
```

这个因子用于给模型提供匿名标的 ID 信息。

注意：这不是外部数据，是评测系统正式传入的参数。

## 9. 初始 16 个基础因子

```python
features = [
    np.full(n, dataset_id, dtype=np.float32),
    log_open,
    log_high,
    log_low,
    log_close,
    log_volume,
    close_open_ret,
    high_open_ret,
    low_open_ret,
    high_low_range,
    close_location,
    body_to_range,
    upper_wick_to_range,
    lower_wick_to_range,
    one_bar_ret,
    abs_one_bar_ret,
]
```

索引如下：

| 索引 | 因子 | 含义 |
|---:|---|---|
| 0 | dataset_id | 匿名 dataset 编号归一化 |
| 1 | log_open | log(open) |
| 2 | log_high | log(high) |
| 3 | log_low | log(low) |
| 4 | log_close | log(close) |
| 5 | log_volume | log(1 + volume) |
| 6 | close_open_ret | log(close/open) |
| 7 | high_open_ret | log(high/open) |
| 8 | low_open_ret | log(low/open) |
| 9 | high_low_range | log(high/low) |
| 10 | close_location | close 在 high-low 区间中的位置 |
| 11 | body_to_range | 实体长度 / high-low |
| 12 | upper_wick_to_range | 上影线 / high-low |
| 13 | lower_wick_to_range | 下影线 / high-low |
| 14 | one_bar_ret | 1 分钟 close-to-close 收益 |
| 15 | abs_one_bar_ret | 1 分钟收益绝对值 |

## 10. 多周期动量因子

```python
vol_cache: dict[int, np.ndarray] = {}
for window in momentum_windows:
    momentum = lag_diff(log_close, window)
    std_window = max(5, window)
    if std_window not in vol_cache:
        vol_cache[std_window] = rolling_std(one_bar_ret, std_window)
    features.append(momentum)
    features.append(safe_divide(momentum, vol_cache[std_window]))
```

每个 `window` 生成两个因子：

```text
momentum_w = log(close_t / close_{t-w})
momentum_z_w = momentum_w / rolling_std(one_bar_ret, max(5, w))
```

第一个是原始动量，第二个是用近期波动率标准化后的动量。

动量窗口共有 12 个，因此生成：

```text
12 × 2 = 24 个因子
```

索引范围：

```text
16 - 39
```

具体索引：

| 索引 | 因子 |
|---:|---|
| 16 | momentum_1 |
| 17 | momentum_1 / std_5 |
| 18 | momentum_2 |
| 19 | momentum_2 / std_5 |
| 20 | momentum_3 |
| 21 | momentum_3 / std_5 |
| 22 | momentum_5 |
| 23 | momentum_5 / std_5 |
| 24 | momentum_10 |
| 25 | momentum_10 / std_10 |
| 26 | momentum_20 |
| 27 | momentum_20 / std_20 |
| 28 | momentum_30 |
| 29 | momentum_30 / std_30 |
| 30 | momentum_60 |
| 31 | momentum_60 / std_60 |
| 32 | momentum_120 |
| 33 | momentum_120 / std_120 |
| 34 | momentum_240 |
| 35 | momentum_240 / std_240 |
| 36 | momentum_480 |
| 37 | momentum_480 / std_480 |
| 38 | momentum_1440 |
| 39 | momentum_1440 / std_1440 |

## 11. 滚动统计因子

```python
for window in rolling_windows:
    ret_mean = rolling_mean(one_bar_ret, window)
    ret_std = rolling_std(one_bar_ret, window)
    abs_ret_mean = rolling_mean(abs_one_bar_ret, window)
    range_mean = rolling_mean(high_low_range, window)
    close_mean = rolling_mean(log_close, window)
    vol_mean = rolling_mean(log_volume, window)
    vol_std = rolling_std(log_volume, window)

    features.extend(
        [
            ret_mean,
            ret_std,
            abs_ret_mean,
            range_mean,
            log_close - close_mean,
            log_volume - vol_mean,
            safe_divide(log_volume - vol_mean, vol_std),
            safe_divide(high_low_range, range_mean),
        ]
    )
```

每个滚动窗口生成 8 个因子：

```text
ret_mean_w              : 过去 w 分钟平均收益
ret_std_w               : 过去 w 分钟收益波动率
abs_ret_mean_w          : 过去 w 分钟平均绝对收益
range_mean_w            : 过去 w 分钟平均 K 线振幅
price_deviation_w       : 当前 log_close - 过去 w 分钟均价
volume_deviation_w      : 当前 log_volume - 过去 w 分钟平均 log_volume
volume_z_w              : 成交量偏离 / 成交量滚动标准差
range_relative_w        : 当前振幅 / 过去 w 分钟平均振幅
```

滚动窗口共有 9 个，因此生成：

```text
9 × 8 = 72 个因子
```

索引范围：

```text
40 - 111
```

具体索引：

| 窗口 | 索引范围 | 因子顺序 |
|---:|---:|---|
| 5 | 40-47 | ret_mean, ret_std, abs_ret_mean, range_mean, price_dev, volume_dev, volume_z, range_relative |
| 10 | 48-55 | 同上 |
| 20 | 56-63 | 同上 |
| 30 | 64-71 | 同上 |
| 60 | 72-79 | 同上 |
| 120 | 80-87 | 同上 |
| 240 | 88-95 | 同上 |
| 480 | 96-103 | 同上 |
| 1440 | 104-111 | 同上 |

展开后：

| 索引 | 因子 |
|---:|---|
| 40 | ret_mean_5 |
| 41 | ret_std_5 |
| 42 | abs_ret_mean_5 |
| 43 | range_mean_5 |
| 44 | price_deviation_5 |
| 45 | volume_deviation_5 |
| 46 | volume_z_5 |
| 47 | range_relative_5 |
| 48 | ret_mean_10 |
| 49 | ret_std_10 |
| 50 | abs_ret_mean_10 |
| 51 | range_mean_10 |
| 52 | price_deviation_10 |
| 53 | volume_deviation_10 |
| 54 | volume_z_10 |
| 55 | range_relative_10 |
| 56 | ret_mean_20 |
| 57 | ret_std_20 |
| 58 | abs_ret_mean_20 |
| 59 | range_mean_20 |
| 60 | price_deviation_20 |
| 61 | volume_deviation_20 |
| 62 | volume_z_20 |
| 63 | range_relative_20 |
| 64 | ret_mean_30 |
| 65 | ret_std_30 |
| 66 | abs_ret_mean_30 |
| 67 | range_mean_30 |
| 68 | price_deviation_30 |
| 69 | volume_deviation_30 |
| 70 | volume_z_30 |
| 71 | range_relative_30 |
| 72 | ret_mean_60 |
| 73 | ret_std_60 |
| 74 | abs_ret_mean_60 |
| 75 | range_mean_60 |
| 76 | price_deviation_60 |
| 77 | volume_deviation_60 |
| 78 | volume_z_60 |
| 79 | range_relative_60 |
| 80 | ret_mean_120 |
| 81 | ret_std_120 |
| 82 | abs_ret_mean_120 |
| 83 | range_mean_120 |
| 84 | price_deviation_120 |
| 85 | volume_deviation_120 |
| 86 | volume_z_120 |
| 87 | range_relative_120 |
| 88 | ret_mean_240 |
| 89 | ret_std_240 |
| 90 | abs_ret_mean_240 |
| 91 | range_mean_240 |
| 92 | price_deviation_240 |
| 93 | volume_deviation_240 |
| 94 | volume_z_240 |
| 95 | range_relative_240 |
| 96 | ret_mean_480 |
| 97 | ret_std_480 |
| 98 | abs_ret_mean_480 |
| 99 | range_mean_480 |
| 100 | price_deviation_480 |
| 101 | volume_deviation_480 |
| 102 | volume_z_480 |
| 103 | range_relative_480 |
| 104 | ret_mean_1440 |
| 105 | ret_std_1440 |
| 106 | abs_ret_mean_1440 |
| 107 | range_mean_1440 |
| 108 | price_deviation_1440 |
| 109 | volume_deviation_1440 |
| 110 | volume_z_1440 |
| 111 | range_relative_1440 |

## 12. 最终拼接

```python
return np.column_stack(features).astype(np.float32, copy=False)
```

将所有一维因子按列拼接，形成 `(T, 112)` 的二维矩阵。

## 13. 当前因子总览

当前共有：

```text
基础因子       16 个
多周期动量     24 个
滚动统计       72 个
合计          112 个
```

## 14. 当前因子的特点

优点：

```text
全部因果
计算速度快
覆盖短中长期趋势
覆盖波动率与成交量异常
对 A股科创板组表现较好
```

不足：

```text
缺少专门的短周期反转因子
缺少长短周期动量冲突因子
缺少波动率压缩/扩张比例因子
缺少成交量冲击与收益方向的交互因子
缺少针对 crypto 的极端波动后恢复/延续因子
没有区分不同市场组的专属因子
```

这些不足是后续改进 crypto 与 unknown 组特征工程的主要方向。
