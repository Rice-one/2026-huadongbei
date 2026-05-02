import re

import numpy as np


def generate_factors(dataset_name: str, data: np.ndarray) -> np.ndarray:
    """Generate causal OHLCV factors.

    Input columns are [open, high, low, close, volume].
    All features use only current and historical rows.
    """
    momentum_windows = (1, 2, 3, 5, 10, 20, 30, 60, 120, 240, 480, 1440)
    rolling_windows = (5, 10, 20, 30, 60, 120, 240, 480, 1440)
    eps = np.float32(1e-12)

    def safe_log(x: np.ndarray) -> np.ndarray:
        return np.where(x > 0.0, np.log(x), np.nan).astype(np.float32)

    def safe_divide(num: np.ndarray, den: np.ndarray) -> np.ndarray:
        return np.divide(
            num,
            den,
            out=np.full_like(num, np.nan, dtype=np.float32),
            where=np.abs(den) > eps,
        ).astype(np.float32)

    def lag_diff(x: np.ndarray, lag: int) -> np.ndarray:
        out = np.full(x.shape[0], np.nan, dtype=np.float32)
        if lag < x.shape[0]:
            out[lag:] = x[lag:] - x[:-lag]
        return out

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

    def rolling_mean(x: np.ndarray, window: int, min_periods: int | None = None) -> np.ndarray:
        if min_periods is None:
            min_periods = max(2, window // 3)
        total, count = rolling_sum_and_count(x, window)
        out = np.full(x.shape[0], np.nan, dtype=np.float32)
        valid = count >= min_periods
        out[valid] = (total[valid] / count[valid]).astype(np.float32)
        return out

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

    if data.ndim != 2 or data.shape[1] != 5:
        raise ValueError("data must have shape (T, 5): [open, high, low, close, volume]")

    data = data.astype(np.float32, copy=False)
    open_ = data[:, 0]
    high = data[:, 1]
    low = data[:, 2]
    close = data[:, 3]
    volume = data[:, 4]
    n = data.shape[0]

    log_open = safe_log(open_)
    log_high = safe_log(high)
    log_low = safe_log(low)
    log_close = safe_log(close)
    log_volume = np.log1p(np.where(volume >= 0.0, volume, np.nan)).astype(np.float32)

    high_low_range = log_high - log_low
    close_open_ret = log_close - log_open
    high_open_ret = log_high - log_open
    low_open_ret = log_low - log_open
    one_bar_ret = lag_diff(log_close, 1)
    abs_one_bar_ret = np.abs(one_bar_ret).astype(np.float32)

    price_range = high - low
    close_location = safe_divide(close - low, price_range)
    body_to_range = safe_divide(np.abs(close - open_), price_range)
    upper_wick_to_range = safe_divide(high - np.maximum(open_, close), price_range)
    lower_wick_to_range = safe_divide(np.minimum(open_, close) - low, price_range)

    match = re.search(r"(\d+)$", dataset_name)
    dataset_id = np.nan if match is None else int(match.group(1)) / 29.0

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

    vol_cache: dict[int, np.ndarray] = {}
    for window in momentum_windows:
        momentum = lag_diff(log_close, window)
        std_window = max(5, window)
        if std_window not in vol_cache:
            vol_cache[std_window] = rolling_std(one_bar_ret, std_window)
        features.append(momentum)
        features.append(safe_divide(momentum, vol_cache[std_window]))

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

    return np.column_stack(features).astype(np.float32, copy=False)
