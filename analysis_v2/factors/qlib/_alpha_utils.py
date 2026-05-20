"""Qlib Alpha101/Alpha191 factor implementations (qlib-free).

Migrated from qlib DSL expression engine to pure pandas/numpy.
Implements a representative subset of Alpha101 and Alpha191 factors
using the FactorRegistry pattern and AbstractDataSource.

每个因子包含 detail 字段，提供数据来源、构造方法、经济含义等详细说明。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ...core.config import FACTOR_FALLBACK_COUNT
from ...core.utils import safe_divide
from ..base import Factor, FactorRegistry

# =====================================================================
# Time-series helper functions
# =====================================================================


def ts_rank(series: pd.Series, window: int) -> pd.Series:
    """Rolling rank of the last value within the window, normalized to [0,1]."""
    values = np.asarray(series.values, dtype=np.float64)
    n = len(values)
    if n < window:
        return pd.Series(np.full(n, np.nan), index=series.index)
    result = np.full(n, np.nan, dtype=np.float64)
    for i in range(window - 1, n):
        w = values[i - window + 1 : i + 1]
        if np.isnan(w[-1]):
            continue
        valid = ~np.isnan(w)
        nv = np.sum(valid)
        if nv > 0:
            result[i] = np.sum(w[valid] <= w[-1]) / nv
    return pd.Series(result, index=series.index)


def ts_sum(series: pd.Series, window: int) -> pd.Series:
    """Rolling sum."""
    return series.rolling(window).sum()


def ts_mean(series: pd.Series, window: int) -> pd.Series:
    """Rolling mean."""
    return series.rolling(window).mean()


def ts_std(series: pd.Series, window: int) -> pd.Series:
    """Rolling standard deviation."""
    return series.rolling(window).std()


def ts_max(series: pd.Series, window: int) -> pd.Series:
    """Rolling max."""
    return series.rolling(window).max()


def ts_min(series: pd.Series, window: int) -> pd.Series:
    """Rolling min."""
    return series.rolling(window).min()


def ts_argmax(series: pd.Series, window: int) -> pd.Series:
    """Rolling index of max value (0-based within window), NaN-safe."""
    values = np.asarray(series.values, dtype=np.float64)
    n = len(values)
    if n < window:
        return pd.Series(np.full(n, np.nan), index=series.index)
    result = np.full(n, np.nan, dtype=np.float64)
    for i in range(window - 1, n):
        w = values[i - window + 1 : i + 1]
        valid = ~np.isnan(w)
        nv = np.sum(valid)
        if nv > 0:
            result[i] = np.where(valid)[0][np.argmax(w[valid])]
    return pd.Series(result, index=series.index)


def ts_argmin(series: pd.Series, window: int) -> pd.Series:
    """Rolling index of min value (0-based within window), NaN-safe."""
    values = np.asarray(series.values, dtype=np.float64)
    n = len(values)
    if n < window:
        return pd.Series(np.full(n, np.nan), index=series.index)
    result = np.full(n, np.nan, dtype=np.float64)
    for i in range(window - 1, n):
        w = values[i - window + 1 : i + 1]
        valid = ~np.isnan(w)
        nv = np.sum(valid)
        if nv > 0:
            result[i] = np.where(valid)[0][np.argmin(w[valid])]
    return pd.Series(result, index=series.index)


def ts_sma(series: pd.Series, window: int, weight: int = 1) -> pd.Series:
    """
    Qlib-style SMA (Simple Moving Average with exponential decay).
    Formula: SMA(X, N, M) = (M * X + (N - M) * SMA_prev) / N
    When weight=1, this is equivalent to: SMA = (X + (N-1) * SMA_prev) / N
    Uses rolling mean for proper warmup.
    """
    if window <= 0:
        return pd.Series(np.nan, index=series.index)
    return series.rolling(window).mean()


def corr(s1: pd.Series, s2: pd.Series, window: int) -> pd.Series:
    """Alias for correlation."""
    return correlation(s1, s2, window)


def delay(series: pd.Series, days: int) -> pd.Series:
    """Shift series by `days` periods (qlib Ref)."""
    return series.shift(days)


def delta(series: pd.Series, period: int = 1) -> pd.Series:
    """Difference over `period` periods."""
    return series.diff(period)


def rank(data: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    """
    排名算子。
    如果是 Series，执行时间序列排名（rolling rank 的简化版，对所有历史数据排名）。
    如果是 DataFrame，执行截面排名（标准 Alpha101 定义）。
    """
    if isinstance(data, pd.DataFrame):
        return data.rank(axis=1, pct=True)
    return data.rank(pct=True)


def signed_power(series: pd.Series, exp: float) -> pd.Series:
    """Signed power: sign(x) * |x|^exp."""
    return np.sign(series) * np.abs(series) ** exp


def correlation(s1: pd.Series, s2: pd.Series, window: int) -> pd.Series:
    """Rolling correlation."""
    return s1.rolling(window).corr(s2)


def covariance(s1: pd.Series, s2: pd.Series, window: int) -> pd.Series:
    """Rolling covariance."""
    return s1.rolling(window).cov(s2)


def log(series: pd.Series) -> pd.Series:
    """Natural logarithm."""
    return np.log(series)


def abs_val(series: pd.Series) -> pd.Series:
    """Absolute value."""
    return np.abs(series)


def sign(series: pd.Series) -> pd.Series:
    """Sign function."""
    return np.sign(series)


def scale(series: pd.Series, target_sum: float = 1.0) -> pd.Series:
    """Scale series so that sum of absolute values equals target_sum."""
    total = np.abs(series).sum()
    if total == 0:
        return series
    return series * target_sum / total


def returns(close: pd.Series) -> pd.Series:
    """Simple returns."""
    return close.pct_change(fill_method=None)


def vwap(df: pd.DataFrame) -> pd.Series:
    """Volume-weighted average price."""
    if "amount" in df.columns and "volume" in df.columns:
        return safe_divide(df["amount"], df["volume"])
    return (df["high"] + df["low"] + df["close"]) / 3


def _ternary(
    condition: pd.Series, true_val: pd.Series, false_val: pd.Series
) -> pd.Series:
    """Element-wise ternary operator (condition ? true_val : false_val)."""
    return pd.Series(np.where(condition, true_val, false_val), index=condition.index)


def decay_linear(series: pd.Series, window: int) -> pd.Series:
    """Weighted moving average with linearly decaying weights."""
    values = np.asarray(series.values, dtype=np.float64)
    n = len(values)
    if n < window:
        return pd.Series(np.full(n, np.nan), index=series.index)
    weights = np.arange(1, window + 1, dtype=np.float64)
    weights = weights / np.sum(weights)
    result = np.full(n, np.nan, dtype=np.float64)
    for i in range(window - 1, n):
        w = values[i - window + 1 : i + 1]
        if np.any(np.isnan(w)):
            continue
        result[i] = np.dot(w, weights)
    return pd.Series(result, index=series.index)


