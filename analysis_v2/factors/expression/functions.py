"""统一表达式函数实现 — 所有表达式引擎共享的单一函数库。"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ...indicators import (
    adx as _ind_adx,
)
from ...indicators import (
    atr as _ind_atr,
)
from ...indicators import (
    boll as _ind_boll,
)
from ...indicators import (
    cci as _ind_cci,
)
from ...indicators import (
    kdj as _ind_kdj,
)
from ...indicators import (
    macd as _ind_macd,
)
from ...indicators import (
    obv as _ind_obv,
)
from ...indicators import (
    rsi as _ind_rsi,
)
from ...indicators import (
    vwma as _ind_vwma,
)
from ...indicators import (
    wma as _ind_wma,
)
from ...indicators import (
    wr as _ind_wr,
)


def _to_scalar(v: Any) -> Any:
    if isinstance(v, pd.Series):
        return v.iloc[0] if len(v) > 0 else np.nan
    return v


def _ensure_series(v: Any) -> pd.Series:
    """确保输入为 pd.Series。"""
    if isinstance(v, pd.Series):
        return v
    return pd.Series(v)


# ── 移动平均 ──


def SMA(series: pd.Series, timeperiod: int = 30) -> pd.Series:
    timeperiod = int(_to_scalar(timeperiod))
    return series.rolling(window=timeperiod, min_periods=1).mean()


def MA(series: pd.Series, timeperiod: int = 30) -> pd.Series:
    return SMA(series, timeperiod)


def EMA(series: pd.Series, span: int = 30) -> pd.Series:
    span = int(_to_scalar(span))
    return series.ewm(span=span, adjust=False).mean()


def DMA(series: pd.Series, alpha: float | pd.Series) -> pd.Series:
    if isinstance(alpha, (int, float)):
        return series.ewm(alpha=alpha, adjust=False).mean()
    alpha_array = np.array(alpha)
    alpha_array[np.isnan(alpha_array)] = 1.0
    result = np.zeros(len(series))
    series_array = series.values if isinstance(series, pd.Series) else series
    result[0] = series_array[0]
    for i in range(1, len(series_array)):
        result[i] = (
            alpha_array[i] * series_array[i] + (1 - alpha_array[i]) * result[i - 1]
        )
    if isinstance(series, pd.Series):
        return pd.Series(result, index=series.index)
    return result


# ── 滚动聚合 ──


def SUM(series: pd.Series, n: int = 5) -> pd.Series:
    n = int(_to_scalar(n))
    return series.rolling(window=n, min_periods=1).sum()


def STD(series: pd.Series, n: int = 5) -> pd.Series:
    n = int(_to_scalar(n))
    return series.rolling(window=n, min_periods=1).std()


def AVE(series: pd.Series, n: int = 5) -> pd.Series:
    n = int(_to_scalar(n))
    return series.rolling(window=n, min_periods=1).mean()


def HHV(series: pd.Series, n: int = 5) -> pd.Series:
    n = int(_to_scalar(n))
    return series.rolling(window=n, min_periods=1).max()


def LLV(series: pd.Series, n: int = 5) -> pd.Series:
    n = int(_to_scalar(n))
    return series.rolling(window=n, min_periods=1).min()


# ── 引用 / 移位 / 差分 ──


def REF(series: pd.Series, n: int = 1) -> pd.Series:
    n = int(_to_scalar(n))
    return series.shift(n)


def DIFF(series: pd.Series, n: int = 1) -> pd.Series:
    n = int(_to_scalar(n))
    series = _ensure_series(series)
    return series.diff(n)


def SLOPE(series: pd.Series, n: int) -> pd.Series:
    n = int(_to_scalar(n))
    series = _ensure_series(series)

    def _slope(x):
        if len(x) < 2:
            return 0.0
        return np.polyfit(range(len(x)), x, deg=1)[0]

    return series.rolling(window=n).apply(_slope, raw=True)


# ── 条件 / 计数 ──


def COUNT(condition, n: int = 5):
    n = int(_to_scalar(n))
    condition = _ensure_series(condition)
    return condition.rolling(window=n, min_periods=1).sum()


def EVERY(condition, n: int = 5):
    n = int(_to_scalar(n))
    condition = _ensure_series(condition)
    return condition.rolling(window=n, min_periods=1).apply(
        lambda x: np.all(x), raw=True
    )


def EXIST(condition, n: int = 5):
    n = int(_to_scalar(n))
    condition = _ensure_series(condition)
    return condition.rolling(window=n, min_periods=1).apply(
        lambda x: np.any(x), raw=True
    )


def BARSLAST(condition):
    condition = _ensure_series(condition)
    idx = np.arange(len(condition))
    true_idx = np.where(condition.values, idx, -1)
    last_true = np.maximum.accumulate(true_idx)
    result = np.where(last_true >= 0, idx - last_true, len(condition))
    return pd.Series(result, index=condition.index)


def BARSLASTCOUNT(condition):
    condition = _ensure_series(condition)
    result = np.zeros(len(condition), dtype=int)
    count = 0
    for i in range(len(condition)):
        if condition.iloc[i]:
            count += 1
            result[i] = count
        else:
            count = 0
            result[i] = 0
    return pd.Series(result, index=condition.index)


# ── 交叉 / 方向 ──


def CROSS(x, y):
    x, y = _ensure_series(x), _ensure_series(y)
    return (x > y) & (x.shift(1) <= y.shift(1))


def UP(series, n: int = 1):
    n = int(_to_scalar(n))
    series = _ensure_series(series)
    return series > series.shift(n)


def DOWN(series, n: int = 1):
    n = int(_to_scalar(n))
    series = _ensure_series(series)
    return series < series.shift(n)


# ── 条件选择 ──


def IF(condition, true_value, false_value=0):
    condition = _ensure_series(condition)
    if isinstance(true_value, pd.Series) and len(true_value) != len(condition):
        true_value = true_value.reindex(condition.index)
    if isinstance(false_value, pd.Series) and len(false_value) != len(condition):
        false_value = false_value.reindex(condition.index)
    return pd.Series(
        np.where(condition, true_value, false_value), index=condition.index
    )


def BETWEEN(series, lower, upper):
    series = _ensure_series(series)
    return (series >= lower) & (series <= upper)


# ── 元素级数学 ──


def MAX(series1, series2):
    return np.maximum(series1, series2)


def MIN(series1, series2):
    return np.minimum(series1, series2)


def ABS(series):
    series = _ensure_series(series)
    return series.abs()


def SQRT(series):
    series = _ensure_series(series)
    return np.sqrt(series)


def LN(series):
    series = _ensure_series(series)
    return np.log(series)


def POW(series, n):
    series = _ensure_series(series)
    return np.power(series, n)


# ── 技术指标（委托 indicators/ 包） ──


def RSI(series: pd.Series, timeperiod: int = 14) -> pd.Series:
    timeperiod = int(_to_scalar(timeperiod))
    return _ind_rsi(series, window=timeperiod)


def MACD(
    series: pd.Series,
    fastperiod: int = 12,
    slowperiod: int = 26,
    signalperiod: int = 9,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    fastperiod = int(_to_scalar(fastperiod))
    slowperiod = int(_to_scalar(slowperiod))
    signalperiod = int(_to_scalar(signalperiod))
    return _ind_macd(series, fast=fastperiod, slow=slowperiod, signal=signalperiod)


def ATR(
    high: pd.Series, low: pd.Series, close: pd.Series, timeperiod: int = 14
) -> pd.Series:
    timeperiod = int(_to_scalar(timeperiod))
    return _ind_atr(high, low, close, window=timeperiod)


def OBV(close: pd.Series, volume: pd.Series) -> pd.Series:
    return _ind_obv(close, volume)


def BBANDS(
    series: pd.Series,
    timeperiod: int = 20,
    nbdevup: float = 2,
    nbdevdn: float = 2,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    timeperiod = int(_to_scalar(timeperiod))
    nbdevup = float(_to_scalar(nbdevup))
    return _ind_boll(series, window=timeperiod, num_std=nbdevup)


def CCI(
    high: pd.Series, low: pd.Series, close: pd.Series, timeperiod: int = 14
) -> pd.Series:
    timeperiod = int(_to_scalar(timeperiod))
    return _ind_cci(high, low, close, window=timeperiod)


def ADX(
    high: pd.Series, low: pd.Series, close: pd.Series, timeperiod: int = 14
) -> pd.Series:
    timeperiod = int(_to_scalar(timeperiod))
    return _ind_adx(high, low, close, window=timeperiod)


def KDJ(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    n: int = 9,
    m1: int = 3,
    m2: int = 3,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    n = int(_to_scalar(n))
    m1 = int(_to_scalar(m1))
    m2 = int(_to_scalar(m2))
    return _ind_kdj(high, low, close, n=n, m1=m1, m2=m2)


def WR(
    high: pd.Series, low: pd.Series, close: pd.Series, timeperiod: int = 14
) -> pd.Series:
    timeperiod = int(_to_scalar(timeperiod))
    return _ind_wr(high, low, close, window=timeperiod)


def WMA(series: pd.Series, timeperiod: int = 30) -> pd.Series:
    timeperiod = int(_to_scalar(timeperiod))
    return _ind_wma(series, window=timeperiod)


def VWMA(close: pd.Series, volume: pd.Series, timeperiod: int = 20) -> pd.Series:
    timeperiod = int(_to_scalar(timeperiod))
    return _ind_vwma(close, volume, window=timeperiod)


# ── 时间序列滚动函数 ──


def ts_mean(series: pd.Series, window: int) -> pd.Series:
    window = int(_to_scalar(window))
    return series.rolling(window=window).mean()


def ts_sum(series: pd.Series, window: int) -> pd.Series:
    window = int(_to_scalar(window))
    return series.rolling(window=window).sum()


def ts_std(series: pd.Series, window: int) -> pd.Series:
    window = int(_to_scalar(window))
    return series.rolling(window=window).std()


def ts_max(series: pd.Series, window: int) -> pd.Series:
    window = int(_to_scalar(window))
    return series.rolling(window=window).max()


def ts_min(series: pd.Series, window: int) -> pd.Series:
    window = int(_to_scalar(window))
    return series.rolling(window=window).min()


def ts_rank(series: pd.Series, window: int) -> pd.Series:
    window = int(_to_scalar(window))
    return series.rolling(window).apply(
        lambda x: pd.Series(x).rank().iloc[-1] / len(x) if len(x) > 0 else np.nan,
        raw=True,
    )


# ── 函数注册表（供 ExpressionFactor 和 formula/ 使用） ──

EXPRESSION_FUNCS = {
    "SMA": SMA,
    "MA": MA,
    "EMA": EMA,
    "REF": REF,
    "HHV": HHV,
    "LLV": LLV,
    "SUM": SUM,
    "AVE": AVE,
    "MEAN": AVE,
    "STD": STD,
    "COUNT": COUNT,
    "EVERY": EVERY,
    "EXIST": EXIST,
    "CROSS": CROSS,
    "UP": UP,
    "DOWN": DOWN,
    "IF": IF,
    "BETWEEN": BETWEEN,
    "MAX": MAX,
    "MIN": MIN,
    "BARSLAST": BARSLAST,
    "BARSLASTCOUNT": BARSLASTCOUNT,
    "DIFF": DIFF,
    "SLOPE": SLOPE,
    "ABS": ABS,
    "SQRT": SQRT,
    "LN": LN,
    "LOG": LN,
    "POW": POW,
    "DMA": DMA,
    "RSI": RSI,
    "MACD": MACD,
    "ATR": ATR,
    "OBV": OBV,
    "BBANDS": BBANDS,
    "CCI": CCI,
    "ADX": ADX,
    "KDJ": KDJ,
    "WR": WR,
    "WMA": WMA,
    "VWMA": VWMA,
    "ts_mean": ts_mean,
    "TS_MEAN": ts_mean,
    "ts_sum": ts_sum,
    "TS_SUM": ts_sum,
    "ts_std": ts_std,
    "TS_STD": ts_std,
    "ts_max": ts_max,
    "TS_MAX": ts_max,
    "ts_min": ts_min,
    "TS_MIN": ts_min,
    "ts_rank": ts_rank,
    "TS_RANK": ts_rank,
}
