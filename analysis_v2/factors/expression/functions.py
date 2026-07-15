"""统一表达式函数实现 — 所有表达式引擎共享的单一函数库。

warm-up 口径说明（P1-6）：SMA/STD/AVE/HHV/LLV/SUM/COUNT 统一用
min_periods=1（窗口不足也出残缺窗口的值，不等 NaN），而 SLOPE 用
pandas 默认 min_periods=n（窗口不足才出 NaN，更严格）。两者口径不一致，
且 min_periods=1 版本会在因子热身期给出基于残缺窗口的"虚假"早期值。

这是已知的历史遗留不一致，此处刻意保留而非静默改掉：统一为严格口径会
改变这些函数在热身期的历史输出，进而影响所有依赖它们的存量因子面板
（GA 挖掘、评估、回测等），需要先评估影响面并重算下游面板，而不是在一次
不相关的 patch 里顺带切换。如需统一，请先明确目标口径（推荐严格
min_periods=n，与 SLOPE/pandas 默认一致），再单独排期重算。
"""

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
    if n < 1:
        raise ValueError(f"SUM: n must be >= 1, got {n}")
    return series.rolling(window=n, min_periods=1).sum()


def STD(series: pd.Series, n: int = 5) -> pd.Series:
    n = int(_to_scalar(n))
    if n < 1:
        raise ValueError(f"STD: n must be >= 1, got {n}")
    return series.rolling(window=n, min_periods=1).std()


def AVE(series: pd.Series, n: int = 5) -> pd.Series:
    n = int(_to_scalar(n))
    if n < 1:
        raise ValueError(f"AVE: n must be >= 1, got {n}")
    return series.rolling(window=n, min_periods=1).mean()


def HHV(series: pd.Series, n: int = 5) -> pd.Series:
    n = int(_to_scalar(n))
    if n < 1:
        raise ValueError(f"HHV: n must be >= 1, got {n}")
    return series.rolling(window=n, min_periods=1).max()


def LLV(series: pd.Series, n: int = 5) -> pd.Series:
    n = int(_to_scalar(n))
    if n < 1:
        raise ValueError(f"LLV: n must be >= 1, got {n}")
    return series.rolling(window=n, min_periods=1).min()


# ── 引用 / 移位 / 差分 ──


def REF(series: pd.Series, n: int = 1) -> pd.Series:
    n = int(_to_scalar(n))
    if n < 0:
        msg = f"REF: n must be >= 0, got {n}"
        raise ValueError(msg)
    return series.shift(n)


def DIFF(series: pd.Series, n: int = 1) -> pd.Series:
    n = int(_to_scalar(n))
    if n < 0:
        msg = f"DIFF: n must be >= 0, got {n}"
        raise ValueError(msg)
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
        lambda x: float(np.all(x[~np.isnan(x)])) if np.any(~np.isnan(x)) else np.nan,
        raw=True,
    )


def EXIST(condition, n: int = 5):
    n = int(_to_scalar(n))
    condition = _ensure_series(condition)
    return condition.rolling(window=n, min_periods=1).apply(
        lambda x: float(np.any(x[~np.isnan(x)])) if np.any(~np.isnan(x)) else np.nan,
        raw=True,
    )


def BARSLAST(condition):
    condition = _ensure_series(condition)
    # NaN 视为 False（不计为"发生过"的事件），而非用 np.where 的 truthy
    # 语义把 NaN 当真值处理——float NaN 在 numpy 里是非零值，会被误判为条件成立。
    cond_bool = condition.fillna(False).astype(bool)  # noqa: FBT003
    idx = np.arange(len(condition))
    true_idx = np.where(cond_bool.to_numpy(), idx, -1)
    last_true = np.maximum.accumulate(true_idx)
    result = np.where(last_true >= 0, idx - last_true, len(condition))
    return pd.Series(result, index=condition.index)


def BARSLASTCOUNT(condition):
    condition = _ensure_series(condition)
    result = np.zeros(len(condition), dtype=int)
    count = 0
    for i in range(len(condition)):
        if pd.isna(condition.iloc[i]):
            count = 0
            result[i] = 0
        elif condition.iloc[i]:
            count += 1
            result[i] = count
        else:
            count = 0
            result[i] = 0
    return pd.Series(result, index=condition.index)


# ── 交叉 / 方向 ──


def CROSS(x, y):
    x, y = _ensure_series(x), _ensure_series(y)
    x_prev = x.shift(1)
    y_prev = y.shift(1)
    return ((x > y) & (x_prev <= y_prev)).where(
        x_prev.notna() & y_prev.notna(), other=False
    )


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
    # np.where 对 float NaN 按 truthy 处理（NaN 非零），会把缺失条件误判为
    # True 并选中 true_value；这里显式把 NaN 位置的结果强制为 NaN，让缺失
    # 向下游传播而不是被静默当作条件成立。
    is_na = condition.isna()
    cond_bool = condition.fillna(False).astype(bool)  # noqa: FBT003
    result = pd.Series(
        np.where(cond_bool, true_value, false_value), index=condition.index
    )
    return result.where(~is_na, other=np.nan)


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
    return series.rolling(window).apply(_ts_rank_apply, raw=True)


def _ts_rank_apply(x: np.ndarray) -> float:
    if len(x) < 2 or np.isnan(x[-1]):
        return np.nan
    valid = x[~np.isnan(x)]
    if len(valid) < 2:
        return np.nan
    last_val = x[-1]
    rank_low = np.count_nonzero(valid < last_val) + 1
    rank_high = np.count_nonzero(valid <= last_val)
    return float((rank_low + rank_high) / 2.0 / len(x))


# ── 元素级单参数算子 ──


def sign(series: pd.Series) -> pd.Series:
    series = _ensure_series(series)
    return np.sign(series)


def exp(series: pd.Series) -> pd.Series:
    series = _ensure_series(series)
    return np.exp(series.clip(-500, 500))


def tanh(series: pd.Series) -> pd.Series:
    series = _ensure_series(series)
    return np.tanh(series)


def sigmoid(series: pd.Series) -> pd.Series:
    series = _ensure_series(series)
    return 1.0 / (1.0 + np.exp(-series.clip(-500, 500)))


def scale(series: pd.Series) -> pd.Series:
    """Min-max normalize to [0, 1]."""
    series = _ensure_series(series)
    s_min, s_max = series.min(), series.max()
    return (series - s_min) / (s_max - s_min + 1e-10)


# ── 扩展时序算子 ──


def ts_shift(series: pd.Series, window: int) -> pd.Series:
    return REF(series, window)


def ts_delta(series: pd.Series, window: int) -> pd.Series:
    return DIFF(series, window)


def decay_linear(series: pd.Series, window: int) -> pd.Series:
    """Linear decay weighted average: weights = [1, 2, ..., N]."""
    window = int(_to_scalar(window))
    series = _ensure_series(series)

    try:
        from . import _numba_kernels as _nk

        if _nk.HAS_NUMBA:
            return pd.Series(
                _nk.decay_linear_roll(series.to_numpy(dtype=float), window),
                index=series.index,
            )
    except Exception:
        pass

    def _decay(x: np.ndarray) -> float:
        n = len(x)
        if n == 0:
            return np.nan
        w = np.arange(1, n + 1, dtype=float)
        return float(np.dot(x, w) / w.sum())

    return series.rolling(window, min_periods=1).apply(_decay, raw=True)


def ts_product(series: pd.Series, window: int) -> pd.Series:
    window = int(_to_scalar(window))
    return series.rolling(window, min_periods=1).apply(np.prod, raw=True)


def product(series: pd.Series, window: int) -> pd.Series:
    return ts_product(series, window)


def ts_av_diff(series: pd.Series, window: int) -> pd.Series:
    """Deviation from rolling mean: x - ts_mean(x, N)."""
    window = int(_to_scalar(window))
    return series - series.rolling(window, min_periods=1).mean()


def ts_zscore(series: pd.Series, window: int) -> pd.Series:
    """Rolling z-score over N periods."""
    window = int(_to_scalar(window))
    m = series.rolling(window, min_periods=1).mean()
    s = series.rolling(window, min_periods=1).std()
    return (series - m) / (s + 1e-10)


def ts_argmax(series: pd.Series, window: int) -> pd.Series:
    window = int(_to_scalar(window))
    return series.rolling(window, min_periods=1).apply(
        lambda x: float(np.argmax(x)), raw=True
    )


def ts_argmin(series: pd.Series, window: int) -> pd.Series:
    window = int(_to_scalar(window))
    return series.rolling(window, min_periods=1).apply(
        lambda x: float(np.argmin(x)), raw=True
    )


def ts_corr(series1: pd.Series, series2: pd.Series, window: int) -> pd.Series:
    window = int(_to_scalar(window))
    return series1.rolling(window, min_periods=1).corr(series2)


def ts_cov(series1: pd.Series, series2: pd.Series, window: int) -> pd.Series:
    window = int(_to_scalar(window))
    return series1.rolling(window, min_periods=1).cov(series2)


# ── 二元 / 三元算子 ──


def sign_power(base: pd.Series, exp_val: float | pd.Series) -> pd.Series:
    """sign(x) * |x|^exp — preserves sign through power."""
    base = _ensure_series(base)
    return np.sign(base) * (np.abs(base) ** exp_val)


def power(base: pd.Series, exp_val: float | pd.Series) -> pd.Series:
    return POW(base, exp_val)


def clip(x: pd.Series, lower: float, upper: float) -> pd.Series:
    x = _ensure_series(x)
    return x.clip(lower=float(_to_scalar(lower)), upper=float(_to_scalar(upper)))


def where(condition, true_val, false_val=0.0) -> pd.Series:
    """Conditional selection: where(cond, t, f). Uses Series.where semantics."""
    condition = _ensure_series(condition)
    if isinstance(true_val, (int, float)):
        true_val = pd.Series(true_val, index=condition.index)
    else:
        true_val = _ensure_series(true_val)
    if isinstance(false_val, (int, float)):
        false_val = pd.Series(false_val, index=condition.index)
    else:
        false_val = _ensure_series(false_val)
    return true_val.where(condition.astype(bool), false_val)


# ── 截面算子（单票模式：Series 内排名） ──


def rank(series: pd.Series) -> pd.Series:
    """Percentile rank within the series (single-stock / time-series context).

    For cross-sectional rank across symbols, use
    ``evaluate_panel_expression('rank(close)', panel, raw_columns=...)``.
    """
    series = _ensure_series(series)
    return series.rank(pct=True)


def zscore(series: pd.Series) -> pd.Series:
    """Z-score within the series (single-stock / time-series context).

    For cross-sectional z-score across symbols, use
    ``evaluate_panel_expression('zscore(close)', panel, raw_columns=...)``.
    """
    series = _ensure_series(series)
    m = series.mean()
    s = series.std()
    return (series - m) / (s + 1e-10)


def group_rank(series: pd.Series, group: Any = None) -> pd.Series:
    """无 group 时等同 rank；有 group 标签时组内 pct rank。"""
    from .phase2_ops import group_rank_cs

    return group_rank_cs(series, group)


def group_zscore(series: pd.Series, group: Any = None) -> pd.Series:
    """无 group 时等同 zscore；有 group 标签时组内 zscore。"""
    from .phase2_ops import group_zscore_cs

    return group_zscore_cs(series, group)


# ── 特殊算子 ──


def trade_when(condition, alpha, hold_value: float = 0.0) -> pd.Series:
    """When condition is True, use alpha; otherwise hold previous value."""
    condition = _ensure_series(condition).astype(bool)
    alpha = _ensure_series(alpha)
    hold_value = float(_to_scalar(hold_value))
    result = pd.Series(np.nan, index=condition.index)
    prev = hold_value
    for i in condition.index:
        if condition.loc[i]:
            prev = alpha.loc[i]
        result.loc[i] = prev
    return result


def boll_upper(series: pd.Series, window: int = 20, num_std: float = 2.0) -> pd.Series:
    window = int(_to_scalar(window))
    num_std = float(_to_scalar(num_std))
    m = series.rolling(window, min_periods=1).mean()
    s = series.rolling(window, min_periods=1).std()
    return m + num_std * s


def boll_lower(series: pd.Series, window: int = 20, num_std: float = 2.0) -> pd.Series:
    window = int(_to_scalar(window))
    num_std = float(_to_scalar(num_std))
    m = series.rolling(window, min_periods=1).mean()
    s = series.rolling(window, min_periods=1).std()
    return m - num_std * s


def boll_mid(series: pd.Series, window: int = 20) -> pd.Series:
    window = int(_to_scalar(window))
    return series.rolling(window, min_periods=1).mean()


def adv(series: pd.Series, window: int = 20) -> pd.Series:
    """N-day average daily volume."""
    window = int(_to_scalar(window))
    return series.rolling(window=window, min_periods=1).mean()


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
    "obv": OBV,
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
    # 元素级
    "sign": sign,
    "SIGN": sign,
    "exp": exp,
    "EXP": exp,
    "tanh": tanh,
    "TANH": tanh,
    "sigmoid": sigmoid,
    "SIGMOID": sigmoid,
    "scale": scale,
    "SCALE": scale,
    # 扩展时序
    "ts_shift": ts_shift,
    "TS_SHIFT": ts_shift,
    "ts_delta": ts_delta,
    "TS_DELTA": ts_delta,
    "decay_linear": decay_linear,
    "DECAY_LINEAR": decay_linear,
    "ts_product": ts_product,
    "TS_PRODUCT": ts_product,
    "product": product,
    "PRODUCT": product,
    "ts_av_diff": ts_av_diff,
    "TS_AV_DIFF": ts_av_diff,
    "ts_zscore": ts_zscore,
    "TS_ZSCORE": ts_zscore,
    "ts_argmax": ts_argmax,
    "TS_ARGMAX": ts_argmax,
    "ts_argmin": ts_argmin,
    "TS_ARGMIN": ts_argmin,
    "ts_corr": ts_corr,
    "TS_CORR": ts_corr,
    "ts_cov": ts_cov,
    "TS_COV": ts_cov,
    # 二元 / 三元
    "sign_power": sign_power,
    "SIGN_POWER": sign_power,
    "power": power,
    "POWER": power,
    "clip": clip,
    "CLIP": clip,
    "where": where,
    "WHERE": where,
    # 截面（单票降级）
    "rank": rank,
    "RANK": rank,
    "zscore": zscore,
    "ZSCORE": zscore,
    # QuantGPT 兼容
    "negate": lambda x: -x,
    "NEGATE": lambda x: -x,
    "group_rank": group_rank,
    "GROUP_RANK": group_rank,
    "group_zscore": group_zscore,
    "GROUP_ZSCORE": group_zscore,
    # 特殊
    "trade_when": trade_when,
    "TRADE_WHEN": trade_when,
    "boll_upper": boll_upper,
    "BOLL_UPPER": boll_upper,
    "boll_lower": boll_lower,
    "BOLL_LOWER": boll_lower,
    "boll_mid": boll_mid,
    "BOLL_MID": boll_mid,
    "adv": adv,
    "ADV": adv,
    # 小写别名（QuantGPT 风格）
    "max": MAX,
    "min": MIN,
}

# Phase 2+ 算子（延迟合并避免循环 import）
from .phase2_ops import PHASE2_FUNCS  # noqa: E402

EXPRESSION_FUNCS.update(PHASE2_FUNCS)

# ── QuantGPT 兼容别名 ────────────────────────────────────────
# Import phase2 functions by name for QuantGPT aliases
from .phase2_ops import ts_skewness as _ts_skewness  # noqa: E402, F811

EXPRESSION_FUNCS.update(
    {
        "skew": _ts_skewness,
        "autocorr": lambda series, w: series.rolling(
            window=int(_to_scalar(w)), min_periods=max(3, int(_to_scalar(w)) // 2)
        ).apply(lambda x: pd.Series(x).autocorr(), raw=False),
        "ts_autocorr": lambda series, w: series.rolling(
            window=int(_to_scalar(w)), min_periods=max(3, int(_to_scalar(w)) // 2)
        ).apply(lambda x: pd.Series(x).autocorr(), raw=False),
        # ts_quantile: QuantGPT 参数顺序 (series, window, q) vs analysis_v2 的 (series, q, window)
        "ts_quantile": lambda series, w, q: series.rolling(
            window=int(_to_scalar(w)), min_periods=1
        ).quantile(float(_to_scalar(q))),
    }
)


# ── 公开 API 列表 ──────────────────────────────────────────────
__all__ = [
    "SMA",
    "MA",
    "EMA",
    "DMA",
    "SUM",
    "STD",
    "AVE",
    "HHV",
    "LLV",
    "REF",
    "DIFF",
    "SLOPE",
    "COUNT",
    "EVERY",
    "EXIST",
    "BARSLAST",
    "BARSLASTCOUNT",
    "CROSS",
    "UP",
    "DOWN",
    "IF",
    "BETWEEN",
    "MAX",
    "MIN",
    "ABS",
    "SQRT",
    "LN",
    "POW",
    "RSI",
    "MACD",
    "ATR",
    "OBV",
    "BBANDS",
    "CCI",
    "ADX",
    "KDJ",
    "WR",
    "WMA",
    "VWMA",
    "ts_mean",
    "ts_sum",
    "ts_std",
    "ts_max",
    "ts_min",
    "ts_rank",
    "sign",
    "exp",
    "tanh",
    "sigmoid",
    "scale",
    "ts_shift",
    "ts_delta",
    "decay_linear",
    "ts_product",
    "product",
    "ts_av_diff",
    "ts_zscore",
    "ts_argmax",
    "ts_argmin",
    "ts_corr",
    "ts_cov",
    "sign_power",
    "power",
    "clip",
    "where",
    "rank",
    "zscore",
    "group_rank",
    "group_zscore",
    "trade_when",
    "boll_upper",
    "boll_lower",
    "boll_mid",
    "adv",
]
