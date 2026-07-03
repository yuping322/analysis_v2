"""统一的 Series 级别数据变换/归一化工具函数"""

from __future__ import annotations

import numpy as np
import pandas as pd


def safe_log(x: pd.Series) -> pd.Series:
    return np.log(x.abs().clip(lower=1e-12))


def safe_sqrt(x: pd.Series) -> pd.Series:
    return np.sqrt(x.clip(lower=0))


def safe_sign(x: pd.Series) -> pd.Series:
    return np.sign(x)


def safe_negate(x: pd.Series) -> pd.Series:
    return -x


def safe_inverse(x: pd.Series) -> pd.Series:
    return 1.0 / x.clip(lower=1e-12)


def safe_rank(x: pd.Series) -> pd.Series:
    if x.notna().sum() < 2:
        return pd.Series(np.nan, index=x.index)
    return x.rank(pct=True)


def safe_zscore(x: pd.Series) -> pd.Series:
    valid = x.notna().sum()
    if valid < 2:
        return pd.Series(np.nan, index=x.index)
    return (x - x.mean()) / (x.std() + 1e-12)


def safe_sma(x: pd.Series, w: int) -> pd.Series:
    return x.rolling(w, min_periods=w // 2).mean()


def safe_ema(x: pd.Series, w: int) -> pd.Series:
    return x.ewm(span=w, min_periods=w // 2).mean()


def safe_std(x: pd.Series, w: int) -> pd.Series:
    return x.rolling(w, min_periods=max(1, w // 2)).std()


def safe_rsi(x: pd.Series, w: int) -> pd.Series:
    d = x.diff()
    g = d.clip(lower=0).rolling(w, min_periods=max(1, w // 2)).mean()
    l = (-d.clip(upper=0)).rolling(w, min_periods=max(1, w // 2)).mean()
    result = 100 - 100 / (1 + g / (l + 1e-12))
    result[(g == 0) & (l == 0)] = np.nan
    return result


def safe_macd(x: pd.Series, w: int) -> pd.Series:
    return x.ewm(span=w // 2, min_periods=1).mean() - x.ewm(span=w, min_periods=1).mean()


def safe_momentum(x: pd.Series, w: int) -> pd.Series:
    return x - x.shift(w)


def safe_roc(x: pd.Series, w: int) -> pd.Series:
    return x.pct_change(w, fill_method=None)


def safe_mean(x: pd.Series, w: int) -> pd.Series:
    return x.rolling(w, min_periods=max(1, w // 2)).mean()


def safe_max(x: pd.Series, w: int) -> pd.Series:
    return x.rolling(w, min_periods=max(1, w // 2)).max()


def safe_min(x: pd.Series, w: int) -> pd.Series:
    return x.rolling(w, min_periods=max(1, w // 2)).min()


def safe_median(x: pd.Series, w: int) -> pd.Series:
    return x.rolling(w, min_periods=max(1, w // 2)).median()


def safe_skew(x: pd.Series, w: int) -> pd.Series:
    return x.rolling(w, min_periods=max(1, w // 2)).skew()


def safe_kurt(x: pd.Series, w: int) -> pd.Series:
    return x.rolling(w, min_periods=max(1, w // 2)).kurt()


def safe_delta(x: pd.Series, w: int) -> pd.Series:
    return x.diff(w)


def safe_boll(x: pd.Series, w: int) -> pd.Series:
    m = safe_sma(x, w)
    s = safe_std(x, w)
    return (x - (m - 2 * s)) / ((m + 2 * s) - (m - 2 * s) + 1e-12)


SAFE_EXPR_FUNCS = {
    "log": safe_log,
    "sqrt": safe_sqrt,
    "abs": np.abs,
    "sign": safe_sign,
    "neg": safe_negate,
    "inv": safe_inverse,
    "rank": safe_rank,
    "zscore": safe_zscore,
    "sma": safe_sma,
    "ema": safe_ema,
    "std": safe_std,
    "rsi": safe_rsi,
    "macd": safe_macd,
    "momentum": safe_momentum,
    "roc": safe_roc,
    "mean": safe_mean,
    "max": safe_max,
    "min": safe_min,
    "median": safe_median,
    "skew": safe_skew,
    "kurt": safe_kurt,
    "delta": safe_delta,
    "boll": safe_boll,

    # Qlib-style aliases for expression compatibility
    "ts_sum": lambda x, w: safe_sma(x, w) * w,          # rolling sum
    "ts_mean": safe_sma,                                 # rolling mean
    "ts_std": safe_std,                                  # rolling std
    "ts_rank": lambda x, w: safe_rank(x.groupby(level="symbol", group_keys=False).rolling(w).mean()),  # rolling rank (simplified)
    "ts_min": safe_min,                                  # rolling min
    "ts_max": safe_max,                                  # rolling max
    "ts_argmin": lambda x, w: x.groupby(level="symbol", group_keys=False).apply(lambda g: g.rolling(w).apply(np.argmin)),  # rolling argmin
    "ts_argmax": lambda x, w: x.groupby(level="symbol", group_keys=False).apply(lambda g: g.rolling(w).apply(np.argmax)),  # rolling argmax
    "Scale": lambda x, a=1: x / (x.abs().groupby(level="symbol").transform("mean") + 1e-12) * a,
    "Delta": safe_delta,                                 # difference over window
    "Corr": lambda x, y, w: (
        x.groupby(level="symbol", group_keys=False).apply(
            lambda g: g.rolling(w).corr(y.loc[g.index])
        )
    ),
    "Cov": lambda x, y, w: (
        x.groupby(level="symbol", group_keys=False).apply(
            lambda g: g.rolling(w).cov(y.loc[g.index])
        )
    ),
}
