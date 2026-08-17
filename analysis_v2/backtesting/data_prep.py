from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger(__name__)


# pandas 3.0 移除了这批单字母周期别名，只认带 E（period-End）的写法。
# 仓库里 `BacktestConfig.rebalance_freq` 默认就是 "M"，多个 strategies 的
# 默认值也是 "M"/"W"，而 `engine.py` 把它原样交给 `pd.Grouper(freq=...)`，
# 在 pandas 3.x 上会直接抛
#   ValueError: 'M' is no longer supported for offsets. Please use 'ME' instead.
# 之所以一直没炸，是因为那条路要 vectorbt（可选 extra），默认环境跑不到。
# 与其把默认值改掉、逼所有调用方和配置文件跟着改，不如在入口处归一化。
_LEGACY_FREQ_ALIASES = {
    "M": "ME",
    "Q": "QE",
    "Y": "YE",
    "A": "YE",
    "SM": "SME",
}


def normalize_rebalance_freq(freq: str) -> str:
    """把 pandas 3.0 已移除的周期别名换成等价的新写法。

    只动纯别名（"M" → "ME"）和带倍数的写法（"2M" → "2ME"）；已经合法的
    （"W"、"ME"、"5D"）原样返回。
    """
    if not freq:
        return freq
    text = freq.strip()
    upper = text.upper()
    if upper in _LEGACY_FREQ_ALIASES:
        return _LEGACY_FREQ_ALIASES[upper]
    prefix = ""
    idx = 0
    while idx < len(upper) and (upper[idx].isdigit() or upper[idx] == "-"):
        prefix += upper[idx]
        idx += 1
    rest = upper[idx:]
    if prefix and rest in _LEGACY_FREQ_ALIASES:
        return prefix + _LEGACY_FREQ_ALIASES[rest]
    return text


def prepare_close(ohlcv: pd.DataFrame) -> pd.DataFrame:
    if isinstance(ohlcv.index, pd.MultiIndex):
        if "close" in ohlcv.columns:
            result = ohlcv["close"].unstack(level="symbol")
            result = result.ffill()
            result = result.dropna(axis=1, how="all")
            return result
        return pd.DataFrame()
    if "close" in ohlcv.columns:
        result = ohlcv[["close"]]
        result = result.ffill()
        if isinstance(result, pd.DataFrame):
            result = result.dropna(axis=1, how="all")
        return result
    # Wide DataFrame (date x symbol) — treat as close prices directly.
    # Forward-fill NaN prices so vectorbt always has a valid price for each cell.
    if isinstance(ohlcv, pd.DataFrame) and not ohlcv.empty:
        result = ohlcv.ffill()
        result = result.dropna(axis=1, how="all")
        return result
    return ohlcv


def prepare_factor_wide(factor: pd.Series | pd.DataFrame) -> pd.DataFrame:
    """Convert factor Series/DF to (date x symbol) wide DataFrame.

    Fills cross-sectional NaN with the column median before returning.
    This ensures QuantileSignalGenerator.rank() always has enough data points
    per date to produce meaningful quantile thresholds.
    """
    if isinstance(factor, pd.Series):
        if isinstance(factor.index, pd.MultiIndex):
            df = factor.unstack(level="symbol")
        else:
            df = factor.to_frame("factor")
    else:
        df = factor.copy()
        df = df.loc[~df.index.duplicated(keep="last")]
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [c[1] if len(c) > 1 else c[0] for c in df.columns]

    # Fill each row's NaN with that row's median so ranking is always well-defined.
    # axis=1 → cross-sectional (per date). Fall back to 0 if entire row is NaN.
    df = df.T.fillna(df.median(axis=1)).T.fillna(0.0).copy()
    return df


def align_data(
    close: pd.DataFrame,
    factor: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if close.empty or factor.empty:
        return close, factor
    close = close.loc[~close.index.duplicated(keep="last")]
    factor = factor.loc[~factor.index.duplicated(keep="last")]
    common_idx = close.index.intersection(factor.index)
    close = close.loc[common_idx]
    factor = factor.loc[common_idx]

    # Also align columns (symbols) — keep only common symbols between both
    common_cols = close.columns.intersection(factor.columns)
    close = close[common_cols]
    factor = factor[common_cols]

    # Normalize both to ns-resolution DatetimeIndex to avoid vectorbt index
    # broadcasting errors when close/factor come from different sources (e.g.
    # DuckDB parquet vs raw pandas — each may have different underlying dtype).
    ns_index = pd.DatetimeIndex(common_idx).astype("datetime64[ns]")
    close.index = ns_index
    factor.index = ns_index
    return close, factor


extract_close_from_ohlcv = prepare_close


def _safe_stat(stats: pd.Series | dict, key: str, default: float) -> float:
    if hasattr(stats, "get"):
        val = stats.get(key, default)
    else:
        val = stats.get(key, default) if isinstance(stats, dict) else default
    if isinstance(val, pd.Timestamp):
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default
