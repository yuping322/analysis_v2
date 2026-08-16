from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger(__name__)


def prepare_close(ohlcv: pd.DataFrame) -> pd.DataFrame:
    if isinstance(ohlcv.index, pd.MultiIndex):
        if "close" in ohlcv.columns:
            result = ohlcv["close"].unstack(level="symbol")
            result = result.ffill()
            result = result.dropna(axis=1, how="all")
            return result
        return pd.DataFrame()
    if "close" in ohlcv.columns:
        # 平铺长表（date/symbol/close 都是列，索引通常是 RangeIndex）：必须先
        # 透视成 date × symbol，否则会返回一个按行号索引的单列 frame——形状
        # 合法但语义全错，下游回测拿到的是"一只股票、日期是 0..N"的价格序列。
        if "symbol" in ohlcv.columns:
            date_col = "date" if "date" in ohlcv.columns else None
            index = (
                pd.to_datetime(ohlcv[date_col])
                if date_col is not None
                else ohlcv.index
            )
            # 用 pivot 而不是 pivot_table：重复的 (date, symbol) 应当直接报错，
            # 而不是被 pivot_table 静默取均值。
            result = ohlcv.assign(_date=index).pivot(  # noqa: PD010
                index="_date", columns="symbol", values="close"
            )
            result.index.name = date_col or ohlcv.index.name
            result.columns.name = None
            result = result.ffill()
            return result.dropna(axis=1, how="all")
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
