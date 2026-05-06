from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def prepare_close(ohlcv: pd.DataFrame) -> pd.DataFrame:
    if isinstance(ohlcv.index, pd.MultiIndex):
        if "close" in ohlcv.columns:
            return ohlcv["close"].unstack(level="symbol")
        return pd.DataFrame()
    if "close" in ohlcv.columns:
        return ohlcv[["close"]]
    return ohlcv


def prepare_factor_wide(factor: pd.Series | pd.DataFrame) -> pd.DataFrame:
    if isinstance(factor, pd.Series):
        if isinstance(factor.index, pd.MultiIndex):
            return factor.unstack(level="symbol")
        return factor.to_frame("factor")
    return factor


def align_data(
    close: pd.DataFrame,
    factor: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if close.empty or factor.empty:
        return close, factor
    common_idx = close.index.intersection(factor.index)
    close = close.loc[common_idx]
    factor = factor.loc[common_idx]

    close.index = pd.DatetimeIndex(close.index.values)
    factor.index = pd.DatetimeIndex(factor.index.values)
    return close, factor


def extract_close_from_ohlcv(ohlcv: pd.DataFrame) -> pd.DataFrame:
    if isinstance(ohlcv.index, pd.MultiIndex):
        if "close" in ohlcv.columns:
            return ohlcv["close"].unstack(level="symbol")
        return pd.DataFrame()
    if "close" in ohlcv.columns:
        return ohlcv[["close"]]
    return ohlcv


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
