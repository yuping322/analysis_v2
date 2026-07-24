"""D7 R-Q7.2 / D8 R-Q8.1: 股债收益差 (EYBY) = 1/PE - 10Y Yield。

EYBY 高 → 股票相对债券有吸引力 → 加仓。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis_v2.factors.etf_timing._data_loader import load_bond_yield


def _load_yield(start: str, end: str) -> pd.Series:
    bond = load_bond_yield(start, end)
    if isinstance(bond, pd.Series):
        return bond  # 空
    if bond.empty or "yield_cn_10y" not in bond.columns:
        return pd.Series(dtype=float)
    s = bond["yield_cn_10y"].astype(float).replace([np.inf, -np.inf], np.nan).dropna()
    return s.sort_index()


def _load_pe(start: str, end: str) -> pd.Series:
    from .index_pe_percentile import _load_index_pe

    wide = _load_index_pe(start, end)
    if wide.empty:
        return pd.Series(dtype=float)
    return wide.median(axis=1)


def compute_eyby(
    start: str, end: str, z_window: int = 252 * 3, cache_root: str | None = None
) -> pd.Series:
    """EYBY = 1/median_PE - 10Y_Yield/100, 高 → 加仓。

    Args:
        start/end: 日期区间 (含端点)
        z_window: 滚动分位窗口
        cache_root: **已废弃**, 保留参数仅为向后兼容; 数据现在走 ``StoreManager``
    """
    pe = _load_pe(start, end)
    y = _load_yield(start, end)
    if pe.empty or y.empty:
        return pd.Series(dtype=float)
    pe = pe.reindex(y.index).ffill()
    earnings_yield = 1.0 / pe.replace(0, np.nan)
    bond_yield = y / 100.0
    eyby = (earnings_yield - bond_yield).dropna()
    pct = eyby.rolling(z_window, min_periods=int(z_window * 0.3)).rank(pct=True)
    return pct.fillna(0.5)
