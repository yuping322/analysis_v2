"""D8 R-Q8.2: 期限利差因子 (10Y-2Y)。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis_v2.factors.etf_timing._data_loader import load_bond_yield


def _load_spread(start: str, end: str) -> pd.Series:
    """期限利差 10Y-2Y — 优先取 yield_cn_spread_10_2 列, 缺则 10y - 2y 自算。"""
    bond = load_bond_yield(start, end)
    if isinstance(bond, pd.Series):
        return bond  # 空时
    if bond.empty:
        return pd.Series(dtype=float)
    if "yield_cn_spread_10_2" in bond.columns:
        s = bond["yield_cn_spread_10_2"].astype(float)
    else:
        if "yield_cn_10y" not in bond.columns or "yield_cn_2y" not in bond.columns:
            return pd.Series(dtype=float)
        s = bond["yield_cn_10y"].astype(float) - bond["yield_cn_2y"].astype(float)
    s = s.replace([np.inf, -np.inf], np.nan).dropna()
    return s.sort_index()


def compute_yield_term_spread(
    start: str, end: str, z_window: int = 252, cache_root: str | None = None
) -> pd.Series:
    """10Y-2Y z-score, 高 → 加仓 (陡峭化)。

    Args:
        start/end: 日期区间 (含端点)
        z_window: z-score 滚动窗口
        cache_root: **已废弃**, 保留参数仅为向后兼容; 数据现在走 ``StoreManager``
    """
    s = _load_spread(start, end)
    if s.empty:
        return pd.Series(dtype=float)
    roll_mean = s.rolling(z_window, min_periods=int(z_window * 0.3)).mean()
    roll_std = s.rolling(z_window, min_periods=int(z_window * 0.3)).std()
    z = (s - roll_mean) / roll_std.replace(0, np.nan)
    return z.fillna(0.0)
