"""D6 R-Q6.2: 涨停跌停比因子。

limit_up / max(limit_down, 1) — 高 → 投机活跃, 但 plan 中说"涨停跌停比 < 1 → 减仓"。
所以本因子值 = limit_up / (limit_up + limit_down), 范围 [0,1]。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis_v2.factors.etf_timing._data_loader import load_limit_pool_count


def _load_count(sub: str, start: str, end: str) -> pd.Series:
    """涨停/跌停池每日家数 (storage 优先 → EventLive fallback).

    Args:
        sub: ``"limit_up_pool"`` 或 ``"limit_down_pool"``
    """
    return load_limit_pool_count(start, end, sub)


def compute_limit_up_ratio(
    start: str, end: str, ma_window: int = 5, cache_root: str | None = None
) -> pd.Series:
    """涨停 / (涨停 + 跌停) 5d 均值, 高 → 投机活跃。

    Args:
        start/end: 日期区间 (含端点)
        ma_window: 滚动均值窗口
        cache_root: **已废弃**, 保留参数仅为向后兼容; 数据现在走 ``StoreManager`` /
            ``EventLive`` (AGENTS.md "11 类按需实时拉")
    """
    up = _load_count("limit_up_pool", start, end)
    dn = _load_count("limit_down_pool", start, end)
    if up.empty and dn.empty:
        return pd.Series(dtype=float)
    s = up / (up + dn.reindex(up.index).fillna(0)).replace(0, np.nan)
    ma = s.rolling(ma_window, min_periods=1).mean()
    return ma.fillna(0.5)
