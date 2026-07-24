"""D6 R-Q6.1: 龙虎榜活跃度因子。

龙虎榜每日上榜家数 5d MA / 60d MA, 高 → 机构活跃。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis_v2.factors.etf_timing._data_loader import load_dragon_tiger_count


def _load_dragon_count(start: str, end: str) -> pd.Series:
    """龙虎榜每日上榜家数 (storage 优先 → EventLive fallback)."""
    return load_dragon_tiger_count(start, end)


def compute_dragon_tiger_activity(
    start: str,
    end: str,
    short_w: int = 5,
    long_w: int = 60,
    cache_root: str | None = None,
) -> pd.Series:
    """龙虎榜活跃度 (5d MA / 60d MA - 1)。

    Args:
        start/end: 日期区间 (含端点)
        short_w/long_w: 短/长滚动均值窗口
        cache_root: **已废弃**, 保留参数仅为向后兼容; 数据现在走 ``StoreManager`` /
            ``EventLive`` (AGENTS.md "11 类按需实时拉")
    """
    daily = _load_dragon_count(start, end)
    if daily.empty:
        return pd.Series(dtype=float)
    short_ma = daily.rolling(short_w, min_periods=1).mean()
    long_ma = daily.rolling(long_w, min_periods=long_w).mean()
    ratio = (short_ma / long_ma.replace(0, np.nan)) - 1
    return ratio.fillna(0.0)
