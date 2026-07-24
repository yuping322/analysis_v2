"""D4 R-Q4.1: 北向资金 10d 累计净流入信号。

北向净流入 / 沪深 300 自由流通市值 proxy → 占比 → 标准化为仓位权重。
此处用 z-score 标准化: 高分位 = 强资金 = 加仓信号。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis_v2.factors.etf_timing._data_loader import load_north_money_series


def _load_north(start: str, end: str) -> pd.Series:
    """北向每日净流入 (storage 优先 → EventLive fallback)."""
    return load_north_money_series(start, end)


def compute_north_money_signal(
    start: str,
    end: str,
    lookback: int = 10,
    z_window: int = 252,
    cache_root: str | None = None,
) -> pd.Series:
    """北向 10d 累计净流入 z-score, 高 → 强资金。

    Args:
        start/end: 日期区间 (含端点)
        lookback: 累计净流入回看窗口
        z_window: z-score 滚动窗口
        cache_root: **已废弃**, 保留参数仅为向后兼容; 数据现在走 ``StoreManager`` /
            ``EventLive`` (AGENTS.md "11 类按需实时拉")
    """
    daily = _load_north(start, end)
    if daily.empty:
        return pd.Series(dtype=float)
    cum = daily.rolling(lookback, min_periods=1).sum()
    roll_mean = cum.rolling(z_window, min_periods=int(z_window * 0.3)).mean()
    roll_std = cum.rolling(z_window, min_periods=int(z_window * 0.3)).std()
    z = (cum - roll_mean) / roll_std.replace(0, np.nan)
    return z.fillna(0.0)
