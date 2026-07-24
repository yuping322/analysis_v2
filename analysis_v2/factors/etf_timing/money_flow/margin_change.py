"""D4 R-Q4.3: 融资余额变化率因子。

margin_trading 表按日聚合 margin_balance, 计算 5d 变化率, z-score 标准化。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis_v2.factors.etf_timing._data_loader import load_margin_trading_total


def _load_margin_total(start: str, end: str) -> pd.Series:
    return load_margin_trading_total(start, end)


def compute_margin_balance_change(
    start: str,
    end: str,
    lookback: int = 5,
    z_window: int = 60,
    cache_root: str | None = None,
) -> pd.Series:
    """融资余额 5d 变化率 z-score。

    Args:
        start/end: 日期区间 (含端点)
        lookback: 变化率回看窗口
        z_window: z-score 滚动窗口
        cache_root: **已废弃**, 保留参数仅为向后兼容; 数据现在走 ``StoreManager``
    """
    daily = _load_margin_total(start, end)
    if daily.empty:
        return pd.Series(dtype=float)
    pct = daily.pct_change(lookback)
    roll_mean = pct.rolling(z_window, min_periods=int(z_window * 0.3)).mean()
    roll_std = pct.rolling(z_window, min_periods=int(z_window * 0.3)).std()
    z = (pct - roll_mean) / roll_std.replace(0, np.nan)
    return z.fillna(0.0)
