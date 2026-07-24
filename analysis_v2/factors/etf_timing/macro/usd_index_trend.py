"""D8 R-Q8.3: 美元指数 60d 趋势因子。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis_v2.factors.etf_timing._data_loader import load_currency_exchange_rate


def _load_usd_cny(start: str, end: str) -> pd.Series:
    return load_currency_exchange_rate(start, end)


def compute_usd_index_trend(
    start: str, end: str, lookback: int = 60, cache_root: str | None = None
) -> pd.Series:
    """USD/CNY 60d 收益率 z-score 取反: 高 → 减仓 QDII。

    Args:
        start/end: 日期区间 (含端点)
        lookback: 涨跌回看窗口
        cache_root: **已废弃**, 保留参数仅为向后兼容; 数据现在走 ``StoreManager``
    """
    s = _load_usd_cny(start, end)
    if s.empty:
        return pd.Series(dtype=float)
    pct = s.pct_change(lookback)
    roll_mean = pct.rolling(252, min_periods=60).mean()
    roll_std = pct.rolling(252, min_periods=60).std()
    z = (pct - roll_mean) / roll_std.replace(0, np.nan)
    return (-z).fillna(0.0)
