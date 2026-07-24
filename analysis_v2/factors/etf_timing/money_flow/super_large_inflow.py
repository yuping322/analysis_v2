"""D4 R-Q4.2: ETF 资金流 (代理: 全市场超大单净流入)。

对 money_flow 表按日期聚合 super_large_net_inflow (绝对值), 然后滚动均值 + z-score。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis_v2.factors.etf_timing._data_loader import load_money_flow_super_large


def _load_super_large(start: str, end: str) -> pd.Series:
    return load_money_flow_super_large(start, end)


def compute_super_large_inflow_ratio(
    start: str,
    end: str,
    ma_window: int = 20,
    z_window: int = 252,
    cache_root: str | None = None,
) -> pd.Series:
    """超大单净流入 20d 均值 z-score。

    Args:
        start/end: 日期区间 (含端点)
        ma_window: 滚动均值窗口
        z_window: z-score 滚动窗口
        cache_root: **已废弃**, 保留参数仅为向后兼容; 数据现在走 ``StoreManager``
    """
    daily = _load_super_large(start, end)
    if daily.empty:
        return pd.Series(dtype=float)
    ma = daily.rolling(ma_window, min_periods=1).mean()
    roll_mean = ma.rolling(z_window, min_periods=int(z_window * 0.3)).mean()
    roll_std = ma.rolling(z_window, min_periods=int(z_window * 0.3)).std()
    z = (ma - roll_mean) / roll_std.replace(0, np.nan)
    return z.fillna(0.0)
