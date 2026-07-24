"""D10 R-Q10.4: A/H 折溢价因子。

A/H 溢价率高 → A 股相对 H 股高估 → 减仓信号。
此处直接用日度均值作为信号, 高 → 减仓 (取负号)。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis_v2.factors.etf_timing._data_loader import load_ah_premium_series


def _load_ah(start: str, end: str) -> pd.Series:
    return load_ah_premium_series(start, end)


def compute_ah_premium_signal(
    start: str, end: str, z_window: int = 60, cache_root: str | None = None
) -> pd.Series:
    """A/H 溢价 z-score, 高 → 减仓 (取负)。

    Args:
        start/end: 日期区间 (含端点)
        z_window: z-score 滚动窗口
        cache_root: **已废弃**, 保留参数仅为向后兼容; 数据现在走 ``StoreManager``
    """
    s = _load_ah(start, end)
    if s.empty:
        return pd.Series(dtype=float)
    roll_mean = s.rolling(z_window, min_periods=int(z_window * 0.3)).mean()
    roll_std = s.rolling(z_window, min_periods=int(z_window * 0.3)).std()
    z = (s - roll_mean) / roll_std.replace(0, np.nan)
    return (-z).fillna(0.0)
