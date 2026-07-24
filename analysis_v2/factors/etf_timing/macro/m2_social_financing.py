"""D8 R-Q8.4: M2-社融 流动性缺口因子。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis_v2.factors.etf_timing._data_loader import (
    load_m2_yoy,
    load_social_financing_yoy,
)


def _load_m2_yoy(start: str, end: str) -> pd.Series:
    return load_m2_yoy(start, end)


def _load_social_yoy(start: str, end: str) -> pd.Series:
    return load_social_financing_yoy(start, end)


def compute_m2_social_financing_gap(
    start: str, end: str, z_window: int = 60, cache_root: str | None = None
) -> pd.Series:
    """M2 同比 - 社融同比, 高 → 加仓。

    Args:
        start/end: 日期区间 (含端点)
        z_window: z-score 滚动窗口
        cache_root: **已废弃**, 保留参数仅为向后兼容; 数据现在走 ``StoreManager``
    """
    m2 = _load_m2_yoy(start, end)
    sf = _load_social_yoy(start, end)
    if m2.empty or sf.empty:
        return pd.Series(dtype=float)
    gap = (m2 - sf.reindex(m2.index).ffill()).dropna()
    roll_mean = gap.rolling(z_window, min_periods=int(z_window * 0.3)).mean()
    roll_std = gap.rolling(z_window, min_periods=int(z_window * 0.3)).std()
    z = (gap - roll_mean) / roll_std.replace(0, np.nan)
    return z.fillna(0.0)
