"""D2 R-Q2.2: 60d 已实现波动率分位。

计算 close 的对数收益滚动波动率, 再求其在历史窗口中的分位。
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import pandas as pd


def compute_realized_vol_percentile(close: pd.DataFrame,
                                    window: int = 60,
                                    ann_factor: float = 252.0,
                                    rank_window: int = 252 * 3) -> pd.DataFrame:
    """60 日年化已实现波动率在 rank_window 日内的分位数 [0,1]。

    高分位表示当前波动 > 历史 → 减仓信号。
    """
    log_ret = np.log(close / close.shift(1))
    vol = log_ret.rolling(window, min_periods=max(int(window * 0.6), 1)).std() * np.sqrt(ann_factor)
    pct = vol.rolling(rank_window, min_periods=int(rank_window * 0.3)).rank(pct=True)
    return pct.fillna(0.5)
