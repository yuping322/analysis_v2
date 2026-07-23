"""D2 R-Q2.3: Vol Targeting 仓位因子。

仓位 = min(1, target_vol / realized_vol)。
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import pandas as pd


def compute_vol_target_weight(close: pd.DataFrame, window: int = 20,
                              target_vol: float = 0.15,
                              ann_factor: float = 252.0) -> pd.DataFrame:
    """Vol Targeting 仓位: realized_vol → 权重。"""
    log_ret = np.log(close / close.shift(1))
    vol = log_ret.rolling(window, min_periods=max(int(window * 0.6), 1)).std() * np.sqrt(ann_factor)
    weight = (target_vol / vol.replace(0, np.nan)).clip(upper=1.0, lower=0.0)
    return weight.fillna(0.0)
