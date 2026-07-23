"""D1 R-Q1.1: MA 多头排列因子。

规则: 收盘价 >= MA20 >= MA60 >= MA120 → 多头排列, 取值为 1; 否则 0。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def compute_ma_alignment(close: pd.DataFrame, windows: tuple[int, ...] = (20, 60, 120)) -> pd.DataFrame:
    """MA 多头排列 0/1 因子。

    Args:
        close: 收盘价宽表 (date × symbol)
        windows: MA 窗口序列 (升序), 默认 (20, 60, 120)

    Returns:
        0/1 因子值 (date × symbol), 1 = 多头排列
    """
    aligned = pd.DataFrame(1.0, index=close.index, columns=close.columns)
    prev_ma: pd.DataFrame | None = None
    for w in windows:
        ma = close.rolling(w, min_periods=max(int(w * 0.6), 1)).mean()
        if prev_ma is not None:
            aligned = aligned * (ma >= prev_ma).astype(float)
        prev_ma = ma
    aligned = aligned * (close >= prev_ma).astype(float)
    return aligned.fillna(0.0)
