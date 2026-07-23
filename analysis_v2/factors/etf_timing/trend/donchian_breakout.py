"""D1 R-Q1.3: Donchian 20 日通道突破因子。

价格突破前 N 日最高 → 1, 否则 0。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd


def compute_donchian_breakout(close: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """Donchian 突破: 收盘价 > 前 N 日最高价(不含当日) → 1, 否则 0。"""
    prev_high = close.shift(1).rolling(window, min_periods=window).max()
    breakout = (close > prev_high).astype(float)
    return breakout.fillna(0.0)
