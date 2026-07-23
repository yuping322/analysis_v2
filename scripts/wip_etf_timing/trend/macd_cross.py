"""D1 R-Q1.5: MACD 金叉死叉信号。

MACD 柱由负转正 (金叉) → 1; 由正转负 (死叉) → -1; 其余 0。
"""
from __future__ import annotations

import pandas as pd


def _ema(s: pd.DataFrame, span: int) -> pd.DataFrame:
    return s.ewm(span=span, adjust=False, min_periods=span).mean()


def compute_macd_cross_signal(close: pd.DataFrame,
                              fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    """MACD 金叉=1 / 死叉=-1 / 其它=0 因子。"""
    ema_fast = _ema(close, fast)
    ema_slow = _ema(close, slow)
    macd_line = ema_fast - ema_slow
    signal_line = _ema(macd_line, signal)
    hist = macd_line - signal_line
    prev_hist = hist.shift(1)
    cross = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    cross[(hist > 0) & (prev_hist <= 0)] = 1.0
    cross[(hist < 0) & (prev_hist >= 0)] = -1.0
    return cross.fillna(0.0)
