"""D1 R-Q1.2: ADX 平均趋向指数因子。

ADX > 25 且 DI+ > DI- → 趋势向上, 取值为 1; 否则 0。
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _true_range(
    high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame
) -> pd.DataFrame:
    col = high.columns[0]
    low_aligned = low.copy()
    low_aligned.columns = high.columns
    close_aligned = close.copy()
    close_aligned.columns = high.columns
    prev_close = close_aligned.shift(1)
    tr1 = (high - low_aligned).abs()
    tr2 = (high - prev_close).abs()
    tr3 = (low_aligned - prev_close).abs()
    return (
        pd.DataFrame(
            {"tr1": tr1.iloc[:, 0], "tr2": tr2.iloc[:, 0], "tr3": tr3.iloc[:, 0]},
            index=high.index,
        )
        .max(axis=1)
        .to_frame(name=col)
    )


def _dm(high: pd.DataFrame, low: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    # high / low 必须列对齐（统一列名为 high.columns[0]）
    col = high.columns[0]
    low_aligned = low.copy()
    low_aligned.columns = high.columns
    up = high.diff()
    dn = -low_aligned.diff()
    plus_dm = ((up > dn) & (up > 0)) * up
    minus_dm = ((dn > up) & (dn > 0)) * dn
    return plus_dm.fillna(0.0), minus_dm.fillna(0.0)


def compute_adx(
    high: pd.DataFrame,
    low: pd.DataFrame,
    close: pd.DataFrame,
    window: int = 14,
    threshold: float = 25.0,
) -> pd.DataFrame:
    """ADX > threshold 且 DI+ > DI- 视为趋势开启 → 1, 否则 0。"""
    tr = _true_range(high, low, close)
    plus_dm, minus_dm = _dm(high, low)

    atr = tr.rolling(window, min_periods=window).mean()
    plus_di = 100 * (
        plus_dm.rolling(window, min_periods=window).mean() / atr.replace(0, np.nan)
    )
    minus_di = 100 * (
        minus_dm.rolling(window, min_periods=window).mean() / atr.replace(0, np.nan)
    )
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx = dx.rolling(window, min_periods=window).mean()

    trend_on = ((adx > threshold) & (plus_di > minus_di)).astype(float)
    return trend_on.fillna(0.0)
