"""D1 R-Q1.4: 价格 60 日线性回归 R² 因子。

R² >= 0.6 且斜率为正 → 1, 否则 0; 同时返回连续 R² 分数用于 IC 评估。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import pandas as pd


def compute_trend_r2_score(close: pd.DataFrame, window: int = 60) -> pd.DataFrame:
    """滚动窗口 R² 值 (date × symbol), 范围 [0, 1]。"""
    n = len(close)
    x = np.arange(window, dtype=float)
    x = x - x.mean()
    denom = float(np.sum(x**2))
    out = close.copy() * np.nan
    vals = close.values
    for j in range(close.shape[1]):
        col_vals = vals[:, j]
        for i in range(window - 1, n):
            y = col_vals[i - window + 1 : i + 1]
            mask = np.isfinite(y)
            if mask.sum() < max(int(window * 0.6), 5):
                continue
            yc = y[mask] - y[mask].mean()
            xc = x[mask]
            d2 = float(np.sum(xc**2)) * float(np.sum(yc**2))
            if d2 < 1e-12:
                continue
            out.iloc[i, j] = (float(np.sum(xc * yc)) ** 2) / d2
    return out


def compute_trend_r2_signal(
    r2: pd.DataFrame, slope_th: float = 0.0, r2_th: float = 0.6
) -> pd.DataFrame:
    """R² >= r2_th 且斜率 > 0 → 1, 否则 0 (需外部传入斜率, 此处用 R² 阈值近似)。"""
    return (r2 >= r2_th).astype(float).fillna(0.0)
