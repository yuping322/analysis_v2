"""D2 R-Q2.1: RSRS 阻力支撑强度 z-score。

对 HS300 等指数 close/high/low 计算线性回归斜率, 再求 z-score。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def compute_rsrs_zscore(high: pd.Series, low: pd.Series,
                        window: int = 18, z_window: int = 600) -> pd.Series:
    """RSRS z-score 序列: 斜率标准化到 z 分数, 高 z 表示上行阻力弱。

    Args:
        high/low: 指数高/低 Series (按日期)
        window: 斜率回归窗口 (默认 18)
        z_window: 滚动 z-score 窗口 (默认 600 ≈ 2.4 年)
    """
    if isinstance(high, pd.DataFrame):
        high = high.iloc[:, 0]
    if isinstance(low, pd.DataFrame):
        low = low.iloc[:, 0]

    n = len(high)
    x = np.arange(window, dtype=float)
    x_mean = x.mean()
    x_demean = x - x_mean
    denom = float(np.sum(x_demean ** 2))

    h_vals = high.values.astype(float)
    l_vals = low.values.astype(float)

    slopes = np.full(n, np.nan)
    for i in range(window - 1, n):
        h_y = h_vals[i - window + 1 : i + 1]
        l_y = l_vals[i - window + 1 : i + 1]
        valid = np.isfinite(h_y) & np.isfinite(l_y)
        if valid.sum() < max(int(window * 0.6), 5):
            continue
        y = (h_y + l_y) / 2.0
        yc = y[valid] - y[valid].mean()
        xc = x_demean[valid]
        d2 = float(np.sum(xc ** 2)) * float(np.sum(yc ** 2))
        if d2 < 1e-12:
            continue
        slopes[i] = float(np.sum(xc * yc)) / float(np.sum(xc ** 2))

    s = pd.Series(slopes, index=high.index)
    roll_mean = s.rolling(z_window, min_periods=int(z_window * 0.5)).mean()
    roll_std = s.rolling(z_window, min_periods=int(z_window * 0.5)).std()
    z = (s - roll_mean) / roll_std.replace(0, np.nan)
    return z
