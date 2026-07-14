"""
ETF+Alpha 两层策略因子

Beta 层: ETF R²-momentum (log-linear R² × 年化增长率)
Alpha 层: 个股 R²-momentum (vol-penalized 合成分数)

直接注册为 IndicatorFactor 函数，skip position arg 留给调用者。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .base import FactorRegistry


def _r2_momentum(arr: np.ndarray) -> float:
    if len(arr) < 5:
        return np.nan
    y = np.log(arr)
    x = np.arange(len(y))
    if not np.all(np.isfinite(y)):
        return np.nan
    try:
        s, i = np.polyfit(x, y, 1)
        p = s * x + i
        ss_res = np.sum((y - p) ** 2)
        ss_tot = max(np.sum((y - np.mean(y)) ** 2), 1e-10)
        r2 = 1 - ss_res / ss_tot
        return (np.exp(s * 250) - 1) * r2
    except np.linalg.LinAlgError:
        return np.nan


def _etf_r2_momentum(close: pd.Series, window: int = 20, **kwargs) -> pd.Series:
    return close.rolling(window).apply(_r2_momentum, raw=True)


def _etf_alpha_score(close: pd.Series, window: int = 20, mom_weight: float = 0.7, **kwargs) -> pd.Series:
    mom = close.rolling(window).apply(_r2_momentum, raw=True)
    vol = np.log(close / close.shift(1)).rolling(20).std() * np.sqrt(252)
    return mom_weight * mom + (1 - mom_weight) * (1 - vol)


FactorRegistry.register("etf_r2_momentum", _etf_r2_momentum,
                        inputs=["close"], params={"window": 20},
                        category="momentum",
                        description="ETF R²动量：log-linear 增长×R²",
                        aliases=["ETF_R2_MOM"])

FactorRegistry.register("etf_alpha_score", _etf_alpha_score,
                        inputs=["close"], params={"window": 20, "mom_weight": 0.7},
                        category="momentum",
                        description="个股Alpha分数：rank(R²动量)×0.7 + rank(-波动率)×0.3",
                        aliases=["ETF_ALPHA_SCORE"])
