"""
ETF+Alpha 两层策略因子

Beta 层: ETF R²-momentum (log-linear R² × 年化增长率)
Alpha 层: 个股 R²-momentum (vol-penalized 合成分数)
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


@FactorRegistry.register("etf_r2_momentum_20d", aliases=["ETF_R2_MOM_20D"])
def etf_r2_momentum_panel(close: pd.DataFrame) -> pd.DataFrame:
    """ETF 层：R² 动量（log-linear R² × 年化增长率）"""
    return close.rolling(20).apply(_r2_momentum, raw=True)


@FactorRegistry.register("etf_alpha_score", aliases=["ETF_ALPHA_SCORE"])
def etf_alpha_score_panel(
    close: pd.DataFrame,
    mom_window: int = 20,
    vol_window: int = 20,
    mom_weight: float = 0.7,
) -> pd.DataFrame:
    """Alpha 层综合分数：截面 rank(动量)×0.7 + rank(-波动率)×0.3"""
    mom = close.rolling(mom_window).apply(_r2_momentum, raw=True)
    mom_rank = mom.rank(axis=1, pct=True).fillna(0)
    log_ret = np.log(close / close.shift(1))
    vol = log_ret.rolling(vol_window).std() * np.sqrt(252)
    vol_rank = vol.rank(axis=1, pct=True).fillna(0)
    return mom_weight * mom_rank + (1 - mom_weight) * (1 - vol_rank)
