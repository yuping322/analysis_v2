"""ETF Beta layer factors — vol+trnd composite score for ETF rotation.

VPT(20d) works for stocks but NOT for ETFs (v19 finding).
The optimal ETF Beta layer uses: vol(50%) + trend-R²(50%) on 20d window.
Top-3 ETFs selected monthly, rest go to cash.

Usage:
    from analysis_v2.factors.etf_beta_score import compute_etf_scores
    scores = compute_etf_scores(close_panel, volume_panel)
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .base import FactorRegistry
from .factory import IndicatorFactor


def compute_etf_vol_rank(close: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """ETF volatility rank: lower vol = higher rank."""
    log_ret = np.log(close / close.shift(1))
    vol = log_ret.rolling(window).std().fillna(0) * np.sqrt(250)
    return vol.rank(axis=1, pct=True, ascending=False).fillna(0.5)


def compute_etf_trend_r2(close: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """ETF trend-R²: linear fit strength = higher rank."""
    n = len(close)
    x_idx = np.arange(n, dtype=float)
    result = close.copy() * np.nan
    for col in close.columns:
        vals = close[col].values
        ci = result.columns.get_loc(col)
        for i in range(window, n):
            y = vals[i - window : i]
            mask = np.isfinite(y)
            if mask.sum() < 5:
                continue
            yc = y[mask] - y[mask].mean()
            xc = x_idx[i - window : i][mask] - x_idx[i - window : i][mask].mean()
            denom = np.sum(xc**2) * np.sum(yc**2)
            if denom < 1e-12:
                continue
            result.iloc[i, ci] = (np.sum(xc * yc) ** 2) / denom
    return result.fillna(0).rank(axis=1, pct=True).fillna(0.5)


def compute_etf_composite(close: pd.DataFrame, vol_weight: float = 0.5) -> pd.DataFrame:
    """ETF composite score: vol(50%) + trend-R²(50%), ranked."""
    vol_r = compute_etf_vol_rank(close)
    trnd_r = compute_etf_trend_r2(close)
    composite = vol_r * vol_weight + trnd_r * (1 - vol_weight)
    return composite.rank(axis=1, pct=True).fillna(0.5)


# Register the composite factor
FactorRegistry.register(
    "etf_vol_trnd_score",
    lambda df, **_kwargs: compute_etf_composite(df),
    aliases=["ETF_VOL_TRND", "etf_beta_score"],
    inputs=["close"],
    params={"vol_weight": 0.5},
    output_names=["ETF_vol_trnd_score"],
    category="momentum",
    description="ETF rotation score: vol(50%) + trend-R²(50%), cross-sectional ranked",
)

# Also register the sub-components for research/debugging
for name, func, desc in [
    ("etf_vol_rank", compute_etf_vol_rank, "ETF volatility rank (lower = better)"),
    ("etf_trend_r2", compute_etf_trend_r2, "ETF trend R² rank (higher = better)"),
]:
    FactorRegistry.register(
        name,
        func,
        inputs=["close"],
        category="momentum",
        description=desc,
    )
