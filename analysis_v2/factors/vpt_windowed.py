"""Windowed VPT (Volume Price Trend) factor — cross-sectional panel function.

VPT(20d) = rolling_sum(ΔP/P × volume) / rolling_sum(volume) over 20 days
This is the best-performing alpha factor from research/etf_to_stock_beta_alpha/
(v18-v19 conclusion: pure VPT20 > momentum + VPT20 > momentum alone).

Registered in FactorRegistry so FactorCache can compute and cache it.

Usage:
    from analysis_v2.core import FactorCache
    cache = FactorCache()
    vpt20 = cache.get("vpt_windowed_20", "2026-01-01", "2026-07-01")
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .base import FactorRegistry


def _compute_vpt_windowed(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    window: int,
) -> pd.DataFrame:
    """Compute windowed VPT = rolling sum of (pct_chg × volume) / rolling sum of volume.

    Parameters
    ----------
    close : pd.DataFrame
        (date × symbol) close prices.
    volume : pd.DataFrame
        (date × symbol) volume.
    window : int
        Rolling window length.

    Returns
    -------
    pd.DataFrame
        Cross-sectionally ranked VPT values (percentile [0,1]).
    """
    pct_chg = close.pct_change().fillna(0)
    vpt = pct_chg * volume
    numerator = vpt.rolling(window).sum()
    denominator = volume.rolling(window).sum().replace(0, np.nan)
    result = numerator / denominator
    # Cross-sectional rank to percentile
    return result.rank(axis=1, pct=True).fillna(0.5)


def _make_vpt_factor(close: pd.DataFrame, volume: pd.DataFrame, window: int) -> pd.DataFrame:
    """Wrapper for FactorCache: accepts close+volume via MultiIndex panel or separate DataFrames."""
    if isinstance(close.columns, pd.MultiIndex):
        # MultiIndex: first level is field name
        close_df = close.xs("close", axis=1, level=1) if "close" in close.columns.get_level_values(1) else close
        volume_df = close.xs("volume", axis=1, level=1) if "volume" in close.columns.get_level_values(1) else volume
    else:
        close_df = close
        volume_df = volume
    return _compute_vpt_windowed(close_df, volume_df, window)


# Register each VPT window
for window in [10, 15, 20, 25, 60]:
    name = f"vpt_windowed_{window}"
    aliases = [f"VPT{window}", f"vpt{window}"]
    if window == 20:
        aliases.extend(["VPT_20", "vpt_20"])

    FactorRegistry.register(
        name,
        lambda df, w=window: _make_vpt_factor(df, df, w),
        inputs=["close", "volume"],
        params={"window": window},
        output_names=[f"VPT({window}d)"],
        category="momentum",
        description=f"Windowed Volume Price Trend, {window}-day window",
    )

    # Register aliases
    for alias in aliases:
        FactorRegistry.register_alias(alias, name)
