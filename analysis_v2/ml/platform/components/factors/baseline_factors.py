"""Baseline factors — strategy_a's single-factor strategies (S1-S16, P1-P6).

Provides factor computation for 5 baseline factors (from strategy_a's
factor cache) and 24 production factors (prod_* from P1-P6 strategies).

Baseline factors that require fundamental data (yoy_eps_q, defense_profitability,
dim_quality) use proxy implementations from available OHLCV/money-flow data
when running on synthetic data.  When real fundamental data is available
(via strategy_a's factors_cache parquet files), those are loaded instead.

Flow-based and liquidity-based factors (flow_net_mom_20, liquidity_amihud)
are computed directly from available panels.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.core import FactorCache
from analysis_v2.ml.platform.primitives.cross_sectional import (
    cross_rank,
    cross_zscore,
    negate,
    safe_rank,
)

logger = logging.getLogger(__name__)

# ── Helpers ─────────────────────────────────────────────────────────────


def _rank_pct(df: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional percentile rank [0, 1] with NaN handling."""
    return df.rank(axis=1, pct=True).fillna(0.5)


def _rolling_sum(df: pd.DataFrame, window: int) -> pd.DataFrame:
    return df.rolling(window=window, min_periods=1).sum()


def _rolling_mean(df: pd.DataFrame, window: int) -> pd.DataFrame:
    return df.rolling(window=window, min_periods=1).mean()


def _rolling_std(df: pd.DataFrame, window: int, ddof: int = 1) -> pd.DataFrame:
    return df.rolling(window=window, min_periods=1).std(ddof=ddof)


# ── Baseline Factors ───────────────────────────────────────────────────


def factor_yoy_eps_q(
    close: pd.DataFrame | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """YOY_EPS_Q = proxy for YoY EPS quarterly growth.

    Real implementation requires fundamental data (quarterly EPS).
    Proxy: rank(-reversal_20d) — stocks with strong short-term momentum
    are proxied as having positive earnings growth.
    """
    if close is not None and not close.empty:
        rev_20d = close.pct_change(20, fill_method=None)
        return _rank_pct(rev_20d).fillna(0.5)
    return pd.DataFrame()


def factor_defense_profitability(
    close: pd.DataFrame | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """DEFENSE_PROFITABILITY = proxy for defensive profitability.

    Real implementation requires fundamental data (ROE, gross margin).
    Proxy: rank(-vol_60d) — low volatility as defensive quality proxy.
    """
    if close is not None and not close.empty:
        ret = close.pct_change(fill_method=None)
        vol_60d = ret.rolling(60, min_periods=10).std()
        return _rank_pct(negate(vol_60d)).fillna(0.5)
    return pd.DataFrame()


def factor_dim_quality(
    close: pd.DataFrame | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """DIM_QUALITY = proxy for dimensional quality score.

    Real implementation requires fundamental data.
    Proxy: rank(profitability) + rank(stability) composite, using
    - profitability proxied by close / high (recovery strength)
    - stability proxied by -vol_20d
    """
    if close is not None and not close.empty:
        ret = close.pct_change(fill_method=None)
        vol_20d = ret.rolling(20, min_periods=5).std()
        stability = negate(vol_20d)
        # Recovery from low: close relative to 60d range
        high_60d = close.rolling(60, min_periods=10).max()
        low_60d = close.rolling(60, min_periods=10).min()
        range_pos = (close - low_60d) / (high_60d - low_60d).replace(0, np.nan)
        quality = _rank_pct(range_pos) * 0.5 + _rank_pct(stability) * 0.5
        return quality.fillna(0.5)
    return pd.DataFrame()


def factor_flow_net_mom_20(
    large_net_inflow: pd.DataFrame | None = None,
    amount: pd.DataFrame | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """FLOW_NET_MOM_20 = rank(rolling_sum(net_money_flow, 20)).

    Net money flow momentum over 20 trading days.
    Uses large_net_inflow from the money flow panel.
    Matches strategy_a's flow_net_mom_20 computation.
    """
    if large_net_inflow is not None and not large_net_inflow.empty:
        flow_mom = _rolling_sum(large_net_inflow, 20)
        return _rank_pct(flow_mom).fillna(0.5)
    return pd.DataFrame()


def factor_liquidity_amihud(
    close: pd.DataFrame | None = None,
    volume: pd.DataFrame | None = None,
    amount: pd.DataFrame | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """LIQUIDITY_AMIHUD = rank(-amihud_illiquidity).

    Amihud illiquidity = mean(|return| / dollar_volume) over 20 days.
    Higher score = more liquid = lower illiquidity.
    Uses close and amount (dollar volume proxy).
    """
    if close is not None and volume is not None and not close.empty:
        ret = close.pct_change(fill_method=None).abs()
        dv = amount if amount is not None else close * volume
        illiq = (ret / dv).rolling(20, min_periods=5).mean()
        return _rank_pct(negate(illiq.fillna(0))).fillna(0.5)
    return pd.DataFrame()


# ── Production Factor Stubs (prod_*) ───────────────────────────────────

# These 24 factors come from strategy_a's production environment and
# cannot be re-implemented from OHLCV data alone.  They all return
# constant median score (0.5) so that strategies referencing them still
# produce valid comparison results (equal weights on all stubs → equal
# composite → random stock selection).


def _make_prod_stub(name: str) -> Any:
    """Create a production factor stub returning constant 0.5."""

    def stub_fn(
        close: pd.DataFrame | None = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        if close is not None and not close.empty:
            return pd.DataFrame(0.5, index=close.index, columns=close.columns)
        return pd.DataFrame()

    stub_fn.__name__ = f"factor_{name}"
    stub_fn.__doc__ = f"{name.upper()} = stub (constant 0.5). Original implementation requires production factor code not available in this repo."
    return stub_fn


PROD_FACTOR_NAMES = [
    "prod_amt_std",
    "prod_pv_anomaly_std",
    "prod_vol_mean_decline",
    "prod_close_rank_std",
    "prod_amp_vol_std",
    "prod_indneut_ret_amt_std",
    "prod_intraday_ret_std",
    "prod_close_std",
    "prod_ret_amt_std",
    "prod_vwap_price_std",
    "prod_vwap_vol_combo",
    "prod_pv_neg_corr_10d",
    "prod_delta_pv_neg_corr",
    "prod_indneut_pv_neg_corr",
    "prod_indneut_price_momentum",
    "prod_indneut_ret_vol",
    "prod_ret_vol_combo",
    "prod_rel_volume_momentum",
    "prod_vwap_deviation_decay",
    "prod_low_close_var",
    "prod_low_volume_var",
    "prod_volume_amplitude",
    "prod_vol_exchange_ratio",
    "prod_fund_flow_corr",
    "prod_reversal_5d",
    "prod_low_turnover_20d",
]

_cache = FactorCache()


def factor_yoy_eps_q_cached(start: str, end: str) -> pd.DataFrame:
    return _cache.get("yoy_eps_q", start, end)


def factor_defense_profitability_cached(start: str, end: str) -> pd.DataFrame:
    return _cache.get("defense_profitability", start, end)


def factor_dim_quality_cached(start: str, end: str) -> pd.DataFrame:
    return _cache.get("dim_quality", start, end)


def factor_flow_net_mom_20_cached(start: str, end: str) -> pd.DataFrame:
    return _cache.get("flow_net_mom_20", start, end)


def factor_liquidity_amihud_cached(start: str, end: str) -> pd.DataFrame:
    return _cache.get("liquidity_amihud", start, end)


BASELINE_CACHED_FACTORS: dict[str, callable] = {
    "yoy_eps_q_cached": factor_yoy_eps_q_cached,
    "defense_profitability_cached": factor_defense_profitability_cached,
    "dim_quality_cached": factor_dim_quality_cached,
    "flow_net_mom_20_cached": factor_flow_net_mom_20_cached,
    "liquidity_amihud_cached": factor_liquidity_amihud_cached,
}

# ── Registry ───────────────────────────────────────────────────────────

BASELINE_FACTORS: dict[str, callable] = {
    "yoy_eps_q": factor_yoy_eps_q,
    "defense_profitability": factor_defense_profitability,
    "dim_quality": factor_dim_quality,
    "flow_net_mom_20": factor_flow_net_mom_20,
    "liquidity_amihud": factor_liquidity_amihud,
}

# Add production stubs
for name in PROD_FACTOR_NAMES:
    BASELINE_FACTORS[name] = _make_prod_stub(name)

# Panel dependencies — each factor needs these raw panels
BASELINE_PANEL_DEPS: dict[str, list[str]] = {
    "yoy_eps_q": ["close"],
    "defense_profitability": ["close"],
    "dim_quality": ["close"],
    "flow_net_mom_20": ["large_net_inflow", "amount"],
    "liquidity_amihud": ["close", "volume", "amount"],
}

# All prod stubs depend on close panel for sizing
for name in PROD_FACTOR_NAMES:
    if name not in BASELINE_PANEL_DEPS:
        BASELINE_PANEL_DEPS[name] = ["close"]



def compute_baseline_factor_panels(
    panels: dict[str, Any],
    factor_names: list[str] | None = None,
) -> dict[str, pd.DataFrame]:
    """Compute baseline factor panels from raw market data.

    Args:
        panels: Raw market data panels (close, volume, amount, etc.).
        factor_names: Subset to compute; None = all registered.

    Returns:
        Factor name -> wide panel dict.
    """
    if factor_names is None:
        factor_names = list(BASELINE_FACTORS.keys())

    results: dict[str, pd.DataFrame] = {}
    computed: set[str] = set()

    for name in factor_names:
        fn = BASELINE_FACTORS.get(name)
        if fn is None:
            logger.warning("Unknown baseline factor: %s", name)
            continue

        # Gather kwargs from panels
        deps = BASELINE_PANEL_DEPS.get(name, [])
        kwargs = {dep: panels[dep] for dep in deps if dep in panels}

        try:
            result = fn(**kwargs)
            if result is not None and not result.empty:
                results[name] = result
                computed.add(name)
            else:
                logger.warning("Baseline factor '%s' returned empty", name)
        except Exception as e:
            logger.error("Failed to compute baseline factor '%s': %s", name, e)

    logger.info("Computed %d/%d baseline factors", len(computed), len(factor_names))
    return results


__all__ = [
    "BASELINE_FACTORS",
    "BASELINE_CACHED_FACTORS",
    "BASELINE_PANEL_DEPS",
    "compute_baseline_factor_panels",
    "factor_yoy_eps_q",
    "factor_defense_profitability",
    "factor_dim_quality",
    "factor_flow_net_mom_20",
    "factor_liquidity_amihud",
    "factor_yoy_eps_q_cached",
    "factor_defense_profitability_cached",
    "factor_dim_quality_cached",
    "factor_flow_net_mom_20_cached",
    "factor_liquidity_amihud_cached",
]
