"""Market impact models for realistic cost estimation.

Provides both simple volatility-based estimation (for backward compatibility)
and Almgren-Chriss temporary/permanent impact model (for production use).

Reference:
  Almgren & Chriss (2001), "Optimal Execution of Portfolio Transactions"
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# ══ Simple volatility-based impact (backward-compatible) ══


def estimate_market_impact(
    trade_value: float,
    adv: float,
    annualized_volatility: float,
) -> float:
    """Estimate market impact as a fraction of trade value.

    Simple model: impact = daily_vol * sqrt(min(participation, 1.0)).

    Args:
        trade_value: Trade value in CNY.
        adv: Average daily value traded (CNY).
        annualized_volatility: Annualized volatility (e.g. 0.25 = 25%).

    Returns:
        Estimated impact as a fraction (e.g. 0.005 = 0.5%).
    """
    if adv <= 0 or trade_value <= 0:
        return 0.0
    daily_vol = annualized_volatility / np.sqrt(252)
    participation = trade_value / adv
    return daily_vol * np.sqrt(min(participation, 1.0))


def estimate_market_impact_series(
    trade_values: pd.Series,
    adv_series: pd.Series,
    vol_series: pd.Series,
) -> pd.Series:
    """Estimate market impact for a series of trades.

    Args:
        trade_values: Series of trade values indexed by symbol.
        adv_series: Average daily value series indexed by symbol.
        vol_series: Annualized volatility series indexed by symbol.

    Returns:
        Estimated impact fractions indexed by symbol.
    """
    daily_vol = vol_series / np.sqrt(252)
    participation = trade_values / adv_series.replace(0, np.nan)
    participation = participation.clip(upper=1.0)
    return daily_vol * np.sqrt(participation)


# ══ Almgren-Chriss impact model (production-grade) ══


def almgren_chriss_impact_bps(
    trade_value: float,
    adv_20d: float,
    daily_volatility: float,
    *,
    eta: float = 0.142,
    gamma: float = 2.5e-6,
) -> float:
    """Almgren-Chriss temporary + permanent impact (bps).

    Args:
        trade_value: Trade value in CNY.
        adv_20d: 20-day average daily value traded (CNY).
        daily_volatility: Daily return volatility (e.g. 0.02 = 2%).
        eta: Temporary impact coefficient (A-share calibration ~0.142).
        gamma: Permanent impact coefficient (higher for small caps).

    Returns:
        Impact cost in bps (0.01%).
    """
    if adv_20d <= 0 or trade_value <= 0:
        return 0.0

    X = trade_value / adv_20d  # participation rate
    sigma = daily_volatility

    # Temporary impact: eta * sigma * sqrt(X)
    temp_impact = eta * sigma * np.sqrt(X)

    # Permanent impact: gamma * X
    perm_impact = gamma * X

    # Convert to bps
    return (temp_impact + perm_impact) * 10000.0


def compute_turnover_cost(
    weights_before: pd.Series,
    weights_after: pd.Series,
    prices: pd.Series,
    adv_20d: pd.Series,
    volatility: pd.Series,
    aum: float,
    *,
    commission_bps: float = 3.0,
    stamp_duty_bps: float = 5.0,
) -> float:
    """Compute total transaction cost including market impact for a rebalance.

    Args:
        weights_before: Pre-rebalance portfolio weights (symbol -> weight).
        weights_after: Post-rebalance portfolio weights (symbol -> weight).
        prices: Current close prices (symbol -> CNY).
        adv_20d: 20-day average daily value (symbol -> CNY).
        volatility: Daily return volatility (symbol -> fraction).
        aum: Portfolio assets under management (CNY).
        commission_bps: Broker commission in bps.
        stamp_duty_bps: Stamp duty in bps (sell only).

    Returns:
        Total cost in bps of AUM.
    """
    all_symbols = set(weights_before.index) | set(weights_after.index)
    total_cost_bps = 0.0

    for sym in all_symbols:
        w_before = weights_before.get(sym, 0.0)
        w_after = weights_after.get(sym, 0.0)
        if abs(w_after - w_before) < 1e-10:
            continue

        trade_value = abs(w_after - w_before) * aum

        # Fixed costs (commission + stamp duty) in bps of AUM
        fixed_cost = (commission_bps + stamp_duty_bps) / 10000.0
        total_cost_bps += trade_value / aum * 10000 * fixed_cost

        # Market impact (only for the traded portion)
        adv = adv_20d.get(sym, 0.0)
        vol = volatility.get(sym, 0.02)
        if adv > 0:
            impact = almgren_chriss_impact_bps(trade_value, adv, vol)
            total_cost_bps += impact * (trade_value / aum)

    return total_cost_bps


def estimate_capacity(
    baseline_sharpe: float,
    aum_scenarios: list[float],
    sharpe_decay: list[float],
    *,
    max_decay_pct: float = 0.30,
) -> float | None:
    """Estimate strategy capacity: max AUM before Sharpe decays > threshold.

    Args:
        baseline_sharpe: Sharpe at minimal AUM.
        aum_scenarios: Tested AUM levels.
        sharpe_decay: Corresponding Sharpe ratios at each AUM level.
        max_decay_pct: Maximum acceptable Sharpe decay (default 30%).

    Returns:
        Estimated capacity (CNY), or None if no scenario exceeds threshold.
    """
    threshold = baseline_sharpe * (1 - max_decay_pct)
    for i, aum in enumerate(aum_scenarios):
        if sharpe_decay[i] < threshold:
            if i == 0:
                return aum
            # Linear interpolation
            prev_aum = aum_scenarios[i - 1]
            prev_sharpe = sharpe_decay[i - 1]
            curr_sharpe = sharpe_decay[i]
            ratio = (
                (threshold - curr_sharpe) / (prev_sharpe - curr_sharpe)
                if prev_sharpe != curr_sharpe
                else 0.5
            )
            return prev_aum + ratio * (aum - prev_aum)
    return None


__all__ = [
    "almgren_chriss_impact_bps",
    "compute_turnover_cost",
    "estimate_capacity",
    "estimate_market_impact",
    "estimate_market_impact_series",
]
