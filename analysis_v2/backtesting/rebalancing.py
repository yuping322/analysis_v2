"""Transaction cost-aware rebalancing — trade calculation, scheduling, and threshold monitoring."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class RebalancingConfig:
    frequency: str = "monthly"
    threshold: float = 0.05
    commission_rate: float = 0.0003
    slippage_rate: float = 0.0001
    market_impact: float = 0.0002
    min_trade_size: float = 0.01
    tax_rate: float = 0.0


@dataclass
class RebalancingTrade:
    asset: str
    current_weight: float
    target_weight: float
    trade_amount: float
    trade_cost: float


@dataclass
class RebalancingResult:
    trades: list[RebalancingTrade]
    total_cost: float
    turnover: float
    n_trades: int
    cost_as_pct_of_portfolio: float


def calculate_rebalancing_trades(
    current_weights: dict[str, float],
    target_weights: dict[str, float],
    portfolio_value: float,
    config: RebalancingConfig,
) -> RebalancingResult:
    """Calculate trades needed to rebalance from current to target weights.

    Computes transaction costs including commission, slippage, and market impact.
    Filters out trades below the minimum trade size threshold.

    Args:
        current_weights: Dict of asset -> current weight
        target_weights: Dict of asset -> target weight
        portfolio_value: Total portfolio value in currency units
        config: Rebalancing configuration

    Returns:
        RebalancingResult with all trades and cost summary
    """
    all_assets = set(current_weights) | set(target_weights)
    if pd.isna(portfolio_value) or portfolio_value <= 0:
        raise ValueError(
            f"calculate_rebalancing_trades: invalid portfolio_value={portfolio_value}"
        )
    trades: list[RebalancingTrade] = []
    total_turnover = 0.0
    total_cost = 0.0

    for asset in sorted(all_assets):
        cw = current_weights.get(asset, 0.0)
        tw = target_weights.get(asset, 0.0)
        diff = tw - cw

        if abs(diff) <= config.min_trade_size:
            continue

        trade_value = abs(diff) * portfolio_value
        commission = trade_value * config.commission_rate
        slippage = trade_value * config.slippage_rate
        impact = trade_value * config.market_impact
        cost = commission + slippage + impact

        trades.append(
            RebalancingTrade(
                asset=asset,
                current_weight=cw,
                target_weight=tw,
                trade_amount=diff * portfolio_value,
                trade_cost=cost,
            )
        )
        total_turnover += abs(diff)
        total_cost += cost

    return RebalancingResult(
        trades=trades,
        total_cost=total_cost,
        turnover=total_turnover,
        n_trades=len(trades),
        cost_as_pct_of_portfolio=total_cost / portfolio_value,
    )


def apply_rebalancing_schedule(
    dates: list[str],
    weight_schedule: list[dict[str, float]],
    portfolio_value_series: pd.Series,
    config: RebalancingConfig,
) -> list[RebalancingResult]:
    """Apply a sequence of rebalancing trades over time.

    For each rebalancing date, computes trades to move from the previous
    target weights to the new target weights, using the portfolio value
    at that date.

    Args:
        dates: List of rebalancing dates (strings)
        weight_schedule: List of target weight dicts, one per date
        portfolio_value_series: Series with portfolio value indexed by date
        config: Rebalancing configuration

    Returns:
        List of RebalancingResult per rebalancing event (excluding the initial date)
    """
    if len(dates) != len(weight_schedule):
        msg = "dates and weight_schedule must have the same length"
        raise ValueError(msg)

    results: list[RebalancingResult] = []
    for i in range(1, len(dates)):
        current = weight_schedule[i - 1]
        target = weight_schedule[i]
        port_value = float(portfolio_value_series.loc[dates[i]])
        result = calculate_rebalancing_trades(current, target, port_value, config)
        results.append(result)

    return results


def threshold_rebalance(
    current_weights: dict[str, float],
    target_weights: dict[str, float],
    config: RebalancingConfig,
) -> tuple[bool, RebalancingResult | None]:
    """Check if rebalancing is needed based on weight drift threshold.

    Returns (False, None) if max weight drift is below the threshold.
    Returns (True, RebalancingResult) if rebalancing is triggered.

    Args:
        current_weights: Dict of asset -> current weight
        target_weights: Dict of asset -> target weight
        config: Rebalancing configuration

    Returns:
        Tuple of (needs_rebalance, result_or_none)
    """
    all_assets = set(current_weights) | set(target_weights)
    max_drift = (
        max(
            abs(target_weights.get(a, 0.0) - current_weights.get(a, 0.0))
            for a in all_assets
        )
        if all_assets
        else 0.0
    )

    if max_drift < config.threshold:
        return False, None

    result = calculate_rebalancing_trades(current_weights, target_weights, 1.0, config)
    return True, result
