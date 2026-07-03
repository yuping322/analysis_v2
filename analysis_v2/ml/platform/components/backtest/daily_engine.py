"""Daily backtest engine — vendored from v3/backtest/engine_daily.py.

Key improvements:
- Import from platform.transaction_cost instead of v3.
- Wrapped as a Component (DailyBacktestEngine) for PipelineBuilder.
- Retained ``run_daily_backtest`` as a standalone function for backward compat.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import pandas as pd

from analysis_v2.ml.platform import ComponentBase, ComponentMeta, Lifecycle
from analysis_v2.ml.platform.components.backtest.transaction_cost import (
    apply_transaction_cost,
)

if TYPE_CHECKING:
    from analysis_v2.ml.platform.protocols.context import Context

logger = logging.getLogger(__name__)


def _compute_turnover(weights: pd.DataFrame) -> pd.Series:
    """Compute actual turnover: sum of absolute weight changes / 2.

    Turnover definition: sum(|w_t - w_{t-1}|) / 2,
    where w_{t-1} is the previous trading day's weight.
    New stocks entering the portfolio are treated as changing from 0 weight,
    and exited stocks as changing to 0.
    """
    dups = weights.duplicated(subset=["trade_date", "instrument"], keep=False)
    if dups.any():
        logger.warning(
            "_compute_turnover: %d duplicate (trade_date, instrument) pairs found, "
            "using last occurrence",
            dups.sum(),
        )
    dates = sorted(weights["trade_date"].unique())
    turnovers: dict[str, float] = {}

    prev_weights: dict[str, float] = {}
    for date in dates:
        curr = (
            weights[weights["trade_date"] == date]
            .set_index("instrument")["weight"]
            .to_dict()
        )
        all_instruments = set(curr) | set(prev_weights)
        total_change = sum(
            abs(curr.get(ins, 0.0) - prev_weights.get(ins, 0.0))
            for ins in all_instruments
        )
        turnovers[date] = total_change / 2.0
        prev_weights = curr

    return pd.Series(turnovers, name="turnover")


def run_daily_backtest(
    weights: pd.DataFrame,
    market: pd.DataFrame,
    transaction_cost_bps: float,
    execution_lag_days: int = 1,
) -> pd.DataFrame:
    """Run a daily backtest with T+N execution lag.

    Args:
        weights: Weight data with trade_date, instrument, weight columns.
        market: Market data with trade_date, instrument, future_return_1d columns.
        transaction_cost_bps: Transaction cost in basis points.
        execution_lag_days: Execution lag in days (default 1 = T+1).

    Returns:
        Backtest result with trade_date, gross_return, turnover, net_return columns.
    """
    all_dates = sorted(market["trade_date"].unique())
    date_to_exec = {
        d: all_dates[i + execution_lag_days]
        for i, d in enumerate(all_dates)
        if i + execution_lag_days < len(all_dates)
    }

    weights_shifted = weights.copy()
    weights_shifted["decision_date"] = weights_shifted["trade_date"]
    weights_shifted["exec_date"] = weights_shifted["trade_date"].map(date_to_exec)
    weights_shifted = weights_shifted.dropna(subset=["exec_date"])

    merged = weights_shifted.merge(
        market[["trade_date", "instrument", "future_return_1d"]],
        left_on=["exec_date", "instrument"],
        right_on=["trade_date", "instrument"],
        how="left",
    )

    gross = (
        merged.assign(contrib=merged["weight"] * merged["future_return_1d"])
        .groupby("decision_date", as_index=False)["contrib"]
        .sum()
        .rename(columns={"decision_date": "trade_date", "contrib": "gross_return"})
    )
    gross = gross.sort_values("trade_date").reset_index(drop=True)

    turnover_series = _compute_turnover(weights)
    gross["turnover"] = gross["trade_date"].map(turnover_series).fillna(0.0)

    return apply_transaction_cost(gross, turnover_bps=transaction_cost_bps)


class DailyBacktestEngine(ComponentBase):
    """Daily backtest engine as a Platform Component.

    Reads weight, market-return, and close panels from Context,
    runs a T+N daily backtest, and writes the performance panel.

    Required context panels:
        - ``weights``: weight decisions (trade_date, instrument, weight).
        - ``market_returns``: market data (trade_date, instrument, future_return_1d).

    Produces panel:
        - ``backtest_performance``: daily performance with net_return.
    """

    meta = ComponentMeta(
        name="daily_backtest_engine",
        category="backtesting",
        lifecycle=Lifecycle.CORE,
        depends_on=("weights", "market_returns"),
        description="T+N daily backtest engine from platform backtest components",
    )

    def __init__(
        self,
        transaction_cost_bps: float = 3.0,
        execution_lag_days: int = 1,
    ):
        self.transaction_cost_bps = transaction_cost_bps
        self.execution_lag_days = execution_lag_days

    def __call__(self, ctx: Context) -> pd.DataFrame:
        weights = ctx.panel("weights")
        market = ctx.panel("market_returns")
        logger.info(
            "DailyBacktestEngine: weights=%s market=%s cost=%.1fbps lag=%dd",
            weights.shape,
            market.shape,
            self.transaction_cost_bps,
            self.execution_lag_days,
        )
        return run_daily_backtest(
            weights=weights,
            market=market,
            transaction_cost_bps=self.transaction_cost_bps,
            execution_lag_days=self.execution_lag_days,
        )


__all__ = [
    "DailyBacktestEngine",
    "run_daily_backtest",
]
