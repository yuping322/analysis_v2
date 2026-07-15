"""Daily backtest engine — vendored from v3/backtest/engine_daily.py.

The long-table (trade_date, instrument) interface is preserved for backward
compatibility, but the return/turnover/cost math is delegated to
``analysis_v2.backtesting.strategy_runner.execute_weights`` (ADR-0005) —
this module only pivots to/from the wide panels that function expects.

Note: this changes the turnover convention. The pre-consolidation version
halved turnover (``sum(|w_t - w_{t-1}|) / 2``) before charging
``transaction_cost_bps`` on that halved figure; ``execute_weights`` uses the
unhalved convention shared by every other engine (see
docs/adr/0005-backtest-execution-core-consolidation.md), so turnover values
here are now ~2x their pre-consolidation numbers for the same trades, while
net returns for a given ``transaction_cost_bps`` are unchanged (the cost
formula scales with the same convention change).
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import pandas as pd

from analysis_v2.backtesting.cost_model import DEFAULT_COSTS, TradingCosts
from analysis_v2.backtesting.strategy_runner import execute_weights
from analysis_v2.ml.platform import ComponentBase, ComponentMeta, Lifecycle

if TYPE_CHECKING:
    from analysis_v2.ml.platform.protocols.context import Context

logger = logging.getLogger(__name__)


def run_daily_backtest(
    weights: pd.DataFrame,
    market: pd.DataFrame,
    transaction_cost_bps: float | None = None,
    execution_lag_days: int = 1,
    *,
    costs: TradingCosts | None = None,
) -> pd.DataFrame:
    """Run a daily backtest with T+N execution lag.

    Args:
        weights: Weight data with trade_date, instrument, weight columns.
        market: Market data with trade_date, instrument, future_return_1d
            columns (``future_return_1d[t] = close[t+1] / close[t] - 1``,
            per ``factors/commercial_bridge.py``).
        transaction_cost_bps: legacy scalar cost, converted via
            ``TradingCosts.from_bps``; ignored when ``costs`` is given.
            Defaults to ``DEFAULT_COSTS`` when neither is given.
        execution_lag_days: Execution lag in days (default 1 = T+1).
        costs: shared trading cost assumptions (see ``cost_model.py``);
            takes precedence over ``transaction_cost_bps``.

    Returns:
        Backtest result with trade_date, gross_return, turnover, cost,
        net_return columns.
    """
    if costs is None:
        costs = (
            TradingCosts.from_bps(transaction_cost_bps)
            if transaction_cost_bps is not None
            else DEFAULT_COSTS
        )

    w_wide = weights.pivot_table(
        index="trade_date", columns="instrument", values="weight", aggfunc="last"
    ).fillna(0.0)
    fwd_wide = market.pivot_table(
        index="trade_date",
        columns="instrument",
        values="future_return_1d",
        aggfunc="last",
    )
    same_day_returns = fwd_wide.shift(1)

    exec_result = execute_weights(
        w_wide, same_day_returns, costs=costs, execution_lag=execution_lag_days
    )

    return pd.DataFrame(
        {
            "trade_date": exec_result.gross_returns.index,
            "gross_return": exec_result.gross_returns.to_numpy(),
            "turnover": exec_result.turnover.to_numpy(),
            "cost": exec_result.cost.to_numpy(),
            "net_return": exec_result.net_returns.to_numpy(),
        }
    ).reset_index(drop=True)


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
