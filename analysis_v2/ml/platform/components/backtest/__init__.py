"""Platform backtest components — absorbed from v3/backtest and v3/pipelines."""

from __future__ import annotations

from analysis_v2.ml.platform.components.backtest.daily_engine import (
    DailyBacktestEngine,
    run_daily_backtest,
)
from analysis_v2.ml.platform.components.backtest.transaction_cost import (
    apply_transaction_cost,
)
from analysis_v2.ml.platform.components.backtest.corporate_action import (
    adjust_returns_for_corporate_actions,
    handle_suspension_in_weights,
)
from analysis_v2.ml.platform.components.backtest.rolling_backtest import (
    RollingBacktestComponent,
)

__all__ = [
    "DailyBacktestEngine",
    "RollingBacktestComponent",
    "adjust_returns_for_corporate_actions",
    "apply_transaction_cost",
    "handle_suspension_in_weights",
    "run_daily_backtest",
]
