"""Platform backtest components — absorbed from v3/backtest, v3/pipelines, and strategy scripts."""

from __future__ import annotations

from analysis_v2.ml.platform.components.backtest.corporate_action import (
    adjust_returns_for_corporate_actions,
    handle_suspension_in_weights,
)
from analysis_v2.ml.platform.components.backtest.daily_engine import (
    DailyBacktestEngine,
    run_daily_backtest,
)
from analysis_v2.ml.platform.components.backtest.long_only import (
    BTResult,
    LongOnlyBacktestComponent,
    backtest_all,
    run_bt,
)
from analysis_v2.ml.platform.components.backtest.rolling_backtest import (
    RollingBacktestComponent,
)
from analysis_v2.ml.platform.components.backtest.transaction_cost import (
    apply_transaction_cost,
)

__all__ = [
    "BTResult",
    "DailyBacktestEngine",
    "LongOnlyBacktestComponent",
    "RollingBacktestComponent",
    "adjust_returns_for_corporate_actions",
    "apply_transaction_cost",
    "backtest_all",
    "handle_suspension_in_weights",
    "run_bt",
    "run_daily_backtest",
]
