"""StrategyComparisonComponent — re-export from canonical strategies/comparison.

This module is maintained only for backward-compatible import paths.
New code should import from ``analysis_v2.strategies.comparison`` directly.
"""

from __future__ import annotations

from analysis_v2.strategies.comparison import (  # noqa: F401
    BT_PERIODS,
    StrategyComparisonComponent,
    compare_all,
    compute_ic,
    compute_returns_panel,
    print_summary,
    resolve_strategy_weights,
    results_to_dataframe,
)

__all__ = [
    "StrategyComparisonComponent",
    "BT_PERIODS",
    "compare_all",
    "compute_ic",
    "compute_returns_panel",
    "print_summary",
    "resolve_strategy_weights",
    "results_to_dataframe",
]
