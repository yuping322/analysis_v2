"""StrategyComparisonComponent — re-export from canonical strategies/comparison.

This module is maintained only for backward-compatible import paths.
New code should import from ``analysis_v2.strategies.comparison`` directly.
"""

from __future__ import annotations

from analysis_v2.strategies.comparison import (  # noqa: F401
    compare_all,
    compute_ic,
    compute_returns_panel,
    print_summary,
    resolve_strategy_weights,
    results_to_dataframe,
)


def _get_BT_PERIODS():  # backward-compat shim
    from analysis_v2.strategies.registry import BT_PERIODS
    return BT_PERIODS


def __getattr__(name):  # PEP 562 lazy attribute
    if name == "BT_PERIODS":
        return _get_BT_PERIODS()
    raise AttributeError(name)
from analysis_v2.strategies.composite.combined import (  # noqa: F401
    StrategyComparisonComponent,
)


def __getattr__(name):
    import importlib
    _mod = importlib.import_module("analysis_v2.strategies.comparison")
    if hasattr(_mod, name):
        return getattr(_mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BT_PERIODS",
    "StrategyComparisonComponent",
    "compare_all",
    "compute_ic",
    "compute_returns_panel",
    "print_summary",
    "resolve_strategy_weights",
    "results_to_dataframe",
]
