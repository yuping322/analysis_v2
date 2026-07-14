"""Strategy Registry — re-exported from canonical source.

All strategy definitions (ALL_STRATEGIES, BASELINE_STRATEGIES, NEW_FACTOR_STRATEGIES,
SINGLE_FACTOR_STRATEGIES, COMBINED_STRATEGIES, PRODUCTION_STRATEGIES, LEGACY_STRATEGIES,
JQ_STRATEGIES, MIGRATED_JQ_STRATEGIES, FUSION_STRATEGIES, BT_PERIODS)
and helper functions are now defined in analysis_v2/strategies/registry.py.

This module exists only as a compatibility shim.
"""

from __future__ import annotations

from analysis_v2.strategies.registry import (  # noqa: F401
    ALL_STRATEGIES,
    BASELINE_STRATEGIES,
    BT_PERIODS,
    COMBINED_STRATEGIES,
    FUSION_STRATEGIES,
    JQ_STRATEGIES,
    LEGACY_STRATEGIES,
    MIGRATED_JQ_STRATEGIES,
    NEW_FACTOR_STRATEGIES,
    PRODUCTION_STRATEGIES,
    SINGLE_FACTOR_STRATEGIES,
    get_factor_names,
    get_strategies_by_group,
    get_strategy_display,
    get_strategy_group,
    get_strategy_names,
    get_weights,
)

__all__ = [
    "ALL_STRATEGIES",
    "BASELINE_STRATEGIES",
    "BT_PERIODS",
    "COMBINED_STRATEGIES",
    "FUSION_STRATEGIES",
    "NEW_FACTOR_STRATEGIES",
    "PRODUCTION_STRATEGIES",
    "SINGLE_FACTOR_STRATEGIES",
    "get_factor_names",
    "get_strategies_by_group",
    "get_strategy_display",
    "get_strategy_group",
    "get_strategy_names",
    "get_weights",
]
