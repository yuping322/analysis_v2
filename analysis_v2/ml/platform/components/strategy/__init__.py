"""Strategy components — V4 combined strategy, config, and registry.
"""

from __future__ import annotations

from analysis_v2.ml.platform.components.strategy.comparison import (
    StrategyComparisonComponent,
    BT_PERIODS,
    compare_all,
    compute_ic,
    print_summary,
    results_to_dataframe,
)
from analysis_v2.ml.platform.components.strategy.config import (
    DEFAULT_V4_CONFIG,
    StrategyMeta,
    V4Config,
)
from analysis_v2.ml.platform.components.strategy.strategy import (
    CombinedStrategy,
    CombinedStrategyComponent,
)
from analysis_v2.ml.platform.components.strategy.strategy_registry import (
    ALL_STRATEGIES,
    BASELINE_STRATEGIES,
    JQ_STRATEGIES,
    LEGACY_STRATEGIES,
    MIGRATED_JQ_STRATEGIES,
    NEW_FACTOR_STRATEGIES,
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
    "CombinedStrategy",
    "CombinedStrategyComponent",
    "DEFAULT_V4_CONFIG",
    "JQ_STRATEGIES",
    "LEGACY_STRATEGIES",
    "MIGRATED_JQ_STRATEGIES",
    "NEW_FACTOR_STRATEGIES",
    "SINGLE_FACTOR_STRATEGIES",
    "StrategyComparisonComponent",
    "StrategyMeta",
    "V4Config",
    "compare_all",
    "compute_ic",
    "get_factor_names",
    "get_strategies_by_group",
    "get_strategy_display",
    "get_strategy_group",
    "get_strategy_names",
    "get_weights",
    "print_summary",
    "results_to_dataframe",
]
