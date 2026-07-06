"""Strategies — 策略定义、注册、组合与全面比较。"""

from analysis_v2.strategies.config import StrategyMeta, V4Config, DEFAULT_V4_CONFIG
from analysis_v2.strategies.registry import (
    ALL_STRATEGIES,
    get_weights,
    get_strategies_by_group,
    get_strategy_names,
    get_factor_names,
    get_strategy_display,
    get_strategy_group,
)
from analysis_v2.strategies.comparison import compare_all, StrategyComparisonComponent

__all__ = [
    "ALL_STRATEGIES",
    "DEFAULT_V4_CONFIG",
    "StrategyComparisonComponent",
    "StrategyMeta",
    "V4Config",
    "compare_all",
    "get_factor_names",
    "get_strategies_by_group",
    "get_strategy_display",
    "get_strategy_group",
    "get_strategy_names",
    "get_weights",
]
