"""Strategies — 策略定义、注册、组合与全面比较。"""

from analysis_v2.strategies.adapters import (
    BaseStrategyAdapter,
    C7Adapter,
    CombinedStrategyAdapter,
)
from analysis_v2.strategies.base import BaseStrategy
from analysis_v2.strategies.config import DEFAULT_V4_CONFIG, StrategyMeta, V4Config
from analysis_v2.strategies.profiles import (
    FactorProfile,
    ProfileManager,
    profile_to_strategy,
)
from analysis_v2.strategies.protocol import Strategy, WeightedCompositeStrategy
from analysis_v2.strategies.templates import (
    EqualWeightStrategy,
    MarketCapWeightStrategy,
    MeanReversionStrategy,
    MomentumStrategy,
    MultiFactorLayeredStrategy,
    RegimeAwareStrategy,
    RegimeTimingStrategy,
    SignalTimingStrategy,
    TopKRankStrategy,
)
from analysis_v2.strategies.registry import (
    ALL_STRATEGIES,
    StrategyMetadata,
    StrategyRegistry,
    get_factor_names,
    get_strategies_by_group,
    get_strategy_display,
    get_strategy_group,
    get_strategy_names,
    get_weights,
    strategy_registry,
)


def __getattr__(name):
    if name in ("compare_all", "StrategyComparisonComponent"):
        from analysis_v2.strategies.comparison import (
            StrategyComparisonComponent,
            compare_all,
        )
        return compare_all if name == "compare_all" else StrategyComparisonComponent
    if name == "BT_PERIODS":
        from analysis_v2.strategies.registry import BT_PERIODS
        return BT_PERIODS
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ALL_STRATEGIES",
    "BT_PERIODS",
    "BaseStrategy",
    "BaseStrategyAdapter",
    "C7Adapter",
    "CombinedStrategyAdapter",
    "DEFAULT_V4_CONFIG",
    "EqualWeightStrategy",
    "FactorProfile",
    "MarketCapWeightStrategy",
    "MeanReversionStrategy",
    "MomentumStrategy",
    "MultiFactorLayeredStrategy",
    "ProfileManager",
    "RegimeAwareStrategy",
    "RegimeTimingStrategy",
    "SignalTimingStrategy",
    "Strategy",
    "StrategyComparisonComponent",
    "StrategyMeta",
    "StrategyMetadata",
    "StrategyRegistry",
    "TopKRankStrategy",
    "V4Config",
    "WeightedCompositeStrategy",
    "compare_all",
    "get_factor_names",
    "get_strategies_by_group",
    "get_strategy_display",
    "get_strategy_group",
    "get_strategy_names",
    "get_weights",
    "profile_to_strategy",
    "strategy_registry",
]
