"""Strategies — 策略定义、注册、组合与全面比较。"""

from analysis_v2.strategies.adapters import (
    BaseStrategyAdapter,
    C7Adapter,
    CombinedStrategyAdapter,
)
from analysis_v2.strategies.base import BaseStrategy
from analysis_v2.strategies.build import build_alpha, build_weights, execute, run
from analysis_v2.strategies.context import StrategyContext
from analysis_v2.strategies.config import DEFAULT_V4_CONFIG, StrategyMeta, V4Config
from analysis_v2.strategies.profiles import (
    FactorProfile,
    ProfileManager,
    profile_to_strategy,
)
from analysis_v2.strategies.protocol import Strategy, WeightedCompositeStrategy
from analysis_v2.strategies.spec import (
    AlphaSpec,
    ModelSpec,
    RunSpec,
    SelectionSpec,
    StrategySpec,
    from_meta,
)
from analysis_v2.strategies.registry import (
    ALL_STRATEGIES,
    StrategyRegistry,
    get_factor_names,
    get_strategies_by_group,
    get_strategy_display,
    get_strategy_group,
    get_strategy_names,
    get_weights,
    strategy_registry,
)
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
    if name == "compile_weighted_composite":
        from analysis_v2.strategies.compiler import compile_weighted_composite

        return compile_weighted_composite
    if name in ("DecayConfig", "DecayMonitor"):
        from analysis_v2.strategies.risk.decay_monitor import DecayConfig, DecayMonitor

        return DecayConfig if name == "DecayConfig" else DecayMonitor
    if name in (
        "generate_strategy_oos_certificate",
        "dump_strategy_oos_certificate",
        "StrategyCertificateConfig",
    ):
        from analysis_v2.strategies.risk.strategy_certificate import (
            StrategyCertificateConfig,
            dump_strategy_oos_certificate,
            generate_strategy_oos_certificate,
        )

        return {
            "generate_strategy_oos_certificate": generate_strategy_oos_certificate,
            "dump_strategy_oos_certificate": dump_strategy_oos_certificate,
            "StrategyCertificateConfig": StrategyCertificateConfig,
        }[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AlphaSpec",
    "ModelSpec",
    "RunSpec",
    "SelectionSpec",
    "StrategyContext",
    "StrategySpec",
    "build_alpha",
    "build_weights",
    "execute",
    "from_meta",
    "run",
    "ALL_STRATEGIES",
    "BT_PERIODS",
    "DEFAULT_V4_CONFIG",
    "BaseStrategy",
    "BaseStrategyAdapter",
    "C7Adapter",
    "CombinedStrategyAdapter",
    "DecayConfig",
    "DecayMonitor",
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
    "StrategyCertificateConfig",
    "StrategyComparisonComponent",
    "StrategyMeta",
    "StrategyRegistry",
    "TopKRankStrategy",
    "V4Config",
    "WeightedCompositeStrategy",
    "compare_all",
    "compile_weighted_composite",
    "dump_strategy_oos_certificate",
    "generate_strategy_oos_certificate",
    "get_factor_names",
    "get_strategies_by_group",
    "get_strategy_display",
    "get_strategy_group",
    "get_strategy_names",
    "get_weights",
    "profile_to_strategy",
    "strategy_registry",
]
