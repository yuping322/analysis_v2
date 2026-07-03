"""Strategies module — pre-built trading strategy templates."""

from __future__ import annotations

from .base import BaseStrategy
from .profiles import FactorProfile, ProfileManager, profile_to_strategy
from .registry import StrategyMetadata, StrategyRegistry
from .strategy_a import (
    STRATEGY_A_CONFIGS,
    StrategyA_Base,
)
from .templates import (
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

strategy_registry = StrategyRegistry()
strategy_registry.register(EqualWeightStrategy)
strategy_registry.register(MarketCapWeightStrategy)
strategy_registry.register(MomentumStrategy)
strategy_registry.register(MeanReversionStrategy)
strategy_registry.register(RegimeAwareStrategy)
strategy_registry.register(MultiFactorLayeredStrategy)
strategy_registry.register(TopKRankStrategy)
strategy_registry.register(RegimeTimingStrategy)
strategy_registry.register(SignalTimingStrategy)

# Register all Strategy A family strategies
for _sname in sorted(STRATEGY_A_CONFIGS.keys()):
    _scls = globals().get(_sname)
    if _scls:
        strategy_registry.register(_scls)

__all__ = [
    "BaseStrategy",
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
    "StrategyMetadata",
    "StrategyRegistry",
    "TopKRankStrategy",
    "profile_to_strategy",
    "strategy_registry",
]
