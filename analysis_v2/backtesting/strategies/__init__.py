"""Strategies module — pre-built trading strategy templates."""

from __future__ import annotations

from .base import BaseStrategy
from .profiles import FactorProfile, ProfileManager, profile_to_strategy
from .registry import StrategyMetadata, StrategyRegistry
from .templates import (
    EqualWeightStrategy,
    MarketCapWeightStrategy,
    MeanReversionStrategy,
    MomentumStrategy,
    MultiFactorLayeredStrategy,
    RegimeAwareStrategy,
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
strategy_registry.register(SignalTimingStrategy)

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
    "SignalTimingStrategy",
    "StrategyMetadata",
    "StrategyRegistry",
    "TopKRankStrategy",
    "profile_to_strategy",
    "strategy_registry",
]
