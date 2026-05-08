"""Strategies module — pre-built trading strategy templates."""
from __future__ import annotations

from .base import BaseStrategy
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
from .registry import StrategyRegistry, StrategyMetadata
from .profiles import FactorProfile, ProfileManager, profile_to_strategy

strategy_registry = StrategyRegistry()

__all__ = [
    "BaseStrategy",
    "EqualWeightStrategy",
    "MarketCapWeightStrategy",
    "MeanReversionStrategy",
    "MomentumStrategy",
    "MultiFactorLayeredStrategy",
    "RegimeAwareStrategy",
    "SignalTimingStrategy",
    "TopKRankStrategy",
    "StrategyRegistry",
    "StrategyMetadata",
    "FactorProfile",
    "ProfileManager",
    "profile_to_strategy",
    "strategy_registry",
]
