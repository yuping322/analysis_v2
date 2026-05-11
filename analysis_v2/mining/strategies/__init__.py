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
