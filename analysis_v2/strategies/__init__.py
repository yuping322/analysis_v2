"""Strategies module — pre-built trading strategy templates."""
from analysis_v2.strategies.base import BaseStrategy
from analysis_v2.strategies.templates import (
    EqualWeightStrategy,
    MarketCapWeightStrategy,
    MeanReversionStrategy,
    MomentumStrategy,
    MultiFactorLayeredStrategy,
    RegimeAwareStrategy,
    SignalTimingStrategy,
    TopKRankStrategy,
)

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
]
