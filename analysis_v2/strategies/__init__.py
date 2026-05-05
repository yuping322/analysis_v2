"""Strategies module — pre-built trading strategy templates."""
from analysis_v2.strategies.base import BaseStrategy
from analysis_v2.strategies.templates import (
    EqualWeightStrategy,
    MarketCapWeightStrategy,
    MomentumStrategy,
    MeanReversionStrategy,
)

__all__ = [
    "BaseStrategy",
    "EqualWeightStrategy",
    "MarketCapWeightStrategy",
    "MomentumStrategy",
    "MeanReversionStrategy",
]
