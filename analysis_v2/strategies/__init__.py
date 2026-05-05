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
from analysis_v2.strategies.registry import StrategyRegistry, StrategyMetadata
from analysis_v2.strategies.search import SearchConfig, SearchResult, random_search, forward_selection, enumerate_templates
from analysis_v2.strategies.profiles import FactorProfile, ProfileManager, profile_to_strategy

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
    "SearchConfig",
    "SearchResult",
    "random_search",
    "forward_selection",
    "enumerate_templates",
    "FactorProfile",
    "ProfileManager",
    "profile_to_strategy",
]
