"""Strategy classes — stubs for __init__.py compatibility."""
from __future__ import annotations

class BaseStrategy:
    pass

class EqualWeightStrategy(BaseStrategy):
    pass

class MarketCapWeightStrategy(BaseStrategy):
    pass

class MeanReversionStrategy(BaseStrategy):
    pass

class MomentumStrategy(BaseStrategy):
    pass

class MultiFactorLayeredStrategy(BaseStrategy):
    pass

class RegimeAwareStrategy(BaseStrategy):
    pass

class SignalTimingStrategy(BaseStrategy):
    pass

class TopKRankStrategy(BaseStrategy):
    pass

class StrategyMetadata:
    pass

class StrategyRegistry:
    def register(self, *args, **kwargs):
        pass

strategy_registry = StrategyRegistry()

class FactorProfile:
    pass

class ProfileManager:
    pass

def profile_to_strategy(profile, **kwargs):
    return None
