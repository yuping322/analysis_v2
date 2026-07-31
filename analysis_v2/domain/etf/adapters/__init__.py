"""ETF-only adapters and concrete infrastructure implementations."""

from .features import (
    BBIDistanceFeature,
    CumulativeReturnFeature,
    PremiumDiscountFeature,
    R2MomentumFeature,
    StandardETFFeatureProvider,
    VolatilityFeature,
)
from .instruments import InMemoryInstrumentRepository
from .market_data import InMemoryMarketDataProvider, ParquetETFMarketDataProvider
from .portfolio import (
    EPOAllocator,
    EqualWeightAllocator,
    ETFExecutionPlanner,
    GateRiskOverlay,
    InverseVolAllocator,
    PeriodicRebalancePolicy,
    ScoreWeightAllocator,
    StopRiskOverlay,
)
from .signals import (
    AlwaysOnGate,
    CorrectedRSRSGate,
    LowCorrelationSelector,
    TopKSelector,
    WeightedFeatureRanker,
)
from .universe import (
    FixedETFUniverse,
    LiquidityRepresentativeSelector,
    StandardETFEligibility,
)

__all__ = [
    "AlwaysOnGate",
    "BBIDistanceFeature",
    "CorrectedRSRSGate",
    "CumulativeReturnFeature",
    "EPOAllocator",
    "ETFExecutionPlanner",
    "EqualWeightAllocator",
    "FixedETFUniverse",
    "GateRiskOverlay",
    "InMemoryInstrumentRepository",
    "InMemoryMarketDataProvider",
    "InverseVolAllocator",
    "LiquidityRepresentativeSelector",
    "LowCorrelationSelector",
    "ParquetETFMarketDataProvider",
    "PeriodicRebalancePolicy",
    "PremiumDiscountFeature",
    "R2MomentumFeature",
    "ScoreWeightAllocator",
    "StandardETFEligibility",
    "StandardETFFeatureProvider",
    "StopRiskOverlay",
    "TopKSelector",
    "VolatilityFeature",
    "WeightedFeatureRanker",
]
