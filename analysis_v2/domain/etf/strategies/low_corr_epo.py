"""Low-correlation ETF selection with EPO allocation."""

from __future__ import annotations

from collections.abc import Sequence

from ..adapters.features import (
    R2MomentumFeature,
    StandardETFFeatureProvider,
    VolatilityFeature,
)
from ..adapters.portfolio import EPOAllocator, GateRiskOverlay, PeriodicRebalancePolicy
from ..adapters.signals import (
    AlwaysOnGate,
    LowCorrelationSelector,
    WeightedFeatureRanker,
)
from ..adapters.universe import FixedETFUniverse, StandardETFEligibility
from ..base import (
    BaseAllocator,
    BaseEligibilityProvider,
    BaseETFStrategy,
    BaseExecutionPlanner,
    BaseFeature,
    BaseGate,
    BaseInstrumentRepository,
    BaseMarketDataProvider,
    BaseRanker,
    BaseRebalancePolicy,
    BaseRiskOverlay,
    BaseSelector,
    BaseUniverseProvider,
)
from ..types import UniverseSpec


class LowCorrelationEPOStrategy(BaseETFStrategy):
    """Select momentum leaders while enforcing a correlation ceiling, then EPO."""

    name = "etf_low_corr_epo"
    version = "1.0.0"
    family = "allocation"

    def __init__(
        self,
        *,
        instrument_repository: BaseInstrumentRepository,
        market_data_provider: BaseMarketDataProvider,
        execution_planner: BaseExecutionPlanner,
        symbols: Sequence[str],
        top_k: int = 3,
        correlation_lookback: int = 120,
        correlation_cap: float = 0.85,
        cash_symbol: str = "511880.SH",
    ) -> None:
        super().__init__(
            instrument_repository=instrument_repository,
            market_data_provider=market_data_provider,
            execution_planner=execution_planner,
            feature_provider=StandardETFFeatureProvider(),
        )
        self.symbols = tuple(symbols)
        spec = UniverseSpec(
            name="low_corr_epo_pool",
            include_symbols=self.symbols,
            min_listing_days=0,
            min_adv_amount=0.0,
            required_history=correlation_lookback + 1,
            dedup_key="exposure_key",
        )
        self._universe = FixedETFUniverse(spec)
        self._eligibility = StandardETFEligibility(spec)
        self._features = [R2MomentumFeature(34), VolatilityFeature(20)]
        self._gates = [AlwaysOnGate()]
        self._ranker = WeightedFeatureRanker({"etf_r2_momentum": 1.0}, group_by="all")
        self._selector = LowCorrelationSelector(
            market_data_provider=market_data_provider,
            top_k=top_k,
            lookback=correlation_lookback,
            correlation_cap=correlation_cap,
        )
        self._allocator = EPOAllocator(
            lookback=correlation_lookback,
            risk_aversion=10.0,
            shrinkage=0.2,
            max_weight=0.6,
        )
        self._risk = GateRiskOverlay(cash_symbol=cash_symbol)
        self._rebalance = PeriodicRebalancePolicy(frequency="monthly")

    def universe_provider(self) -> BaseUniverseProvider:
        return self._universe

    def eligibility_provider(self) -> BaseEligibilityProvider:
        return self._eligibility

    def features(self) -> Sequence[BaseFeature]:
        return self._features

    def gates(self) -> Sequence[BaseGate]:
        return self._gates

    def ranker(self) -> BaseRanker:
        return self._ranker

    def selector(self) -> BaseSelector:
        return self._selector

    def allocator(self) -> BaseAllocator:
        return self._allocator

    def risk_overlay(self) -> BaseRiskOverlay:
        return self._risk

    def rebalance_policy(self) -> BaseRebalancePolicy:
        return self._rebalance


__all__ = ["LowCorrelationEPOStrategy"]
