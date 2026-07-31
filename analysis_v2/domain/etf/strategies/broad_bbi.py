"""Broad-index BBI ETF strategy."""

from __future__ import annotations

from collections.abc import Sequence

from ..adapters.features import BBIDistanceFeature, StandardETFFeatureProvider
from ..adapters.portfolio import (
    EqualWeightAllocator,
    GateRiskOverlay,
    PeriodicRebalancePolicy,
)
from ..adapters.signals import AlwaysOnGate, TopKSelector, WeightedFeatureRanker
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


class BroadBBIStrategy(BaseETFStrategy):
    """Select the strongest broad/style ETF by price-to-BBI distance."""

    name = "etf_broad_bbi"
    version = "1.0.0"
    family = "rotation"
    benchmark = "000300.SH"

    def __init__(
        self,
        *,
        instrument_repository: BaseInstrumentRepository,
        market_data_provider: BaseMarketDataProvider,
        execution_planner: BaseExecutionPlanner,
        symbols: Sequence[str],
        bbi_windows: tuple[int, int, int, int] = (3, 6, 12, 24),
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
            name="broad_bbi_pool",
            include_symbols=self.symbols,
            min_listing_days=0,
            min_adv_amount=0.0,
            required_history=max(bbi_windows),
            dedup_key="exposure_key",
        )
        self._universe = FixedETFUniverse(spec)
        self._eligibility = StandardETFEligibility(spec)
        self._features = [BBIDistanceFeature(bbi_windows)]
        self._gates = [AlwaysOnGate()]
        self._ranker = WeightedFeatureRanker({"bbi_distance": 1.0}, group_by="broad")
        self._selector = TopKSelector(top_k=1, max_per_exposure=1)
        self._allocator = EqualWeightAllocator()
        self._risk = GateRiskOverlay(cash_symbol=cash_symbol)
        self._rebalance = PeriodicRebalancePolicy(frequency="weekly")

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


__all__ = ["BroadBBIStrategy"]
