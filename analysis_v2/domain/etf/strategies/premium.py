"""ETF premium/discount strategy as a separate ETF strategy family."""

from __future__ import annotations

from collections.abc import Sequence

from ..adapters.features import PremiumDiscountFeature, StandardETFFeatureProvider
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
from ..types import DecisionContext, RankingResult, UniverseSnapshot, UniverseSpec


class PremiumDiscountStrategy(BaseETFStrategy):
    """Buy the most discounted liquid ETFs using lagged NAV observations."""

    name = "etf_premium_discount"
    version = "1.0.0"
    family = "premium"

    def __init__(
        self,
        *,
        instrument_repository: BaseInstrumentRepository,
        market_data_provider: BaseMarketDataProvider,
        execution_planner: BaseExecutionPlanner,
        symbols: Sequence[str],
        top_k: int = 2,
        max_premium: float = -0.025,
        cash_symbol: str = "511880.SH",
    ) -> None:
        super().__init__(
            instrument_repository=instrument_repository,
            market_data_provider=market_data_provider,
            execution_planner=execution_planner,
            feature_provider=StandardETFFeatureProvider(),
        )
        self.symbols = tuple(symbols)
        self.max_premium = float(max_premium)
        spec = UniverseSpec(
            name="premium_discount_pool",
            include_symbols=self.symbols,
            min_listing_days=0,
            min_adv_amount=0.0,
            required_history=3,
            max_abs_premium=None,
            dedup_key="none",
        )
        self._universe = FixedETFUniverse(spec)
        self._eligibility = StandardETFEligibility(spec)
        self._features = [PremiumDiscountFeature()]
        self._gates = [AlwaysOnGate()]
        self._ranker = WeightedFeatureRanker({"premium_discount": 1.0})
        self._selector = TopKSelector(top_k=top_k, max_per_exposure=1)
        self._allocator = EqualWeightAllocator()
        self._risk = GateRiskOverlay(cash_symbol=cash_symbol)
        self._rebalance = PeriodicRebalancePolicy(frequency="daily")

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
        return _DiscountSelector(self.max_premium, self._selector)

    def allocator(self) -> BaseAllocator:
        return self._allocator

    def risk_overlay(self) -> BaseRiskOverlay:
        return self._risk

    def rebalance_policy(self) -> BaseRebalancePolicy:
        return self._rebalance


class _DiscountSelector(BaseSelector):
    """Business-only selector; it intentionally remains local to this strategy."""

    def __init__(self, threshold: float, delegate: TopKSelector) -> None:
        self.threshold = threshold
        self.delegate = delegate

    def select(
        self,
        context: DecisionContext,
        universe: UniverseSnapshot,
        ranking: RankingResult,
    ) -> tuple[str, ...]:
        eligible = ranking.scores.where(ranking.scores <= self.threshold)
        # The business signal is "more negative premium is better".  TopK
        # sorts descending, so invert only the filtered score used for rank.
        selection_scores = -eligible
        filtered = ranking.__class__(
            scores=selection_scores,
            ranks=selection_scores.rank(ascending=False),
            component_contributions=ranking.component_contributions,
            eligible_mask=eligible.notna(),
            diagnostics={**ranking.diagnostics, "premium_threshold": self.threshold},
        )
        return self.delegate.select(context, universe, filtered)


__all__ = ["PremiumDiscountStrategy"]
