"""Complete momentum ETF strategy classes."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ..adapters.features import (
    CumulativeReturnFeature,
    R2MomentumFeature,
    StandardETFFeatureProvider,
    VolatilityFeature,
)
from ..adapters.portfolio import (
    GateRiskOverlay,
    InverseVolAllocator,
    PeriodicRebalancePolicy,
    StopRiskOverlay,
)
from ..adapters.signals import (
    AlwaysOnGate,
    CorrectedRSRSGate,
    TopKSelector,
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

DEFAULT_MOMENTUM_SYMBOLS = (
    "510300.SH",
    "510500.SH",
    "159915.SZ",
    "512100.SH",
    "512010.SH",
    "512880.SH",
    "518880.SH",
)


class MomentumRotationStrategy(BaseETFStrategy):
    """R² momentum + low-vol ETF rotation with explicit cash handling."""

    name = "etf_momentum_rotation"
    version = "1.0.0"
    family = "rotation"
    benchmark = "000300.SH"

    def __init__(
        self,
        *,
        instrument_repository: BaseInstrumentRepository,
        market_data_provider: BaseMarketDataProvider,
        execution_planner: BaseExecutionPlanner,
        symbols: Sequence[str] = DEFAULT_MOMENTUM_SYMBOLS,
        momentum_window: int = 20,
        top_k: int = 3,
        min_adv_amount: float = 0.0,
        min_listing_days: int = 0,
        rebalance_frequency: str = "weekly",
        cash_symbol: str = "511880.SH",
    ) -> None:
        super().__init__(
            instrument_repository=instrument_repository,
            market_data_provider=market_data_provider,
            execution_planner=execution_planner,
            feature_provider=StandardETFFeatureProvider(),
        )
        self.symbols = tuple(symbols)
        self.momentum_window = int(momentum_window)
        self.top_k = int(top_k)
        self.cash_symbol = cash_symbol
        universe_spec = UniverseSpec(
            name="momentum_rotation_pool",
            include_symbols=self.symbols,
            min_listing_days=min_listing_days,
            min_adv_amount=min_adv_amount,
            required_history=max(momentum_window + 1, 61),
            dedup_key="exposure_key",
        )
        self._universe = FixedETFUniverse(universe_spec)
        self._eligibility = StandardETFEligibility(universe_spec)
        self._features = [
            R2MomentumFeature(window=self.momentum_window),
            VolatilityFeature(window=20),
        ]
        self._gates: list[BaseGate] = [AlwaysOnGate()]
        self._ranker = WeightedFeatureRanker(
            {"etf_r2_momentum": 0.7, "volatility_20": 0.3},
            group_by="sleeve",
        )
        self._selector = TopKSelector(top_k=self.top_k, max_per_exposure=1)
        self._allocator = InverseVolAllocator(lookback=60, max_weight=0.5)
        self._risk = GateRiskOverlay(cash_symbol=cash_symbol)
        self._rebalance = PeriodicRebalancePolicy(
            frequency=rebalance_frequency,
            min_turnover=0.0,
        )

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

    def validate(self) -> list[str]:
        errors = super().validate()
        if self.top_k < 1:
            errors.append("top_k must be >= 1")
        if self.top_k > len(self.symbols):
            errors.append("top_k cannot exceed configured symbol count")
        return errors


class MomentumRSRSStrategy(MomentumRotationStrategy):
    """Momentum rotation with corrected RSRS state gate and stop overlay."""

    name = "etf_momentum_rsrs"
    version = "1.0.0"
    family = "rotation"

    def __init__(
        self,
        *,
        instrument_repository: BaseInstrumentRepository,
        market_data_provider: BaseMarketDataProvider,
        execution_planner: BaseExecutionPlanner,
        symbols: Sequence[str] = DEFAULT_MOMENTUM_SYMBOLS,
        reference: str = "000300.SH",
        momentum_window: int = 20,
        top_k: int = 2,
        rsrs_n: int = 18,
        rsrs_m: int = 600,
        rsrs_buy_threshold: float = 0.7,
        rsrs_sell_threshold: float = -0.7,
        cash_symbol: str = "511880.SH",
        rebalance_frequency: str = "weekly",
    ) -> None:
        super().__init__(
            instrument_repository=instrument_repository,
            market_data_provider=market_data_provider,
            execution_planner=execution_planner,
            symbols=symbols,
            momentum_window=momentum_window,
            top_k=top_k,
            rebalance_frequency=rebalance_frequency,
            cash_symbol=cash_symbol,
        )
        self.reference = reference
        self.rsrs_n = rsrs_n
        self.rsrs_m = rsrs_m
        self._gates: list[BaseGate] = [
            CorrectedRSRSGate(
                reference=reference,
                n=rsrs_n,
                m=rsrs_m,
                buy_threshold=rsrs_buy_threshold,
                sell_threshold=rsrs_sell_threshold,
            )
        ]
        self._risk = StopRiskOverlay(
            cash_symbol=cash_symbol,
            hard_stop_pct=0.08,
            trailing_activation=0.03,
            trailing_distance=0.02,
            portfolio_drawdown_pct=0.10,
        )


class MomentumReturnStrategy(MomentumRotationStrategy):
    """Plain trailing-return rotation baseline."""

    name = "etf_momentum_return"
    version = "1.0.0"

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._features = [
            CumulativeReturnFeature(self.momentum_window),
            VolatilityFeature(window=20),
        ]
        self._ranker = WeightedFeatureRanker(
            {f"return_{self.momentum_window}": 0.7, "volatility_20": 0.3},
            group_by="sleeve",
        )


__all__ = [
    "MomentumRSRSStrategy",
    "MomentumReturnStrategy",
    "MomentumRotationStrategy",
]
