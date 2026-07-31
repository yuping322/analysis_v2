"""Inheritance-based extension points and the ETF strategy template.

The classes in this module are deliberately small.  A complete strategy owns
instances of these classes and may inherit/override them for business-specific
behaviour.  Data timing, target-weight semantics and manifest generation stay
in :class:`BaseETFStrategy`.
"""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from .types import (
    DecisionContext,
    ETFInstrument,
    FeatureBundle,
    FeatureSpec,
    GateDecision,
    GateSpec,
    MarketDataBundle,
    MarketDataRequest,
    PortfolioState,
    RankingResult,
    RiskDecision,
    TargetPortfolio,
    TradePlan,
    UniverseSnapshot,
)


class BaseInstrumentRepository(ABC):
    @abstractmethod
    def get(self, symbol: str, as_of: pd.Timestamp) -> ETFInstrument | None:
        """Return the point-in-time record for one symbol."""

    @abstractmethod
    def list(
        self,
        as_of: pd.Timestamp,
        *,
        asset_classes: Sequence[str] | None = None,
        sleeves: Sequence[str] | None = None,
        categories: Sequence[str] | None = None,
    ) -> Sequence[ETFInstrument]:
        """Return records that existed at ``as_of``."""


class BaseMarketDataProvider(ABC):
    @abstractmethod
    def load(
        self,
        context: DecisionContext,
        request: MarketDataRequest,
    ) -> MarketDataBundle:
        """Load data without exposing bars after the decision cutoff."""


class BaseUniverseProvider(ABC):
    def required_fields(self) -> set[str]:
        return set()

    def required_history(self) -> int:
        return 0

    @abstractmethod
    def build(
        self,
        context: DecisionContext,
        *,
        repository: BaseInstrumentRepository,
        market_data: MarketDataBundle | None = None,
    ) -> UniverseSnapshot:
        """Build a point-in-time universe before quality filters."""


class BaseEligibilityProvider(ABC):
    def required_fields(self) -> set[str]:
        return set()

    def required_history(self) -> int:
        return 0

    @abstractmethod
    def apply(
        self,
        context: DecisionContext,
        universe: UniverseSnapshot,
        data: MarketDataBundle,
    ) -> UniverseSnapshot:
        """Apply tradability, liquidity and data-availability filters."""


class BaseInstrumentQualityProvider(ABC):
    def required_fields(self) -> set[str]:
        return set()

    def required_history(self) -> int:
        return 0

    @abstractmethod
    def choose_representatives(
        self,
        context: DecisionContext,
        universe: UniverseSnapshot,
        data: MarketDataBundle,
    ) -> UniverseSnapshot:
        """Choose a tradable ETF for each exposure key."""


class BaseFeature(ABC):
    spec: FeatureSpec

    @abstractmethod
    def required_fields(self) -> set[str]:
        """Return OHLCV/meta fields required by this feature."""

    @abstractmethod
    def required_history(self) -> int:
        """Return the warm-up history in bars."""

    @abstractmethod
    def compute(
        self,
        context: DecisionContext,
        universe: UniverseSnapshot,
        data: MarketDataBundle,
    ) -> pd.DataFrame:
        """Return a date×symbol panel or a latest cross-section."""


class BaseFeatureProvider(ABC):
    @abstractmethod
    def required_fields(self, features: Sequence[BaseFeature]) -> set[str]:
        """Aggregate feature input fields."""

    @abstractmethod
    def required_history(self, features: Sequence[BaseFeature]) -> int:
        """Aggregate feature warm-up history."""

    @abstractmethod
    def compute(
        self,
        context: DecisionContext,
        universe: UniverseSnapshot,
        data: MarketDataBundle,
        features: Sequence[BaseFeature],
    ) -> FeatureBundle:
        """Compute and normalize all features."""


class BaseGate(ABC):
    spec: GateSpec

    def required_symbols(self) -> set[str]:
        return set()

    def required_fields(self) -> set[str]:
        return set()

    def required_history(self) -> int:
        return 0

    @abstractmethod
    def evaluate(
        self,
        context: DecisionContext,
        universe: UniverseSnapshot,
        data: MarketDataBundle,
        features: FeatureBundle,
        state: PortfolioState,
    ) -> GateDecision:
        """Return state and exposure scale; never mutate positions."""


class BaseRanker(ABC):
    @abstractmethod
    def rank(
        self,
        context: DecisionContext,
        universe: UniverseSnapshot,
        features: FeatureBundle,
        gates: Sequence[GateDecision],
    ) -> RankingResult:
        """Return scores, ranks and component-level diagnostics."""


class BaseSelector(ABC):
    def required_fields(self) -> set[str]:
        return set()

    def required_history(self) -> int:
        return 0

    @abstractmethod
    def select(
        self,
        context: DecisionContext,
        universe: UniverseSnapshot,
        ranking: RankingResult,
    ) -> tuple[str, ...]:
        """Select symbols from a ranking."""


class BaseAllocator(ABC):
    def required_fields(self) -> set[str]:
        return set()

    def required_history(self) -> int:
        return 0

    @abstractmethod
    def allocate(
        self,
        context: DecisionContext,
        selected: Sequence[str],
        ranking: RankingResult,
        data: MarketDataBundle,
        state: PortfolioState,
    ) -> pd.Series:
        """Return non-negative proposed target weights."""


class BaseRiskOverlay(ABC):
    def required_symbols(self) -> set[str]:
        return set()

    def required_fields(self) -> set[str]:
        return set()

    def required_history(self) -> int:
        return 0

    @abstractmethod
    def apply(
        self,
        context: DecisionContext,
        proposed_weights: pd.Series,
        universe: UniverseSnapshot,
        data: MarketDataBundle,
        gates: Sequence[GateDecision],
        state: PortfolioState,
    ) -> RiskDecision:
        """Return the actual risk-adjusted target weights."""


class BaseRebalancePolicy(ABC):
    @abstractmethod
    def evaluate(
        self,
        context: DecisionContext,
        current_weights: pd.Series,
        target_weights: pd.Series,
        ranking: RankingResult,
        state: PortfolioState,
    ) -> tuple[bool, tuple[str, ...]]:
        """Return whether a trade should be planned and why."""


class BaseExecutionPlanner(ABC):
    def required_fields(self) -> set[str]:
        return set()

    def required_history(self) -> int:
        return 0

    @abstractmethod
    def plan(
        self,
        context: DecisionContext,
        target: TargetPortfolio,
        state: PortfolioState,
        data: MarketDataBundle,
    ) -> TradePlan:
        """Convert target weights to orders using ETF execution rules."""


class BaseETFStrategy(ABC):
    """Template-method base for complete, inheritance-based ETF strategies."""

    name: str = ""
    version: str = "1.0.0"
    family: str = "rotation"
    benchmark: str | None = None

    def __init__(
        self,
        *,
        instrument_repository: BaseInstrumentRepository,
        market_data_provider: BaseMarketDataProvider,
        execution_planner: BaseExecutionPlanner,
        feature_provider: BaseFeatureProvider,
    ) -> None:
        self.instrument_repository = instrument_repository
        self.market_data_provider = market_data_provider
        self.execution_planner = execution_planner
        self.feature_provider = feature_provider

    @abstractmethod
    def universe_provider(self) -> BaseUniverseProvider: ...

    @abstractmethod
    def eligibility_provider(self) -> BaseEligibilityProvider: ...

    def instrument_quality_provider(self) -> BaseInstrumentQualityProvider | None:
        """Optional post-load representative selector for ETF clones."""
        return None

    @abstractmethod
    def features(self) -> Sequence[BaseFeature]: ...

    @abstractmethod
    def gates(self) -> Sequence[BaseGate]: ...

    @abstractmethod
    def ranker(self) -> BaseRanker: ...

    @abstractmethod
    def selector(self) -> BaseSelector: ...

    @abstractmethod
    def allocator(self) -> BaseAllocator: ...

    @abstractmethod
    def risk_overlay(self) -> BaseRiskOverlay: ...

    @abstractmethod
    def rebalance_policy(self) -> BaseRebalancePolicy: ...

    def required_data(
        self,
        context: DecisionContext,
        universe: UniverseSnapshot,
    ) -> MarketDataRequest:
        """Build a conservative request from all owned components."""
        fields: set[str] = {"close"}
        history = max(1, int(self.universe_provider().required_history()))
        symbols = set(
            universe.eligible_symbols or [i.symbol for i in universe.instruments]
        )
        fields.update(self.feature_provider.required_fields(self.features()))
        history = max(history, self.feature_provider.required_history(self.features()))
        quality = self.instrument_quality_provider()
        components: Sequence[Any] = (
            *self.features(),
            *self.gates(),
            self.allocator(),
            self.risk_overlay(),
            self.universe_provider(),
            self.eligibility_provider(),
            self.selector(),
            self.execution_planner,
            *((quality,) if quality is not None else ()),
        )
        for component in components:
            required_fields: set[str] = getattr(
                component, "required_fields", lambda: set()
            )()
            fields.update(required_fields)
            history = max(
                history, int(getattr(component, "required_history", lambda: 0)())
            )
            symbols.update(getattr(component, "required_symbols", lambda: set())())
        end = pd.Timestamp(context.as_of)
        start = end - pd.tseries.offsets.BDay(max(history, 1))
        return MarketDataRequest(
            symbols=tuple(sorted(symbols)),
            fields=tuple(sorted(fields)),
            start=start,
            end=end,
            frequency=context.frequency,
            include_partial_bar=False,
            fill_policy="strict",
        )

    def decide(
        self,
        context: DecisionContext,
        state: PortfolioState,
    ) -> TargetPortfolio:
        """Run the stable lifecycle and return complete target weights."""
        universe = self.universe_provider().build(
            context,
            repository=self.instrument_repository,
        )
        request = self.required_data(context, universe)
        data = self.market_data_provider.load(context, request)
        quality = self.instrument_quality_provider()
        if quality is not None:
            universe = quality.choose_representatives(context, universe, data)
        universe = self.eligibility_provider().apply(context, universe, data)
        feature_bundle = self.feature_provider.compute(
            context, universe, data, self.features()
        )
        gate_decisions = [
            gate.evaluate(context, universe, data, feature_bundle, state)
            for gate in self.gates()
        ]
        ranking = self.ranker().rank(context, universe, feature_bundle, gate_decisions)
        selected = self.selector().select(context, universe, ranking)
        proposed = self.allocator().allocate(context, selected, ranking, data, state)
        risk = self.risk_overlay().apply(
            context, proposed, universe, data, gate_decisions, state
        )
        should_rebalance, reasons = self.rebalance_policy().evaluate(
            context, state.current_weights, risk.target_weights, ranking, state
        )
        weights = risk.target_weights if should_rebalance else state.current_weights
        weights = _normalize_target_weights(weights)
        cash_weight = max(0.0, 1.0 - float(weights.sum()))
        diagnostics = {
            "universe": universe.metadata,
            "exclusions": universe.exclusions.to_dict("records"),
            "selected": list(selected),
            "gate_states": [decision.state.value for decision in gate_decisions],
            "gate_reasons": [
                list(decision.reason_codes) for decision in gate_decisions
            ],
            "rebalance": should_rebalance,
            "rebalance_reasons": list(reasons),
            "risk_blocked": list(risk.blocked_symbols),
        }
        return TargetPortfolio(
            effective_at=context.execution_time,
            weights=weights,
            cash_weight=cash_weight,
            source_scores=ranking.scores,
            decision_hash=_decision_hash(self, context, weights, diagnostics),
            diagnostics=diagnostics,
        )

    def validate(self) -> list[str]:
        """Validate common strategy invariants; subclasses may append errors."""
        errors: list[str] = []
        if not self.name:
            errors.append("strategy name is empty")
        if not self.features():
            errors.append("strategy has no features")
        if not self.gates():
            errors.append("strategy has no gates; use an explicit no-op gate")
        return errors

    def to_manifest(self) -> dict[str, Any]:
        """Return a JSON-safe description for remote execution."""
        return {
            "strategy_class": (
                f"{self.__class__.__module__}.{self.__class__.__qualname__}"
            ),
            "name": self.name,
            "version": self.version,
            "family": self.family,
            "benchmark": self.benchmark,
            "components": {
                "universe": _class_name(self.universe_provider()),
                "eligibility": _class_name(self.eligibility_provider()),
                "quality": (
                    _class_name(quality)
                    if (quality := self.instrument_quality_provider()) is not None
                    else None
                ),
                "features": [_class_name(item) for item in self.features()],
                "gates": [_class_name(item) for item in self.gates()],
                "ranker": _class_name(self.ranker()),
                "selector": _class_name(self.selector()),
                "allocator": _class_name(self.allocator()),
                "risk": _class_name(self.risk_overlay()),
                "rebalance": _class_name(self.rebalance_policy()),
                "execution": _class_name(self.execution_planner),
            },
            "validation_errors": self.validate(),
        }


def _class_name(value: Any) -> str:
    return f"{value.__class__.__module__}.{value.__class__.__qualname__}"


def _normalize_target_weights(weights: pd.Series) -> pd.Series:
    result = weights.astype(float).replace([float("inf"), -float("inf")], pd.NA)
    result = result.fillna(0.0).clip(lower=0.0)
    total = float(result.sum())
    if total > 1.0 + 1e-9:
        result = result / total
    return result


def _decision_hash(
    strategy: BaseETFStrategy,
    context: DecisionContext,
    weights: pd.Series,
    diagnostics: Mapping[str, Any],
) -> str:
    payload = {
        "strategy": strategy.name,
        "version": strategy.version,
        "as_of": str(context.as_of),
        "execution_time": str(context.execution_time),
        "weights": {str(k): round(float(v), 12) for k, v in weights.items()},
        "diagnostics": diagnostics,
    }
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


__all__ = [
    "BaseAllocator",
    "BaseETFStrategy",
    "BaseEligibilityProvider",
    "BaseExecutionPlanner",
    "BaseFeature",
    "BaseFeatureProvider",
    "BaseGate",
    "BaseInstrumentQualityProvider",
    "BaseInstrumentRepository",
    "BaseMarketDataProvider",
    "BaseRanker",
    "BaseRebalancePolicy",
    "BaseRiskOverlay",
    "BaseSelector",
    "BaseUniverseProvider",
]
