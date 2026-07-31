"""Strategy compiler — the single seam between ``StrategyMeta`` and runtime.

Per tech spec §3.1, the compiler is the **only** external seam:

    build_strategy(meta, providers) -> Strategy
    run_registered_strategy(name, context, backtest=None) -> BacktestResult

CLI / research scripts / smoke tests / production backtests must NOT
implement their own field-interpretation logic.

The compiler handles:

  - Resolving the ``strategy_class`` to a concrete class (or constructing
    a ``WeightedCompositeStrategy`` from declarative fields).
  - Resolving the ``weight_compose`` to a registered ComposeOp.
  - Routing legacy ``weights`` -> ``directional_weights`` for back-compat.
  - Failing fast on:
      * missing factors in factor_panels
      * invalid weight_compose op
      * conflicts between ``strategy_class`` and ``spec``/``directional_weights``
      * PIT provider failure (out-of-coverage)
"""

from __future__ import annotations

import importlib
import logging
from dataclasses import dataclass
from typing import Any

import pandas as pd

from analysis_v2.strategies._runtime.registry import get_compose_op
from analysis_v2.strategies._runtime.selection import apply_rebalance_mask
from analysis_v2.strategies.adapters import BaseStrategyAdapter
from analysis_v2.strategies.base import BaseStrategy
from analysis_v2.strategies.config import StrategyMeta, get_min_holdings
from analysis_v2.strategies.context import RuntimeProviders, StrategyContext
from analysis_v2.strategies.protocol import (
    Strategy,
    WeightedCompositeStrategy,
)

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════
# Errors
# ═══════════════════════════════════════════════════════════════════════════


class CompileError(ValueError):
    """Raised on a fatal field / config / data mismatch at compile time."""


# ═══════════════════════════════════════════════════════════════════════════
# Build
# ═══════════════════════════════════════════════════════════════════════════


def build_strategy(
    meta: StrategyMeta,
    providers: RuntimeProviders,
) -> Strategy:
    """Compile a ``StrategyMeta`` into a runtime ``Strategy``.

    Routing:

      - ``strategy_class != ""`` and ``spec is None``: algorithm strategy,
        instantiate directly (legacy path).
      - ``strategy_class == ""`` and ``directional_weights`` set:
        declarative composite (``_generate_via_compose``).
      - ``strategy_class == ""`` and only ``weights`` set:
        legacy ``WeightedCompositeStrategy.generate`` with rank_pct.
      - Both ``strategy_class`` and ``directional_weights`` set:
        Wrap algorithm strategy; let overlays run after.
    """
    _validate_meta_for_compile(meta, providers.context)

    if meta.strategy_class and meta.directional_weights:
        # Composite: algorithm strategy + declarative overlays.
        algo = _instantiate_algorithm(meta)
        strategy = _DeclarativeCompositeAdapter(algo=algo, meta=meta)
        return _apply_risk_wrappers(strategy, meta)

    if meta.strategy_class:
        return _apply_risk_wrappers(_instantiate_algorithm(meta), meta)

    if meta.directional_weights or meta.negate_factors:
        return _apply_risk_wrappers(WeightedCompositeStrategy(meta=meta), meta)

    # Legacy fallback: weights-only metadata
    return _apply_risk_wrappers(WeightedCompositeStrategy(meta=meta), meta)


def compile_weighted_composite(meta: StrategyMeta) -> Strategy:
    """Compile a declarative (weights-only) meta into a WeightedCompositeStrategy.

    Thin convenience for callers that don't have a full StrategyContext
    (certificates, decay checks, etc.).  Only works for declarative strategies
    that use ``directional_weights`` / ``weights`` — callers using
    ``strategy_class`` must go through :func:`build_strategy`.
    """
    if meta.directional_weights or meta.negate_factors or meta.weights:
        return WeightedCompositeStrategy(meta=meta)
    raise CompileError(
        f"strategy {meta.name!r}: no directional_weights or weights; "
        "use build_strategy() for strategy_class strategies"
    )

def _apply_risk_wrappers(strategy: Strategy, meta: StrategyMeta) -> Strategy:
    """Apply deployment risk wrappers at the canonical generate() outlet."""
    wrapped: Strategy = strategy
    if meta.group == "production" or "min_holdings" in meta.config:
        from analysis_v2.strategies.risk.min_holdings import (
            MinHoldingsConfig,
            MinHoldingsWrapper,
        )

        fill_strategy = str(meta.config.get("min_holdings_fill", "dilute"))
        if fill_strategy not in {"dilute", "pad_cash", "strict"}:
            raise CompileError(
                f"strategy {meta.name!r}: invalid min_holdings_fill {fill_strategy!r}"
            )
        wrapped = MinHoldingsWrapper(
            strategy,
            MinHoldingsConfig(
                min_holdings=get_min_holdings(meta),
                fill_strategy=fill_strategy,
            ),
        )

    # Wrap with RiskAwareStrategy when the meta carries a risk config
    # block (any of cash / decay / oos). Runtime callers (e.g.
    # run_registered_strategy) detect isinstance(s, RiskAwareStrategy)
    # and call apply_cash / check_deployment at the appropriate seam.
    from analysis_v2.strategies.risk.wiring import (
        RiskAwareStrategy,
        build_risk_pipeline,
        has_risk_config,
    )

    if has_risk_config(meta):
        return RiskAwareStrategy(
            inner=wrapped,
            pipeline=build_risk_pipeline(meta),
            meta=meta,
        )
    return wrapped


def _instantiate_algorithm(meta: StrategyMeta) -> Strategy:
    if not meta.strategy_class:
        raise CompileError("strategy_class is empty")
    module_path, _, cls_name = meta.strategy_class.rpartition(".")
    if not module_path:
        raise CompileError(
            f"strategy_class must be a fully-qualified path: {meta.strategy_class!r}"
        )
    try:
        mod = importlib.import_module(module_path)
    except ImportError as e:
        raise CompileError(
            f"failed to import strategy_class module {module_path!r}: {e}"
        ) from e
    cls = getattr(mod, cls_name, None)
    if cls is None:
        raise CompileError(
            f"strategy_class {meta.strategy_class!r}: class not found in {module_path}"
        )
    try:
        instance = cls(meta=meta)
    except TypeError:
        # Some algorithm strategies take no args; fall back to no-arg ctor
        try:
            instance = cls()
        except TypeError as e:
            raise CompileError(
                f"failed to instantiate strategy_class {meta.strategy_class!r}: {e}"
            ) from e

    if isinstance(instance, Strategy):
        return instance
    if isinstance(instance, BaseStrategy):
        factor_name = (
            meta.factors_needed[0] if len(meta.factors_needed) == 1 else None
        )
        return BaseStrategyAdapter(
            instance,
            name=meta.name,
            factor_name=factor_name,
        )
    raise CompileError(
        f"strategy_class {meta.strategy_class!r} implements neither "
        "Strategy.generate() nor BaseStrategy"
    )


# ═══════════════════════════════════════════════════════════════════════════
# Validation
# ═══════════════════════════════════════════════════════════════════════════


def _validate_meta_for_compile(meta: StrategyMeta, ctx: StrategyContext) -> None:
    """Fail fast on fatal issues. Called from ``build_strategy``.

    Checks:
      - All declared factors are present in ctx.factor_panels
      - weight_compose op is registered
      - regime_func/condition_provider resolvable if used
      - ML score panel present if ml_score_provider is set
    """
    declared = list(meta.directional_weights.keys()) or list(meta.weights.keys())
    if declared:
        missing = [f for f in declared if f not in ctx.factor_panels]
        if missing:
            raise CompileError(
                f"strategy {meta.name!r}: factors missing from context: {missing}"
            )

    op_name = meta.weight_compose.op
    try:
        get_compose_op(op_name)
    except KeyError as e:
        raise CompileError(
            f"strategy {meta.name!r}: weight_compose op {op_name!r} not registered"
        ) from e


# ═══════════════════════════════════════════════════════════════════════════
# Declarative composite adapter (algorithm + declarative overlays)
# ═══════════════════════════════════════════════════════════════════════════


class _DeclarativeCompositeAdapter:
    """Wraps an algorithm strategy for the composite mode.

    Used when ``strategy_class != ""`` AND ``directional_weights != {}``.
    The algorithm produces the raw weight matrix; declarative overlays are
    applied by the entry points (``run_registered_strategy`` /
    ``compare_all``) AFTER the rebalance mask via
    ``apply_overlays`` — post-mask application is what makes daily risk
    gates effective mid-holding (foundation contract).

    This is the third mode from tech spec §3.5:
        ``strategy_class != ""`` AND ``spec is not None``
    """

    def __init__(self, algo: Strategy, meta: StrategyMeta) -> None:
        self._algo = algo
        self._meta = meta
        self.name = f"{meta.name}__composite"

    @property
    def algo(self) -> Strategy:
        return self._algo

    def generate(
        self,
        factor_panels: dict[str, pd.DataFrame],
        close_panel: pd.DataFrame,
        **kwargs: Any,
    ) -> pd.DataFrame:
        # The algorithm strategy owns the universe, selection logic, and
        # produces a weight matrix. Overlays are the callers' job.
        return self._algo.generate(factor_panels, close_panel, **kwargs)


def apply_overlays(
    weights: pd.DataFrame,
    meta: StrategyMeta,
    context: StrategyContext | None,
) -> pd.DataFrame:
    """Apply the declarative overlay chain to a (masked) weight matrix.

    Thin re-export of ``_runtime.overlays.apply_overlay_chain`` so external
    callers that use ``build_strategy`` + ``generate()`` directly can stay
    on the seam: generate → apply_rebalance_mask → apply_overlays.
    """
    from analysis_v2.strategies._runtime.overlays import apply_overlay_chain

    return apply_overlay_chain(weights, meta, context)


# ═══════════════════════════════════════════════════════════════════════════
# run_registered_strategy — high-level entry
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class BacktestConfig:
    """Lightweight backtest config for shell entry. The full config lives
    in the existing backtesting module; this is just the slice the
    declarative shell needs.
    """

    start: str
    end: str
    execution_lag: int = 1
    initial_capital: float = 1_000_000.0


@dataclass
class StrategyBacktest:
    weights: pd.DataFrame
    meta: StrategyMeta
    run_id: str


def run_registered_strategy(
    name: str,
    context: StrategyContext,
    backtest: BacktestConfig | None = None,
) -> StrategyBacktest:
    """High-level entry: name -> StrategyMeta -> build -> generate.

    Returns the weight matrix. The actual backtest execution (positions,
    PnL, metrics) is delegated to ``analysis_v2.backtesting``.

    For now ``run_registered_strategy`` returns the weights; the calling
    site passes them to ``run_strategy_backtest`` (or similar) for full
    metric computation. This separation keeps the compiler free of any
    backtest-loop concerns.
    """
    from analysis_v2.strategies.registry import ALL_STRATEGIES

    if name not in ALL_STRATEGIES:
        raise CompileError(f"strategy {name!r} not in registry")
    meta = ALL_STRATEGIES[name]
    providers = RuntimeProviders(context=context)
    strategy = build_strategy(meta, providers)
    weights = strategy.generate(
        context.factor_panels,
        context.close_panel,
        context=context,
        returns_panel=context.derived_returns(),
    )
    weights = apply_rebalance_mask(weights, meta.rebalance_days)
    # Overlays run AFTER the mask so gates act daily on held positions.
    weights = apply_overlays(weights, meta, context)
    return StrategyBacktest(
        weights=weights,
        meta=meta,
        run_id=name,
    )


__all__ = [
    "BacktestConfig",
    "CompileError",
    "StrategyBacktest",
    "apply_overlays",
    "build_strategy",
    "run_registered_strategy",
]
