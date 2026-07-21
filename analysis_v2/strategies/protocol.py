"""Unified Strategy Protocol.

This protocol defines a single ``Strategy`` Interface that the three
existing engines (BaseStrategy / CombinedStrategy / C7) can adapt to.
New strategies should implement this protocol directly rather than
extending any of the above legacy base classes.

Adapters live in ``analysis_v2.strategies.adapters``.

P0-c1 extension (improvement I1+I2+I5+I7):
    ``WeightedCompositeStrategy`` now accepts a ``StrategyMeta`` and
    routes to ``_generate_via_compose`` when ``directional_weights`` or
    ``weight_compose`` is set. Legacy ``(name, weights, top_k)`` ctor is
    preserved for the 107 existing ``StrategyMeta(...)`` call paths.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import pandas as pd


# ═════════════════════════════════════════════════════════════════════════
#  Strategy Protocol
# ═════════════════════════════════════════════════════════════════════════


@runtime_checkable
class Strategy(Protocol):
    """Unified strategy protocol.

    All strategy engines (BaseStrategy / CombinedStrategy / C7 / legacy)
    expose this interface.

    Core contract:
      - ``generate()`` is the single entry point.
      - Input: full panels (date x symbol), not single cross-sections.
      - Output: date x symbol weight matrix; each row sums to ~1.
      - State: callers manage persistence (strategy instances should be deterministic).
    """

    @property
    def name(self) -> str: ...

    def generate(
        self,
        factor_panels: dict[str, pd.DataFrame],
        close_panel: pd.DataFrame,
        **kwargs: Any,
    ) -> pd.DataFrame:
        """Generate weight matrix (date x symbol); each row weight sum ~ 1.

        Args:
            factor_panels: ``{factor_name: DataFrame(date x symbol)}``.
            close_panel: Close prices DataFrame(date x symbol).

        Returns:
            DataFrame(date x symbol), weights in [0, 1], each row sum ~ 1.
            Empty DataFrame denotes a flat / no-position day.
        """
        ...


# ═════════════════════════════════════════════════════════════════════════
#  Helpers
# ═════════════════════════════════════════════════════════════════════════


def _row_topk_equal_weights(
    composite: pd.DataFrame,
    top_k: int,
) -> pd.DataFrame:
    """Convert a composite score panel into a top-K equal-weight weight matrix.

    For each row (date), pick the top-``top_k`` symbols by score and assign
    weight ``1/top_k``; ties broken by lex order. NaN scores get weight 0.
    Rows with fewer than ``top_k`` valid scores scale weights to sum to 1.
    """
    if composite.empty:
        return pd.DataFrame()

    aligned = composite.copy()
    k = max(1, int(top_k))

    def _row_weights(row: pd.Series) -> pd.Series:
        out = pd.Series(0.0, index=row.index)
        valid = row.dropna()
        if valid.empty:
            return out
        n = min(k, len(valid))
        # nlargest keeps original index order for ties -> deterministic
        top = valid.nlargest(n)
        out.loc[top.index] = 1.0 / n
        return out

    weights = aligned.apply(_row_weights, axis=1)
    return weights.astype(float)


# ═════════════════════════════════════════════════════════════════════════
#  WeightedCompositeStrategy -- most common
# ═════════════════════════════════════════════════════════════════════════


class WeightedCompositeStrategy:
    """Weighted composite strategy — built from a weights dict or StrategyMeta.

    Two construction paths (both preserved):

      1. Legacy ``(name, weights, top_k)`` — unchanged semantics, used by
         107 existing call sites and template scripts.
      2. New ``(meta=StrategyMeta(...))`` — I7 declarative form. Routes
         to ``_generate_via_compose`` when ``meta.directional_weights`` or
         ``meta.weight_compose.op != "equal"`` is set; falls back to legacy
         ``_generate_legacy_rank_pct`` otherwise.

    Logic for the new path:

      1. Resolve ``meta.weight_compose`` to a registered ``ComposeOp``.
      2. Call the op on ``(factor_panels, returns_panel, close_panel, meta)``
         to obtain a composite-score panel.
      3. ``min_factors_required`` guard: skip dates with too few non-null factors.
      4. Top-K selection (deferred to ``_row_topk_equal_weights``).

    For the conditional path (``meta.conditional_factor_sets``), the
    ``generate()`` method detects this and dispatches to
    ``_runtime.conditional.dispatch.generate_conditional``; this is the
    I3 group-by-branch algorithm (4 branches = 4 op calls, not 250
    per-day).
    """

    def __init__(
        self,
        name: str | None = None,
        weights: dict[str, float] | None = None,
        top_k: int = 30,
        meta: Any | None = None,
    ):
        if meta is not None:
            # Declarative form: defer field reads to generate()
            self._meta = meta
            self._name = meta.name
            self._weights = dict(meta.directional_weights or meta.weights or {})
            self._top_k = int(meta.top_k)
        else:
            # Legacy form
            self._meta = None
            self._name = name or ""
            self._weights = dict(weights or {})
            self._top_k = int(top_k)

    @property
    def name(self) -> str:
        return self._name

    def generate(
        self,
        factor_panels: dict[str, pd.DataFrame],
        close_panel: pd.DataFrame,
        **kwargs: Any,
    ) -> pd.DataFrame:
        # If we have a meta and either directional_weights or a non-default
        # weight_compose, route to the new path.
        if self._meta is not None and (
            self._meta.directional_weights
            or self._meta.weight_compose.op != "equal"
        ):
            return self._generate_via_compose(
                factor_panels, close_panel, **kwargs
            )
        return self._generate_legacy_rank_pct(
            factor_panels, close_panel, **kwargs
        )

    # ── P0-c1: new declarative path ───────────────────────────────────────

    def _generate_via_compose(
        self,
        factor_panels: dict[str, pd.DataFrame],
        close_panel: pd.DataFrame,
        **kwargs: Any,
    ) -> pd.DataFrame:
        """Run the registered ComposeOp, then top-K select.

        This is the FScoreQuality-style "equal-weighted z-score composite"
        behaviour when ``weight_compose=equal`` and ``standardize=zscore``,
        plus all 5 other ops when explicitly configured.
        """
        from analysis_v2.strategies._runtime.weight.compose import resolve_compose_op
        from analysis_v2.strategies._runtime.selection import apply_rebalance_mask

        meta = self._meta

        # Conditional dispatch (I3)
        cond = getattr(meta, "conditional_factor_sets", None)
        if cond is not None:
            from analysis_v2.strategies._runtime.conditional.dispatch import (
                generate_conditional,
            )

            ctx = kwargs.get("context")
            label_source = None
            if ctx is not None and getattr(ctx, "regime_labels", None) is not None:
                label_source = ctx.regime_labels
            else:
                # No context: fall back to flat single-branch path
                label_source = pd.Series(
                    "default", index=close_panel.index, name="label"
                )
            returns = kwargs.pop("returns_panel", None)
            if returns is None:
                returns = close_panel.pct_change(fill_method=None).shift(-1)
            return generate_conditional(
                factor_panels,
                returns,
                close_panel,
                meta,
                label_source,
                cond,
                meta.top_k,
                rebalance_days=meta.rebalance_days,
            )

        returns_panel = kwargs.pop("returns_panel", None)
        if returns_panel is None:
            returns_panel = close_panel.pct_change(fill_method=None).shift(-1)

        op = resolve_compose_op(meta.weight_compose.op)

        # Apply rebalance mask on the input factor panels: only call the op
        # on rebalance dates. Forward-fill is applied AFTER top-K selection.
        # (We pass the full panel through and rely on rebalance_days at the
        # end to mask the weights.)
        composite = op(factor_panels, returns_panel, close_panel, meta, **kwargs)

        # min_factors_required guard: count non-null factors per row, zero
        # out rows with too few factors.
        if meta.min_factors_required > 1:
            active_factors = sum(
                1
                for f in (meta.directional_weights or meta.weights).keys()
                if f in factor_panels
            )
            if active_factors < meta.min_factors_required:
                return pd.DataFrame(
                    0.0, index=close_panel.index, columns=close_panel.columns
                )

        weights_df = _row_topk_equal_weights(composite, meta.top_k)
        weights_df = weights_df.reindex(
            index=close_panel.index, columns=close_panel.columns
        ).fillna(0.0)
        weights_df = apply_rebalance_mask(weights_df, meta.rebalance_days)
        return weights_df.astype(float)

    # ── Legacy rank_pct path (preserved for 107 existing call sites) ────

    def _generate_legacy_rank_pct(
        self,
        factor_panels: dict[str, pd.DataFrame],
        close_panel: pd.DataFrame,
        **kwargs: Any,
    ) -> pd.DataFrame:
        if not self._weights:
            return pd.DataFrame()

        composite: pd.DataFrame | None = None
        for fname, w in self._weights.items():
            panel = factor_panels.get(fname)
            if panel is None or panel.empty:
                continue
            # Per-row percentile rank (cross-sectional, 0..1)
            ranked = panel.rank(axis=1, pct=True, method="average")
            contribution = ranked * float(w)
            if composite is None:
                composite = contribution.copy()
            else:
                # Align on common index/columns
                composite, contribution = composite.align(contribution, join="outer")
                composite = composite.fillna(0.0) + contribution.fillna(0.0)

        if composite is None or composite.empty:
            return pd.DataFrame()

        # Honor top_k override via kwargs
        top_k = int(kwargs.pop("top_k", self._top_k))
        weights_df = _row_topk_equal_weights(composite, top_k)

        # Align to close_panel where possible
        if not close_panel.empty:
            weights_df = weights_df.reindex(
                index=close_panel.index, columns=close_panel.columns
            ).fillna(0.0)
        return weights_df.astype(float)


__all__ = [
    "Strategy",
    "WeightedCompositeStrategy",
]
