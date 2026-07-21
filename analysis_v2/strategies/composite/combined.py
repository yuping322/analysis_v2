"""CombinedStrategy — dual-score consensus stock selection (composite only).

Builds two scores from the same factor panels (a weighted composite and a
derived cross-sectional rank), then takes the dual-threshold intersection.
The strategy layer has **zero ML coupling** (ADR-0009): it never imports,
receives, or references ML score panels. The ``combine()`` method is pure
two-score math and is reused by the ml side, which supplies a real model
score as the second frame and hands the resulting weights back to the main
chain as a file (``ml.export_weights``) — no code path connects the two.
"""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

from analysis_v2.strategies.config import (
    DEFAULT_V4_CONFIG,
    V4Config,
)
from analysis_v2.strategies.registry import (
    get_weights,
)
from analysis_v2.factors.cross_section_ops import (
    build_composite,
    safe_rank,
)
from analysis_v2.core.component import (
    ComponentBase,
    ComponentMeta,
    Lifecycle,
)

logger = logging.getLogger(__name__)


def _normalize_instrument(df: pd.DataFrame) -> pd.DataFrame:
    """Unify column name to instrument (some sources use stock_id)."""
    if "instrument" not in df.columns and "stock_id" in df.columns:
        df = df.rename(columns={"stock_id": "instrument"})
    return df


def _factors_to_wide_panel(factor_panels: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Find the most common index across factor panels (for alignment)."""
    if not factor_panels:
        return pd.DataFrame()
    return next(iter(factor_panels.values()))


# ═════════════════════════════════════════════════════════════════════════
#  CombinedStrategy — platform-native version
# ═════════════════════════════════════════════════════════════════════════


class CombinedStrategy:
    """Dual-threshold consensus strategy: factor scores + ML scores.

    Replaces the v2(weekly)+v3(daily) version with platform components.
    The ``combine()`` logic is identical to the original vendored version.

    Usage::

        strategy = CombinedStrategy(weights={"corr_c10_amt20": 1.0})
        result = strategy.run(
            factor_panels=factor_dict,
            close_panel=close_prices,
        )
    """

    def __init__(
        self,
        config: V4Config | None = None,
        weights: dict[str, float] | None = None,
    ):
        self.config = config or DEFAULT_V4_CONFIG
        self._weights = weights

    # ── Factor (composite) scoring ──────────────────────────────────────

    def score_composite(
        self,
        factor_panels: dict[str, pd.DataFrame],
        close_panel: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Build composite score from factor panels.

        Returns a DataFrame with instrument, composite_score, pct_rank.
        """
        weights = self._weights or {"default": 1.0}
        composite = build_composite(factor_panels, weights, close_panel)
        if composite.empty:
            return pd.DataFrame()

        # Pivot to long format: date, instrument, score
        long = composite.stack().to_frame("composite_score")
        long.index.names = ["date", "instrument"]
        long = long.reset_index()

        # Per-date percentile rank
        long["composite_pct_rank"] = (
            long.groupby("date")["composite_score"].rank(pct=True).values
        )
        return long

    # ── Second (derived) score ──────────────────────────────────────────

    def score_secondary(
        self,
        factor_panels: dict[str, pd.DataFrame],
        close_panel: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Second score for the dual-threshold consensus: equal-weighted
        composite rank derived from the same factor panels.

        Returns a DataFrame with instrument, ml_score, score_pct. The column
        name ``ml_score`` is kept only so ``combine()`` stays a generic
        two-score merge — no model is involved here (ADR-0009); the ml side
        substitutes a real model score when it reuses ``combine()``.
        """
        composite = build_composite(
            factor_panels,
            self._weights or {k: 1.0 / len(factor_panels) for k in factor_panels},
            close_panel,
        )
        if composite.empty:
            return pd.DataFrame()

        long = composite.stack().to_frame("ml_score")
        long.index.names = ["date", "instrument"]
        long = long.reset_index()
        long["score_pct"] = (
            long.groupby("date")["ml_score"].rank(pct=True).values
        )
        return long[["instrument", "ml_score", "score_pct"]]

    # ── Combine (dual-threshold) ────────────────────────────────────────

    def combine(
        self,
        composite_df: pd.DataFrame,
        ml_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Dual-threshold filter + combined scoring + stock selection.

        Steps:
          1. Inner join on instrument
          2. Filter: composite_pct_rank >= v2_percentile AND score_pct >= v3_percentile
          3. combined_score = min(composite_pct_rank, score_pct)
          4. Take top_k as final holdings
          5. Assign weights

        This logic is IDENTICAL to the vendored v4/strategy.py.
        """
        if composite_df is None or composite_df.empty:
            logger.warning("composite_df is empty, returning empty result")
            return pd.DataFrame()
        if ml_df is None or ml_df.empty:
            logger.warning("ml_df is empty, returning empty result")
            return pd.DataFrame()
        if "instrument" not in composite_df.columns:
            logger.warning("composite_df missing 'instrument' column, returning empty")
            return pd.DataFrame()
        if "instrument" not in ml_df.columns:
            logger.warning("ml_df missing 'instrument' column, returning empty")
            return pd.DataFrame()
        composite_df = _normalize_instrument(composite_df)
        ml_df = _normalize_instrument(ml_df)

        # Map column names for the merge
        c_df = composite_df.rename(
            columns={
                "composite_pct_rank": "v2_pct_rank",
                "composite_score": "v2_prediction",
            }
        )
        m_df = ml_df.rename(
            columns={"score_pct": "score_pct", "ml_score": "ml_score"}
        )

        merged = c_df.merge(m_df, on="instrument", how="inner")
        if len(merged) == 0:
            logger.warning("No overlapping stocks between composite and ML, returning empty")
            return pd.DataFrame()

        mask = (merged["v2_pct_rank"] >= self.config.v2_percentile) & (
            merged["score_pct"] >= self.config.v3_percentile
        )
        candidates = merged[mask].copy()
        logger.info(
            "Dual-filter: %d → %d stocks (composite≥%.2f + ML≥%.2f)",
            len(merged), len(candidates),
            self.config.v2_percentile, self.config.v3_percentile,
        )
        if len(candidates) == 0:
            logger.warning("No candidates after dual filter!")
            return pd.DataFrame()

        candidates["combined_score"] = candidates[["v2_pct_rank", "score_pct"]].min(axis=1)
        top_n = min(self.config.top_k, len(candidates))
        if top_n <= 0:
            return pd.DataFrame()
        selected = candidates.nlargest(top_n, "combined_score").copy()
        selected["rank"] = range(1, len(selected) + 1)

        if self.config.weighting == "score_weighted":
            total = selected["combined_score"].sum()
            selected["weight"] = selected["combined_score"] / total if total > 0 else 1.0 / len(selected)
        else:
            selected["weight"] = 1.0 / len(selected)

        logger.info(
            "Final selection: %d stocks (weighting=%s)",
            len(selected), self.config.weighting,
        )
        return selected

    # ── Full pipeline ─────────────────────────────────────────────────────

    def run(
        self,
        factor_panels: dict[str, pd.DataFrame],
        close_panel: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Score composite + derived second score → combine → selected stocks.

        Args:
            factor_panels: Factor name → wide panel (date × symbol).
            close_panel: Close prices (date × symbol), optional.

        Returns:
            DataFrame with selected stocks, scores, ranks, and weights.
            Empty DataFrame if no candidates pass the dual filter.
        """
        # 1. Composite scoring (weighted composite rank)
        composite_result = self.score_composite(factor_panels, close_panel)
        if composite_result.empty:
            logger.warning("Composite scoring returned empty, skipping")
            return pd.DataFrame()
        logger.info(
            "Composite scoring passed: %d stocks", len(composite_result)
        )

        # 2. Secondary scoring (equal-weighted derived rank)
        secondary_result = self.score_secondary(factor_panels, close_panel)
        if secondary_result.empty:
            logger.warning("Secondary scoring returned empty, skipping combine")
            return pd.DataFrame()
        logger.info("Secondary scoring passed: %d stocks", len(secondary_result))

        # 3. Combine (dual-threshold consensus)
        result = self.combine(composite_result, secondary_result)
        return result


# ═════════════════════════════════════════════════════════════════════════
#  Component Wrapper: CombinedStrategyComponent
# ═════════════════════════════════════════════════════════════════════════


class CombinedStrategyComponent(ComponentBase):
    """Combined composite dual-score strategy wrapped as a Component.

    Reads ``factor_panels`` and ``close_panel`` from Context. Model-free
    (ADR-0009): the ml-side consensus variant lives in
    ``ml.platform.components.strategy.strategy``.
    """

    meta = ComponentMeta(
        name="combined_strategy",
        category="strategy",
        lifecycle=Lifecycle.PERIPHERY,
        depends_on=(),
        description=(
            "Combined factor composite dual-score strategy. "
            "Dual-threshold consensus stock selection."
        ),
    )

    def __init__(
        self,
        config: V4Config | None = None,
        weights: dict[str, float] | None = None,
    ):
        self._strategy = CombinedStrategy(config=config, weights=weights)

    def __call__(self, ctx: Any) -> pd.DataFrame:
        close_panel = None
        if hasattr(ctx, "panel"):
            try:
                close_panel = ctx.panel("close_panel")
            except KeyError:
                pass

        factor_panels: dict[str, pd.DataFrame] = ctx.metadata.get(
            "factor_panels", {}
        )

        if not factor_panels:
            logger.warning("No factor_panels in ctx.metadata, returning empty")
            return pd.DataFrame()

        return self._strategy.run(
            factor_panels=factor_panels,
            close_panel=close_panel,
        )


__all__ = [
    "CombinedStrategy",
    "CombinedStrategyComponent",
    "_normalize_instrument",
]
