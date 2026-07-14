"""CombinedStrategy — composite (weekly) + ML (daily) dual-threshold selection.

Combines factor-based scoring with a precomputed ML score panel for
dual-threshold consensus stock selection.  Model inference is NOT done
here (dependency inversion): compute scores in ``analysis_v2.ml.platform``
(``components.strategy.ml_scoring.run_ml_scoring``) and pass them in via
``ml_score_panel``.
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

    # ── ML scoring ──────────────────────────────────────────────────────

    def score_ml(
        self,
        factor_panels: dict[str, pd.DataFrame],
        ml_model: Any | None = None,
        feature_cols: list[str] | None = None,
        close_panel: pd.DataFrame | None = None,
        ml_score_panel: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Score from a precomputed ML score panel; fallback to composite.

        The strategy no longer executes models (dependency inversion):
        model inference lives in ``analysis_v2.ml.platform``.  Compute the
        score panel there (e.g. ``ml_scoring.run_ml_scoring``) and pass it
        via *ml_score_panel* — either a wide (date × symbol) panel or a
        long DataFrame with ``instrument`` / ``ml_score`` columns.

        Returns a DataFrame with instrument, ml_score, score_pct.
        """
        if ml_score_panel is not None:
            result = self._normalize_ml_score_panel(ml_score_panel)
            if not result.empty:
                return result
            logger.warning("ml_score_panel is empty/unusable, falling back")
        elif ml_model is not None:
            logger.warning(
                "score_ml no longer executes models; compute the score panel "
                "via analysis_v2.ml.platform.components.strategy.ml_scoring."
                "run_ml_scoring() and pass ml_score_panel=. "
                "Falling back to composite scoring."
            )
        return self._fallback_ml_score(factor_panels, close_panel)

    @staticmethod
    def _normalize_ml_score_panel(ml_score_panel: pd.DataFrame) -> pd.DataFrame:
        """Normalize a wide or long ML score panel to (instrument, ml_score, score_pct)."""
        if ml_score_panel is None or ml_score_panel.empty:
            return pd.DataFrame()
        if "ml_score" in ml_score_panel.columns:  # long format
            result = _normalize_instrument(ml_score_panel.reset_index())
            if "instrument" not in result.columns:
                return pd.DataFrame()
        else:  # wide format: date × symbol
            long = ml_score_panel.stack().to_frame("ml_score")
            long.index.names = ["date", "instrument"]
            result = long.reset_index()
        if "score_pct" not in result.columns:
            result["score_pct"] = result["ml_score"].rank(pct=True)
        return result[["instrument", "ml_score", "score_pct"]]

    def _fallback_ml_score(
        self,
        factor_panels: dict[str, pd.DataFrame],
        close_panel: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Fallback: use composite ranking as ML score (no model available)."""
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
        ml_model: Any | None = None,
        ml_factor_cols: list[str] | None = None,
        ml_score_panel: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Score composites + ML → combine → return selected stocks.

        Args:
            factor_panels: Factor name → wide panel (date × symbol).
            close_panel: Close prices (date × symbol), optional.
            ml_model: Deprecated — models are no longer executed here;
                pass a precomputed *ml_score_panel* instead.
            ml_factor_cols: Feature column names (only used by upstream scoring).
            ml_score_panel: Precomputed ML score panel (wide date × symbol,
                or long with instrument/ml_score columns).

        Returns:
            DataFrame with selected stocks, scores, ranks, and weights.
            Empty DataFrame if no candidates pass the dual filter.
        """
        # 1. Composite scoring (replaces v2 weekly)
        composite_result = self.score_composite(factor_panels, close_panel)
        if composite_result.empty:
            logger.warning("Composite scoring returned empty, skipping")
            return pd.DataFrame()
        logger.info(
            "Composite scoring passed: %d stocks", len(composite_result)
        )

        # 2. ML scoring (replaces v3 daily)
        ml_result = self.score_ml(
            factor_panels, ml_model, ml_factor_cols, close_panel,
            ml_score_panel=ml_score_panel,
        )
        if ml_result.empty:
            logger.warning("ML scoring returned empty, skipping combine")
            return pd.DataFrame()
        logger.info("ML scoring passed: %d stocks", len(ml_result))

        # 3. Combine
        result = self.combine(composite_result, ml_result)
        return result


# ═════════════════════════════════════════════════════════════════════════
#  Component Wrapper: CombinedStrategyComponent
# ═════════════════════════════════════════════════════════════════════════


class CombinedStrategyComponent(ComponentBase):
    """Combined composite+ML strategy wrapped as a platform Component.

    Reads ``factor_panels`` and ``close_panel`` from Context,
    plus optional ``ml_model`` / ``ml_factor_cols`` metadata.
    """

    meta = ComponentMeta(
        name="combined_strategy",
        category="strategy",
        lifecycle=Lifecycle.PERIPHERY,
        depends_on=(),
        description=(
            "Combined factor (composite) + ML scoring strategy. "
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
        ml_model = ctx.metadata.get("ml_model", None)
        ml_factor_cols = ctx.metadata.get("ml_factor_cols", None)
        ml_score_panel = ctx.metadata.get("ml_score_panel", None)

        if not factor_panels:
            logger.warning("No factor_panels in ctx.metadata, returning empty")
            return pd.DataFrame()

        return self._strategy.run(
            factor_panels=factor_panels,
            close_panel=close_panel,
            ml_model=ml_model,
            ml_factor_cols=ml_factor_cols,
            ml_score_panel=ml_score_panel,
        )


__all__ = [
    "CombinedStrategy",
    "CombinedStrategyComponent",
    "_normalize_instrument",
]
