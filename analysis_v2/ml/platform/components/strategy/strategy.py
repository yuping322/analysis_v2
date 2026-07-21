"""Platform Component: composite + real-ML dual-threshold consensus.

The strategy scaffolding (composite scoring + the pure two-score ``combine``
math) lives in ``analysis_v2.strategies.composite.combined`` (strategies
layer, ADR-0009 model-free). This ml-side component supplies the *second*
score from an actual model — reusing the strategy's ``combine()`` — so all
ML coupling stays on the ml side. Model inference happens here (via
``ml_scoring.run_ml_scoring``); strategies never run models themselves.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import pandas as pd

from analysis_v2.core.component import (
    ComponentBase,
    ComponentMeta,
    Lifecycle,
)
from analysis_v2.strategies.composite.combined import (
    CombinedStrategy,
    _normalize_instrument,
)

if TYPE_CHECKING:
    from analysis_v2.strategies.config import V4Config

logger = logging.getLogger(__name__)


def _normalize_ml_score_panel(ml_score_panel: pd.DataFrame | None) -> pd.DataFrame:
    """Normalize a wide/long ML score panel to (instrument, ml_score, score_pct).

    Lives on the ml side (ADR-0009): only the ml-side consensus component ever
    handles real model score panels.
    """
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


class CombinedStrategyComponent(ComponentBase):
    """Combined composite+ML strategy wrapped as a platform Component.

    Reads ``factor_panels`` and ``close_panel`` from Context, plus optional
    ``ml_model`` / ``ml_factor_cols`` / ``ml_score_panel`` metadata.  When
    ``ml_model`` is present (and no precomputed panel is given), ML scoring
    runs here in the platform layer.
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

        if ml_score_panel is None and ml_model is not None:
            from analysis_v2.ml.platform.components.strategy.ml_scoring import (
                run_ml_scoring,
            )

            try:
                ml_score_panel = run_ml_scoring(
                    factor_panels,
                    feature_cols=ml_factor_cols,
                    close_panel=close_panel,
                )
            except Exception:  # pragma: no cover - pipeline availability varies
                logger.exception("ML scoring failed, falling back to composite")
                ml_score_panel = None

        # ml-side orchestration: build composite via the (model-free) strategy,
        # supply the model score as the second frame, reuse strategy.combine().
        composite_result = self._strategy.score_composite(factor_panels, close_panel)
        if composite_result.empty:
            logger.warning("Composite scoring returned empty, skipping")
            return pd.DataFrame()

        ml_df = _normalize_ml_score_panel(ml_score_panel)
        if ml_df.empty:
            # no usable model score → fall back to the pure composite strategy
            return self._strategy.run(
                factor_panels=factor_panels, close_panel=close_panel
            )

        return self._strategy.combine(composite_result, ml_df)


__all__ = [
    "CombinedStrategy",
    "CombinedStrategyComponent",
    "_normalize_instrument",
]
