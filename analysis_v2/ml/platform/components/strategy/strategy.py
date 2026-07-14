"""Platform Component wrapper for CombinedStrategy.

The strategy implementation lives in
``analysis_v2.strategies.composite.combined`` (strategies layer, model-free).
This platform-side component preserves the old ctx contract: when
``ctx.metadata['ml_model']`` is set, ML scoring is executed here (via
``ml_scoring.run_ml_scoring``) and the resulting panel is passed to the
strategy — strategies never run models themselves.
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

        return self._strategy.run(
            factor_panels=factor_panels,
            close_panel=close_panel,
            ml_factor_cols=ml_factor_cols,
            ml_score_panel=ml_score_panel,
        )


__all__ = [
    "CombinedStrategy",
    "CombinedStrategyComponent",
    "_normalize_instrument",
]
