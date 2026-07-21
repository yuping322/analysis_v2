"""ML scoring adapter — runs MLPipeline to produce a model score frame.

The ml-side consensus component (``strategy.CombinedStrategyComponent``)
calls this to obtain the second score, then reuses the strategies-layer
``CombinedStrategy.combine()`` (pure two-score math). Strategies never run
models and never receive score panels (ADR-0009).
"""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)


class _PanelContext:
    """Minimal Context-like object for MLPipeline scoring."""

    def __init__(
        self,
        panels: dict[str, pd.DataFrame],
        close: pd.DataFrame | None = None,
    ):
        self._panels: dict[str, pd.DataFrame] = {}
        self._metadata: dict[str, Any] = {}

        for name, panel in panels.items():
            if isinstance(panel, pd.DataFrame):
                self._panels[name] = panel

        if close is not None:
            self._panels["market_data"] = close

    def panel(self, name: str) -> pd.DataFrame:
        if name in self._panels:
            return self._panels[name]
        raise KeyError(f"Panel '{name}' not found in context")

    def has_panel(self, name: str) -> bool:
        return name in self._panels

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata


def run_ml_scoring(
    factor_panels: dict[str, pd.DataFrame],
    feature_cols: list[str] | None = None,
    close_panel: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Run MLPipeline scoring over factor panels.

    Returns a long DataFrame with ``instrument`` / ``ml_score`` /
    ``score_pct`` columns, consumed by the ml-side consensus component as the
    second score into ``CombinedStrategy.combine()``.
    Empty DataFrame when the pipeline yields nothing usable.
    """
    from analysis_v2.ml.platform.ml.model_pipeline import MLPipeline

    pipeline = MLPipeline(
        task="score",
        feature_cols=feature_cols or list(factor_panels.keys()),
    )
    ctx = _PanelContext(panels=factor_panels, close=close_panel)
    result = pipeline(ctx)
    if result.empty or "ml_score" not in result.columns:
        return pd.DataFrame()
    result = result.reset_index()
    if "instrument" not in result.columns and "stock_id" in result.columns:
        result = result.rename(columns={"stock_id": "instrument"})
    if "instrument" not in result.columns:
        return pd.DataFrame()
    if "score_pct" not in result.columns:
        result["score_pct"] = result["ml_score"].rank(pct=True)
    return result[["instrument", "ml_score", "score_pct"]]


__all__ = ["run_ml_scoring"]
