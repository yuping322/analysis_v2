"""BreadthOverlay — gate based on market breadth (advance ratio, etc.).

Usage in StrategyMeta::

    breadth_gate: dict[str, Any] = {
        "metric": "advance_ratio_5d",
        "operator": "<",
        "threshold": 0.25,
        "cash_pct": 0.5,
    }

Registered as ``"breadth"``.
"""

from __future__ import annotations

import pandas as pd

from analysis_v2.strategies._runtime.overlays._config import overlay_config
from analysis_v2.strategies._runtime.registry import register_overlay


@register_overlay("breadth")
class BreadthOverlay:
    """When the configured breadth metric breaches a threshold, scale weights down."""

    def apply(
        self,
        weights: pd.DataFrame,
        meta: object,
        context: object,
    ) -> pd.DataFrame:
        gate = overlay_config(meta, "breadth_gate") or {}
        if not gate:
            return weights
        metric_name = gate.get("metric")
        if not metric_name:
            return weights
        op = gate.get("operator", "<")
        threshold = gate.get("threshold")
        cash_pct = float(gate.get("cash_pct", 1.0))
        if threshold is None:
            return weights

        breadth_panel = getattr(context, "breadth_panels", None) or {}
        series = (
            breadth_panel.get(metric_name) if isinstance(breadth_panel, dict) else None
        )
        if series is None or series.empty:
            return weights

        # Build a date-indexed mask
        aligned = series.reindex(weights.index)
        if op == "<":
            breached = aligned < threshold
        elif op == "<=":
            breached = aligned <= threshold
        elif op == ">":
            breached = aligned > threshold
        elif op == ">=":
            breached = aligned >= threshold
        else:
            return weights

        out = weights.copy()
        out.loc[breached.fillna(False)] = out.loc[breached.fillna(False)].mul(
            1.0 - cash_pct
        )
        return out
