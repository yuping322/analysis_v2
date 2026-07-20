"""NearLimitUpOverlay — filter out symbols near the daily limit-up.

Usage in StrategyMeta::

    near_limit_up_filter: float = 0.02  # drop symbols within 2% of limit-up

Requires near-limit-up panel; optional in ``context.market_panels``.
"""

from __future__ import annotations

import pandas as pd

from analysis_v2.strategies._runtime.overlays._config import overlay_config
from analysis_v2.strategies._runtime.registry import register_overlay


@register_overlay("near_limit_up")
class NearLimitUpOverlay:
    """Zero weights for symbols whose intraday return exceeds ``1 - threshold``."""

    def apply(
        self,
        weights: pd.DataFrame,
        meta: object,
        context: object,
    ) -> pd.DataFrame:
        threshold = float(overlay_config(meta, "near_limit_up_filter") or 0.0)
        if threshold <= 0.0:
            return weights
        market_panels = getattr(context, "market_panels", None) or {}
        panel = (
            market_panels.get("near_limit_up")
            if isinstance(market_panels, dict)
            else None
        )
        if panel is None:
            return weights
        aligned = panel.reindex(index=weights.index, columns=weights.columns)
        mask = aligned >= (1.0 - threshold)
        out = weights.copy()
        out[mask.fillna(False)] = 0.0
        return out
