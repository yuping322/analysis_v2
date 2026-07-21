"""IndustryCapOverlay — cap per-industry weight concentration.

Usage in StrategyMeta::

    industry_cap_pct: float = 0.30  # max 30% in any one industry
    industry_provider: str = "sw_l1"  # shenwan level-1

Requires as-of industry provider (M5 prerequisite).
"""

from __future__ import annotations

import logging

import pandas as pd

from analysis_v2.strategies._runtime.overlays._config import overlay_config
from analysis_v2.strategies._runtime.registry import register_overlay

logger = logging.getLogger(__name__)


@register_overlay("industry_cap")
class IndustryCapOverlay:
    """Cap per-industry weight to ``meta.industry_cap_pct``.

    Deferred until M5 lands the as-of industry provider; no-op if not present.
    """

    def apply(
        self,
        weights: pd.DataFrame,
        meta: object,
        context: object,
    ) -> pd.DataFrame:
        cap = float(overlay_config(meta, "industry_cap_pct") or 0.0)
        if cap <= 0.0:
            return weights
        provider = getattr(context, "industry_provider", None)
        if provider is None:
            logger.warning(
                "IndustryCapOverlay invoked without industry_provider; "
                "no-op (M5 not landed yet)"
            )
            return weights
        return weights  # full implementation deferred to M5
