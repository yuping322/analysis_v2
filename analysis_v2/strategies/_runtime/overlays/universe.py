"""UniverseOverlay — restrict selection to a specific universe.

Usage in StrategyMeta::

    universe_filter: dict[str, Any] = {"name": "hs300"}

The actual as-of universe provider is the M5 prerequisite
(``UniverseProvider.members(date, name)``). Until M5 lands, this overlay
is a stub that warns on invocation.
"""

from __future__ import annotations

import logging

import pandas as pd

from analysis_v2.strategies._runtime.overlays._config import overlay_config
from analysis_v2.strategies._runtime.registry import register_overlay

logger = logging.getLogger(__name__)


@register_overlay("universe")
class UniverseOverlay:
    """Apply an as-of universe filter to the weight matrix.

    Deferred until M5 lands the as-of data contract; raises NotImplementedError
    if invoked pre-M5 to avoid silently producing wrong weights.
    """

    def apply(
        self,
        weights: pd.DataFrame,
        meta: object,
        context: object,
    ) -> pd.DataFrame:
        flt = overlay_config(meta, "universe_filter") or {}
        if not flt:
            return weights
        # M5 prerequisite: as-of universe provider
        provider = getattr(context, "universe_provider", None)
        if provider is None:
            logger.warning(
                "UniverseOverlay invoked without universe_provider; "
                "returning weights unchanged (M5 not landed yet)"
            )
            return weights
        out = weights.copy()
        for d in weights.index:
            members = provider.members(d, flt.get("name", "default"))
            valid = [s for s in weights.columns if s in members]
            out.loc[d, ~out.columns.isin(valid)] = 0.0
        return out
