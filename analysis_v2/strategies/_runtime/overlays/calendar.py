"""CalendarCashOverlay — go to cash in specified calendar months.

Usage in StrategyMeta::

    calendar_cash_months: list[int] = [1, 2]  # Jan + Feb

Registered as ``"calendar_cash"``.
"""

from __future__ import annotations

import pandas as pd

from analysis_v2.strategies._runtime.overlays._config import overlay_config
from analysis_v2.strategies._runtime.registry import register_overlay


@register_overlay("calendar_cash")
class CalendarCashOverlay:
    """Zero weights on dates whose month is in ``calendar_cash_months``."""

    def apply(
        self,
        weights: pd.DataFrame,
        meta: object,
        context: object,
    ) -> pd.DataFrame:
        months = overlay_config(meta, "calendar_cash_months") or []
        if not months:
            return weights
        cash_dates = weights.index[weights.index.month.isin(months)]
        out = weights.copy()
        out.loc[cash_dates] = 0.0
        return out
