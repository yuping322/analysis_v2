"""RegimeCashOverlay — scale weights by regime-specific cash retention.

Usage in StrategyMeta::

    regime_cash_gate: RegimeCashGate = RegimeCashGate(cash_pct_by_label={"bear": 1.0, "sideways": 0.5})

For now ``RegimeCashGate`` is a dict-shaped shim; once 2+ strategies need
the dataclass form (I7 节制原则), it will be promoted to a typed dataclass.
"""

from __future__ import annotations

import pandas as pd

from analysis_v2.strategies._runtime.overlays._config import overlay_config
from analysis_v2.strategies._runtime.registry import register_overlay


@register_overlay("regime_cash")
class RegimeCashOverlay:
    """Scale weights by ``1 - cash_pct[label]`` for each date."""

    def apply(
        self,
        weights: pd.DataFrame,
        meta: object,
        context: object,
    ) -> pd.DataFrame:
        gate = overlay_config(meta, "regime_cash_gate")
        if not gate:
            return weights
        labels = getattr(context, "regime_labels", None)
        if labels is None or labels.empty:
            return weights
        cash_pct_by_label = (
            gate.get("cash_pct_by_label", {}) if isinstance(gate, dict) else {}
        )
        if not cash_pct_by_label:
            return weights
        out = weights.copy()
        for label, cash_pct in cash_pct_by_label.items():
            active = labels.index[labels == label]
            # labels may cover a wider window than the weight matrix
            active = out.index.intersection(active)
            out.loc[active] = out.loc[active].mul(1.0 - float(cash_pct))
        return out
