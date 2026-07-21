"""Generic overlays (improvement I4 / tech spec §5).

Overlays mutate the weight matrix under fixed ordering rules (tech spec
§4.2). Each overlay is registered via @register_overlay and applied via
``apply_overlay_chain`` — the single application point used by
``compiler.run_registered_strategy`` and ``comparison.compare_all``.

Contract (frozen — see tests/strategies/test_foundation_contract.py):

  - Overlay configs are read via :func:`overlay_config`: a top-level
    attribute on the meta if present, else the key in ``meta.config``.
    Declarative strategies configure overlays purely through
    ``StrategyMeta(config={...})`` — no new top-level fields (I7).
  - The chain applies AFTER the rebalance mask, so gates act daily on
    the held positions (a regime/breadth gate fires even mid-holding).
  - Order is ``OVERLAY_ORDER``; each overlay no-ops without its config.

Per I7 v2 节制原则: a new overlay type is only added once **two** real
strategies need identical behavior AND extracting it shrinks the
``StrategyMeta`` field surface.
"""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

from analysis_v2.strategies._runtime.overlays._config import overlay_config
from analysis_v2.strategies._runtime.overlays.breadth import BreadthOverlay
from analysis_v2.strategies._runtime.overlays.calendar import CalendarCashOverlay
from analysis_v2.strategies._runtime.overlays.industry import IndustryCapOverlay
from analysis_v2.strategies._runtime.overlays.limit_up import NearLimitUpOverlay
from analysis_v2.strategies._runtime.overlays.regime import RegimeCashOverlay
from analysis_v2.strategies._runtime.overlays.universe import UniverseOverlay

logger = logging.getLogger(__name__)

# Fixed application order (tech spec §4.2). Frozen.
OVERLAY_ORDER: tuple[str, ...] = (
    "calendar_cash",
    "regime_cash",
    "breadth",
    "universe",
    "industry_cap",
    "near_limit_up",
)

# Config key per overlay name. Frozen alongside OVERLAY_ORDER.
OVERLAY_CONFIG_KEYS: dict[str, str] = {
    "calendar_cash": "calendar_cash_months",
    "regime_cash": "regime_cash_gate",
    "breadth": "breadth_gate",
    "universe": "universe_filter",
    "industry_cap": "industry_cap_pct",
    "near_limit_up": "near_limit_up_filter",
}


def apply_overlay_chain(
    weights: pd.DataFrame,
    meta: object,
    context: object,
) -> pd.DataFrame:
    """Apply all registered overlays in ``OVERLAY_ORDER``.

    Call this AFTER the rebalance mask so gates act on daily held
    positions. Each overlay no-ops when its config is absent; a failing
    overlay logs a warning and is skipped (same tolerance the compiler
    historically used).
    """
    from analysis_v2.strategies._runtime.registry import get_overlay

    if weights is None or weights.empty:
        return weights
    out = weights
    for name in OVERLAY_ORDER:
        try:
            overlay = get_overlay(name)
        except KeyError:
            continue
        try:
            out = overlay.apply(out, meta, context)
        except Exception as e:
            logger.warning(
                "overlay %s failed for %r: %s", name, getattr(meta, "name", meta), e
            )
    return out


__all__ = [
    "OVERLAY_CONFIG_KEYS",
    "OVERLAY_ORDER",
    "BreadthOverlay",
    "CalendarCashOverlay",
    "IndustryCapOverlay",
    "NearLimitUpOverlay",
    "RegimeCashOverlay",
    "UniverseOverlay",
    "apply_overlay_chain",
    "overlay_config",
]
