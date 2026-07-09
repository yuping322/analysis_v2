"""Shim: Strat08 has migrated to analysis_v2.strategies.legacy.

This module re-exports symbols for backward compatibility.
New code should import from analysis_v2.strategies.legacy.strat_08_pb_poe_ma
directly.
"""
from __future__ import annotations

from analysis_v2.strategies.legacy.strat_08_pb_poe_ma import (  # noqa: F401
    Strat08_PB_POE_MA,
    dual_ma_buy_signal,
    dual_ma_sell_signal,
    large_cap_screen,
    pb_poe_score,
)

__all__ = [
    "Strat08_PB_POE_MA",
    "pb_poe_score",
    "dual_ma_buy_signal",
    "dual_ma_sell_signal",
    "large_cap_screen",
]
