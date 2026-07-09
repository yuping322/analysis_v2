"""Shim: Strat10 has migrated to analysis_v2.strategies.legacy.

This module re-exports symbols for backward compatibility.
New code should import from analysis_v2.strategies.legacy.strat_10_three_round_screen
directly.
"""
from __future__ import annotations

from analysis_v2.strategies.legacy.strat_10_three_round_screen import (  # noqa: F401
    Strat10_ThreeRound_Screen,
    ma_dip_signal,
    three_round_composite,
    three_round_screen,
)

__all__ = [
    "Strat10_ThreeRound_Screen",
    "ma_dip_signal",
    "three_round_composite",
    "three_round_screen",
]
