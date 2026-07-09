"""Shim: Strat09 has migrated to analysis_v2.strategies.legacy.

This module re-exports symbols for backward compatibility.
New code should import from analysis_v2.strategies.legacy.strat_09_high_growth_peg
directly.
"""
from __future__ import annotations

from analysis_v2.strategies.legacy.strat_09_high_growth_peg import (  # noqa: F401
    Strat09_HighGrowth_PEG,
    calc_peg,
    high_growth_screen,
)

__all__ = [
    "Strat09_HighGrowth_PEG",
    "high_growth_screen",
    "calc_peg",
]
