"""Shim: Strat04 has migrated to analysis_v2.strategies.legacy.

This module re-exports symbols for backward compatibility.
New code should import from analysis_v2.strategies.legacy.strat_04_fscore_rsrs
directly.
"""
from __future__ import annotations

from analysis_v2.strategies.legacy.strat_04_fscore_rsrs import (  # noqa: F401
    Strat04_FScore_RSRS,
    compute_rsrs_slope,
    fscore_9_signals,
    roa_change_screen,
    rsrs_timing_hysteresis,
)

__all__ = [
    "Strat04_FScore_RSRS",
    "fscore_9_signals",
    "roa_change_screen",
    "rsrs_timing_hysteresis",
    "compute_rsrs_slope",
]
