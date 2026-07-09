"""Shim: Strat05 has migrated to analysis_v2.strategies.legacy.

This module re-exports symbols for backward compatibility.
New code should import from analysis_v2.strategies.legacy.strat_05_consistency_risk
directly.
"""
from __future__ import annotations

from analysis_v2.strategies.legacy.strat_05_consistency_risk import (  # noqa: F401
    Strat05_Consistency_Risk,
    consistency_risk_signal,
    earnings_season_filter,
    micro_cap_selection,
    min_consistency_check,
)

__all__ = [
    "Strat05_Consistency_Risk",
    "consistency_risk_signal",
    "min_consistency_check",
    "micro_cap_selection",
    "earnings_season_filter",
]
