"""Shim: Strat19_QualityDefense has migrated to analysis_v2.strategies.legacy.

This module re-exports symbols for backward compatibility.
New code should import from analysis_v2.strategies.legacy.strat_19_quality_defense directly.
"""
from __future__ import annotations

from analysis_v2.strategies.legacy.strat_19_quality_defense import (  # noqa: F401
    Strat19_QualityDefense,
    DEFAULT_HOLD_NUM,
    DEFAULT_MIN_ROE,
    DEFAULT_MAX_DEBT_RATIO,
    DEFAULT_MIN_CASH_QUALITY,
)

__all__ = [
    "Strat19_QualityDefense",
    "DEFAULT_HOLD_NUM",
    "DEFAULT_MIN_ROE",
    "DEFAULT_MAX_DEBT_RATIO",
    "DEFAULT_MIN_CASH_QUALITY",
]
