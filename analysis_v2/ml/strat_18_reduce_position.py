"""Shim: Strat18_ReducePosition has migrated to analysis_v2.strategies.legacy.

This module re-exports symbols for backward compatibility.
New code should import from analysis_v2.strategies.legacy.strat_18_reduce_position directly.
"""
from __future__ import annotations

from analysis_v2.strategies.legacy.strat_18_reduce_position import (  # noqa: F401
    Strat18_ReducePosition,
    DEFAULT_HOLD_NUM,
    DEFAULT_ZT_LOW,
    DEFAULT_ZT_HIGH,
    DEFAULT_REDUCED_RATIO,
)

__all__ = [
    "Strat18_ReducePosition",
    "DEFAULT_HOLD_NUM",
    "DEFAULT_ZT_LOW",
    "DEFAULT_ZT_HIGH",
    "DEFAULT_REDUCED_RATIO",
]
