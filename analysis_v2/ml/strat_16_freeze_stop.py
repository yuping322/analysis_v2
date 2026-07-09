"""Shim: Strat16_FreezeStop has migrated to analysis_v2.strategies.legacy.

This module re-exports symbols for backward compatibility.
New code should import from analysis_v2.strategies.legacy.strat_16_freeze_stop directly.
"""
from __future__ import annotations

from analysis_v2.strategies.legacy.strat_16_freeze_stop import (  # noqa: F401
    Strat16_FreezeStop,
    DEFAULT_HOLD_NUM,
    DEFAULT_ZT_THRESHOLD,
)

__all__ = ["Strat16_FreezeStop", "DEFAULT_HOLD_NUM", "DEFAULT_ZT_THRESHOLD"]
