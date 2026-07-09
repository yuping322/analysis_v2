"""Shim: Strat15_LowPBBaseline has migrated to analysis_v2.strategies.legacy.

This module re-exports symbols for backward compatibility.
New code should import from analysis_v2.strategies.legacy.strat_15_low_pb_baseline directly.
"""
from __future__ import annotations

from analysis_v2.strategies.legacy.strat_15_low_pb_baseline import (  # noqa: F401
    Strat15_LowPBBaseline,
    DEFAULT_HOLD_NUM,
)

__all__ = ["Strat15_LowPBBaseline", "DEFAULT_HOLD_NUM"]
