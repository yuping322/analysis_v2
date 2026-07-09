"""Shim: Strat14_SmallCapV2 has migrated to analysis_v2.strategies.legacy.

This module re-exports symbols for backward compatibility.
New code should import from analysis_v2.strategies.legacy.strat_14_smallcap_v2 directly.
"""
from __future__ import annotations

from analysis_v2.strategies.legacy.strat_14_smallcap_v2 import (  # noqa: F401
    Strat14_SmallCapV2,
    DEFAULT_HOLD_NUM,
    DEFAULT_MIN_ROE,
)

__all__ = ["Strat14_SmallCapV2", "DEFAULT_HOLD_NUM", "DEFAULT_MIN_ROE"]
