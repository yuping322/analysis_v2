"""Shim: Strat01 has migrated to analysis_v2.strategies.legacy.

This module re-exports symbols for backward compatibility.
New code should import from analysis_v2.strategies.legacy.strat_01_etf_premium
directly.
"""
from __future__ import annotations

from analysis_v2.strategies.legacy.strat_01_etf_premium import (  # noqa: F401
    Strat01_ETF_Premium,
    compute_premium_panel,
)

__all__ = ["Strat01_ETF_Premium", "compute_premium_panel"]
