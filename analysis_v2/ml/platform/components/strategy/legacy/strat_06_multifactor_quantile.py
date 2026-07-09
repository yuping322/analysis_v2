"""Shim: Strat06 has migrated to analysis_v2.strategies.legacy.

This module re-exports symbols for backward compatibility.
New code should import from analysis_v2.strategies.legacy.strat_06_multifactor_quantile
directly.
"""
from __future__ import annotations

from analysis_v2.strategies.legacy.strat_06_multifactor_quantile import (  # noqa: F401
    Strat06_MultiFactor_Quantile,
    multifactor_quantile_screen,
    quantile_chain,
    quantile_filter,
)

__all__ = [
    "Strat06_MultiFactor_Quantile",
    "multifactor_quantile_screen",
    "quantile_chain",
    "quantile_filter",
]
