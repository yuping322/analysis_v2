"""Shim: Strat03 has migrated to analysis_v2.strategies.legacy.

This module re-exports symbols for backward compatibility.
New code should import from analysis_v2.strategies.legacy.strat_03_rsrs_timing
directly.
"""
from __future__ import annotations

from analysis_v2.strategies.legacy.strat_03_rsrs_timing import (  # noqa: F401
    DEFAULT_RSRS_PARAMS,
    RSRSConfig,
    Strat03_RSRS_Timing,
    dynamic_stop_loss,
    get_ols,
    get_zscore,
    momentum_rank,
    rsrs_timing_signal,
)

__all__ = [
    "Strat03_RSRS_Timing",
    "RSRSConfig",
    "DEFAULT_RSRS_PARAMS",
    "get_ols",
    "get_zscore",
    "rsrs_timing_signal",
    "dynamic_stop_loss",
    "momentum_rank",
]
