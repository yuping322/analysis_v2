"""Shim: Strat02 has migrated to analysis_v2.strategies.legacy.

This module re-exports symbols for backward compatibility.
New code should import from analysis_v2.strategies.legacy.strat_02_etf_momentum_epo
directly.
"""
from __future__ import annotations

from analysis_v2.strategies.legacy.strat_02_etf_momentum_epo import (  # noqa: F401
    DEFAULT_ETF_POOL,
    Strat02_ETF_Momentum_EPO,
    epo,
    momentum_score,
)

__all__ = ["Strat02_ETF_Momentum_EPO", "DEFAULT_ETF_POOL", "momentum_score", "epo"]
