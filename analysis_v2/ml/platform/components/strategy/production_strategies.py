"""Deprecated location — canonical production strategy definitions live in
``analysis_v2.strategies.production`` (ADR-0009 Phase 5). This shim re-exports
them plus a few helpers the old module exposed. The P14* strategies and the
per-strategy stop-loss overlay were merged into strategies/ (single faithful
source); nothing was lost.
"""

from __future__ import annotations

from analysis_v2.backtesting.risk_stop_loss import StopLossConfig  # noqa: F401
from analysis_v2.strategies.production import *  # noqa: F403
from analysis_v2.strategies.production.weights import (
    _P14_EXPRESSIONS,
    _P14_WEIGHTS,
)


def get_integrated_weights() -> dict[str, float]:
    """P14 integrated strategy weights (alias of the merged _P14_WEIGHTS)."""
    return dict(_P14_WEIGHTS)


def get_integrated_factors() -> list[str]:
    """P14 integrated strategy factor list."""
    return list(_P14_WEIGHTS.keys())


def get_integrated_expressions() -> dict[str, str]:
    """P14 integrated strategy factor expressions."""
    return dict(_P14_EXPRESSIONS)
