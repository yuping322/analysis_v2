"""Strategy registry — thin re-export shim for backward compatibility.

The canonical ``StrategyRegistry`` now lives in
``analysis_v2.strategies.registry`` alongside ``ALL_STRATEGIES``.

All new code should import from there::

    from analysis_v2.strategies.registry import (
        StrategyRegistry, strategy_registry,
        get_weights, get_strategy_names, ALL_STRATEGIES,
    )

This module re-exports the same objects so existing import paths keep working.
"""

from __future__ import annotations

from analysis_v2.strategies.registry import (
    StrategyMeta,
    StrategyRegistry,
    _resolve_strategy_class,
    strategy_registry,
)

# ── Backward-compatible alias ──────────────────────────────────────────
StrategyMetadata = StrategyMeta

__all__ = [
    "StrategyMeta",
    "StrategyMetadata",
    "StrategyRegistry",
    "_resolve_strategy_class",
    "strategy_registry",
]
