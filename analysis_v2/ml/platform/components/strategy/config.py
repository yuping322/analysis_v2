"""Strategy config — re-exported from canonical source.

All strategy config types (StrategyMeta, V4Config, DEFAULT_V4_CONFIG)
are now defined in analysis_v2/strategies/config.py.
This module exists only as a compatibility shim.
"""

from __future__ import annotations

from analysis_v2.strategies.config import (  # noqa: F401
    DEFAULT_V4_CONFIG,
    StrategyMeta,
    V4Config,
)

__all__ = ["DEFAULT_V4_CONFIG", "StrategyMeta", "V4Config"]
