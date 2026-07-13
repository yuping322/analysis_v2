"""Legacy strategy metadata — re-exported from canonical source.

``LEGACY_STRATEGIES`` (Strat01..Strat19) is now defined once in
``analysis_v2.strategies.legacy``; this module is a compatibility shim so
existing import paths keep working (ADR-0004 — single source of truth for
strategy metadata).
"""

from __future__ import annotations

from analysis_v2.strategies.legacy import LEGACY_STRATEGIES

__all__ = ["LEGACY_STRATEGIES"]
