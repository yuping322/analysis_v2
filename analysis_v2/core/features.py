"""Feature flags — single source of truth for optional capabilities.

Each flag is computed from:
1. Python version / platform constraints (hard gates)
2. Environment variable overrides (ANALYSIS_* prefix)

This module replaces the scattered version checks in config.py and
pyproject.toml markers — import from here instead of duplicating logic.
"""

from __future__ import annotations

import sys

from analysis_v2.core.config import get_env

QLIB_ENABLED = (
    sys.version_info < (3, 13) and get_env("QLIB_ENABLED", "true").lower() == "true"
)

__all__ = ["QLIB_ENABLED"]
