"""
Deprecated — delegated to core.panel.

All functions moved to core/panel.py. This module is a thin backward-compatible
re-export layer and will be removed in v2.0.
"""
from __future__ import annotations

from analysis_v2.core.panel import (  # noqa: F401
    align_panels,
    build_factor_panel,
    build_returns_panel,
    multiindex_to_panel,
    panel_to_multiindex,
)

__all__ = [
    "align_panels",
    "build_factor_panel",
    "build_returns_panel",
    "multiindex_to_panel",
    "panel_to_multiindex",
]
