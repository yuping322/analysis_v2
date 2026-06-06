"""Data alignment and preparation subpackage.

This module re-exports functions from panel_utils for backward compatibility.
New code should import directly from analysis_v2.evaluation.panel_utils.
"""

from __future__ import annotations

from analysis_v2.evaluation.panel_utils import (
    align_panels,
    build_factor_panel,
    build_returns_panel,
    multiindex_to_panel,
    panel_to_multiindex,
)
