"""platform.data — panel loading, stock pool resolution, wide panel helpers.

Absorbed from ``analysis_v2.ml.alpha_lab.data``.
"""

from __future__ import annotations

from analysis_v2.ml.platform.data.panel_loader import (
    META_COLS,
    list_available_factors,
    load_factor_panel,
)
from analysis_v2.ml.platform.data.universe import (
    get_pool_symbols,
    list_pools,
)
from analysis_v2.ml.platform.data.wide_panel import (
    build_wide_panel,
    multiindex_to_wide,
)

__all__ = [
    "META_COLS",
    "build_wide_panel",
    "get_pool_symbols",
    "list_available_factors",
    "list_pools",
    "load_factor_panel",
    "multiindex_to_wide",
]
