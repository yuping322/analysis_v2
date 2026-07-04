"""platform.data — panel loading, stock pool resolution, wide panel helpers.

Absorbed from analysis_v2.ml.alpha_lab.data.
"""

from __future__ import annotations

from analysis_v2.ml.platform.data.data_adapter import (
    compute_all_factors_b,
    load_factors_baseline_from_cache,
    load_factors_from_cache,
    load_raw_market_data,
)
from analysis_v2.ml.platform.data.panel_loader import (
    META_COLS,
    list_available_factors,
    load_factor_panel,
)
from analysis_v2.ml.platform.data.pit_panel import (
    build_pit_panel,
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
    "build_pit_panel",
    "build_wide_panel",
    "compute_all_factors_b",
    "get_pool_symbols",
    "list_available_factors",
    "list_pools",
    "load_factor_panel",
    "load_factors_baseline_from_cache",
    "load_factors_from_cache",
    "load_raw_market_data",
    "multiindex_to_wide",
]
