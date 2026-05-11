"""Temporary factor exploration for GA — results stay in data_cache/temp/.

Data source is the production factor cache (data_cache/factors/);
exploration output goes to data_cache/temp/ga_batch/ and data_cache/temp/champions/.
"""

from __future__ import annotations

from analysis_v2.mining.explore.batch import (
    clear_temp,
    get_2026_q1_batch,
    list_results,
    run_2026_q1_batch,
    run_batch,
)
from analysis_v2.mining.explore.config import (
    DEFAULT_EXPERIMENTS_2026,
    TEMP_CHAMPIONS_DIR,
    TEMP_GA_OUTPUT_DIR,
    ExploreConfig,
)
from analysis_v2.mining.explore.panel import build_explore_panel
from analysis_v2.mining.explore.runner import (
    ExplorationResult,
    run_one_exploration,
)

__all__ = [
    "DEFAULT_EXPERIMENTS_2026",
    "TEMP_CHAMPIONS_DIR",
    "TEMP_GA_OUTPUT_DIR",
    "ExplorationResult",
    "ExploreConfig",
    "build_explore_panel",
    "clear_temp",
    "get_2026_q1_batch",
    "list_results",
    "run_2026_q1_batch",
    "run_batch",
    "run_one_exploration",
]
