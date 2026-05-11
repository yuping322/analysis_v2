"""Temporary factor exploration for GA — results stay in data_cache/temp/.

Data source is the production factor cache (data_cache/factors/);
exploration output goes to data_cache/temp/ga_batch/ and data_cache/temp/champions/.
"""
from __future__ import annotations

from analysis_v2.mining.explore.batch import (
    run_batch,
    run_2026_q1_batch,
    list_results,
    clear_temp,
    get_2026_q1_batch,
)
from analysis_v2.mining.explore.config import (
    ExploreConfig,
    TEMP_GA_OUTPUT_DIR,
    TEMP_CHAMPIONS_DIR,
    DEFAULT_EXPERIMENTS_2026,
)
from analysis_v2.mining.explore.panel import build_explore_panel
from analysis_v2.mining.explore.runner import (
    run_one_exploration,
    ExplorationResult,
)

__all__ = [
    "ExploreConfig",
    "TEMP_GA_OUTPUT_DIR",
    "TEMP_CHAMPIONS_DIR",
    "DEFAULT_EXPERIMENTS_2026",
    "build_explore_panel",
    "run_one_exploration",
    "ExplorationResult",
    "run_batch",
    "run_2026_q1_batch",
    "list_results",
    "clear_temp",
    "get_2026_q1_batch",
]