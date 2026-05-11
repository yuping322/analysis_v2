"""Temporary factor exploration for GA — results stay in data_cache/temp/.

Data source is the production factor cache (data_cache/factors/);
exploration output goes to data_cache/temp/ga_batch/ and data_cache/temp/champions/.
"""
from __future__ import annotations

from analysis_v2.mining.explore.config import (
    ExploreConfig,
    TEMP_GA_OUTPUT_DIR,
    TEMP_CHAMPIONS_DIR,
)
from analysis_v2.mining.explore.panel import build_explore_panel
from analysis_v2.mining.explore.runner import run_one_exploration, ExplorationResult

__all__ = [
    "ExploreConfig",
    "TEMP_GA_OUTPUT_DIR",
    "TEMP_CHAMPIONS_DIR",
    "build_explore_panel",
    "run_one_exploration",
    "ExplorationResult",
]