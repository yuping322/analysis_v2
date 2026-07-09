"""Backward-compat shim. Moved to analysis_v2.strategies.legacy."""
from analysis_v2.strategies.legacy.strat_12_breadth_gated_position import *  # noqa: F401, F403
from analysis_v2.strategies.legacy.strat_12_breadth_gated_position import (  # noqa: F401
    Strat12_BreadthGatedPosition,
    get_target_hold_num,
    get_rolling_thresholds,
    small_cap_value_universe,
    value_score,
    calc_hs300_breadth,
)
