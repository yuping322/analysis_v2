"""[SHIM] 已迁移至 analysis_v2.evaluation.statistics.scoring.family_map — 计划下下个清理周期删除。"""

from __future__ import annotations

import warnings

warnings.warn(
    "analysis_v2.evaluation.statistics.family_map 已迁移至 "
    "analysis_v2.evaluation.statistics.scoring.family_map，旧路径将在未来版本移除",
    DeprecationWarning,
    stacklevel=2,
)

from analysis_v2.evaluation.statistics.scoring.family_map import *  # noqa: E402,F401,F403
from analysis_v2.evaluation.statistics.scoring.family_map import (  # noqa: E402,F401
    ALL_FACTORS,
    FACTOR_TO_FAMILY,
    FAMILY_MAP,
    FAMILY_DECAY_SPEED,
    get_family_factors,
    get_factor_family,
    validate_family_map,
    classify_column,
    build_auto_family_map,
    merge_family_maps,
)
