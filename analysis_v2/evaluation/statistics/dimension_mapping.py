"""[SHIM] 已迁移至 analysis_v2.evaluation.statistics.scoring.dimension_mapping — 计划下下个清理周期删除。"""

from __future__ import annotations

import warnings

warnings.warn(
    "analysis_v2.evaluation.statistics.dimension_mapping 已迁移至 "
    "analysis_v2.evaluation.statistics.scoring.dimension_mapping，旧路径将在未来版本移除",
    DeprecationWarning,
    stacklevel=2,
)

from analysis_v2.evaluation.statistics.scoring.dimension_mapping import *  # noqa: E402,F401,F403
from analysis_v2.evaluation.statistics.scoring.dimension_mapping import (  # noqa: E402,F401
    get_all_dims,
    precise_map_factor,
    batch_map_precise,
    classify_factor_to_dimensions,
    map_factor_to_dimensions,
    batch_map,
)
