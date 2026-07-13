"""[SHIM] 已迁移至 analysis_v2.evaluation.statistics.scoring.pool_selection — 计划下下个清理周期删除。"""

from __future__ import annotations

import warnings

warnings.warn(
    "analysis_v2.evaluation.statistics.pool_selection 已迁移至 "
    "analysis_v2.evaluation.statistics.scoring.pool_selection，旧路径将在未来版本移除",
    DeprecationWarning,
    stacklevel=2,
)

from analysis_v2.evaluation.statistics.scoring.pool_selection import *  # noqa: E402,F401,F403
from analysis_v2.evaluation.statistics.scoring.pool_selection import (  # noqa: E402,F401
    PoolSelectionConfig,
    PoolSelectionResult,
    score_pool,
    coverage_filter,
    select_top_n,
)
