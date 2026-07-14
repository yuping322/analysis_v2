"""[SHIM] 已迁移至 analysis_v2.evaluation.statistics.robustness.pbo — 计划下下个清理周期删除。"""

from __future__ import annotations

import warnings

warnings.warn(
    "analysis_v2.evaluation.statistics.pbo 已迁移至 "
    "analysis_v2.evaluation.statistics.robustness.pbo，旧路径将在未来版本移除",
    DeprecationWarning,
    stacklevel=2,
)

from analysis_v2.evaluation.statistics.robustness.pbo import *  # noqa: E402,F401,F403
from analysis_v2.evaluation.statistics.robustness.pbo import (  # noqa: E402,F401
    compute_pbo,
    compute_pbo_monte_carlo,
)
