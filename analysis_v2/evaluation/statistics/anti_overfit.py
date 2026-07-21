"""[SHIM] 已迁移至 analysis_v2.evaluation.statistics.robustness.anti_overfit — 计划下下个清理周期删除。"""

from __future__ import annotations

import warnings

warnings.warn(
    "analysis_v2.evaluation.statistics.anti_overfit 已迁移至 "
    "analysis_v2.evaluation.statistics.robustness.anti_overfit，旧路径将在未来版本移除",
    DeprecationWarning,
    stacklevel=2,
)

from analysis_v2.evaluation.statistics.robustness.anti_overfit import *  # noqa: E402,F401,F403
from analysis_v2.evaluation.statistics.robustness.anti_overfit import (  # noqa: E402,F401
    AntiOverfitDetector,
)
