"""[SHIM] 已迁移至 analysis_v2.evaluation.statistics.robustness.overfitting — 计划下下个清理周期删除。"""

from __future__ import annotations

import warnings

warnings.warn(
    "analysis_v2.evaluation.statistics.overfitting 已迁移至 "
    "analysis_v2.evaluation.statistics.robustness.overfitting，旧路径将在未来版本移除",
    DeprecationWarning,
    stacklevel=2,
)

from analysis_v2.evaluation.statistics.robustness.overfitting import *  # noqa: E402,F401,F403
from analysis_v2.evaluation.statistics.robustness.overfitting import (  # noqa: E402,F401
    OverfittingDetector,
    purged_kfold_cv,
)
