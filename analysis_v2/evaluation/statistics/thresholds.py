"""[SHIM] 已迁移至 analysis_v2.evaluation.statistics.significance.thresholds — 计划下下个清理周期删除。"""

from __future__ import annotations

import warnings

warnings.warn(
    "analysis_v2.evaluation.statistics.thresholds 已迁移至 "
    "analysis_v2.evaluation.statistics.significance.thresholds，旧路径将在未来版本移除",
    DeprecationWarning,
    stacklevel=2,
)

from analysis_v2.evaluation.statistics.significance.thresholds import *  # noqa: E402,F401,F403
