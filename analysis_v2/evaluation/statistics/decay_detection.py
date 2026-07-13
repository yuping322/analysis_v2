"""[SHIM] 已迁移至 analysis_v2.evaluation.statistics.robustness.decay_detection — 计划下下个清理周期删除。"""

from __future__ import annotations

import warnings

warnings.warn(
    "analysis_v2.evaluation.statistics.decay_detection 已迁移至 "
    "analysis_v2.evaluation.statistics.robustness.decay_detection，旧路径将在未来版本移除",
    DeprecationWarning,
    stacklevel=2,
)

from analysis_v2.evaluation.statistics.robustness.decay_detection import *  # noqa: E402,F401,F403
from analysis_v2.evaluation.statistics.robustness.decay_detection import (  # noqa: E402,F401
    DecayDetector,
    DecayLevel,
    DecayResult,
)
