"""[SHIM] 已迁移至 analysis_v2.evaluation.statistics.calibration.drift — 计划下下个清理周期删除。"""

from __future__ import annotations

import warnings

warnings.warn(
    "analysis_v2.evaluation.statistics.calibration_drift 已迁移至 "
    "analysis_v2.evaluation.statistics.calibration.drift，旧路径将在未来版本移除",
    DeprecationWarning,
    stacklevel=2,
)

from analysis_v2.evaluation.statistics.calibration.drift import *  # noqa: E402,F401,F403
from analysis_v2.evaluation.statistics.calibration.drift import (  # noqa: E402,F401
    check_calibration_health,
    load_latest_snapshot,
    save_snapshot,
)
