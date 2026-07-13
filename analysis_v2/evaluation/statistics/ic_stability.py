"""[SHIM] 已迁移至 analysis_v2.evaluation.statistics.ic.ic_stability — 计划下下个清理周期删除。"""

from __future__ import annotations

import warnings

warnings.warn(
    "analysis_v2.evaluation.statistics.ic_stability 已迁移至 "
    "analysis_v2.evaluation.statistics.ic.ic_stability，旧路径将在未来版本移除",
    DeprecationWarning,
    stacklevel=2,
)

from analysis_v2.evaluation.statistics.ic.ic_stability import *  # noqa: E402,F401,F403
from analysis_v2.evaluation.statistics.ic.ic_stability import (  # noqa: E402,F401
    run_stability_audit,
)
