"""[SHIM] 已迁移至 analysis_v2.evaluation.statistics.ic.factor_returns — 计划下下个清理周期删除。"""

from __future__ import annotations

import warnings

warnings.warn(
    "analysis_v2.evaluation.statistics.factor_returns 已迁移至 "
    "analysis_v2.evaluation.statistics.ic.factor_returns，旧路径将在未来版本移除",
    DeprecationWarning,
    stacklevel=2,
)

from analysis_v2.evaluation.statistics.ic.factor_returns import *  # noqa: E402,F401,F403
from analysis_v2.evaluation.statistics.ic.factor_returns import (  # noqa: E402,F401
    compute_factor_returns,
    print_returns_report,
)
