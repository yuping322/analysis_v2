"""[SHIM] 已迁移至 analysis_v2.evaluation.statistics.quarterly_reeval — 计划下下个清理周期删除。"""

from __future__ import annotations

import warnings

warnings.warn(
    "analysis_v2.evaluation.quarterly_reeval 已迁移至 "
    "analysis_v2.evaluation.statistics.quarterly_reeval，旧路径将在未来版本移除",
    DeprecationWarning,
    stacklevel=2,
)

from analysis_v2.evaluation.statistics.quarterly_reeval import *  # noqa: E402,F401,F403
from analysis_v2.evaluation.statistics.quarterly_reeval import (  # noqa: E402,F401
    QuarterlyFactorRefresh,
    QuarterlyResult,
    compute_quarterly_refresh,
    report,
)
