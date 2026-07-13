"""[SHIM] 已迁移至 analysis_v2.evaluation.statistics.cost_adjustment — 计划下下个清理周期删除。"""

from __future__ import annotations

import warnings

warnings.warn(
    "analysis_v2.evaluation.cost_adjustment 已迁移至 "
    "analysis_v2.evaluation.statistics.cost_adjustment，旧路径将在未来版本移除",
    DeprecationWarning,
    stacklevel=2,
)

from analysis_v2.evaluation.statistics.cost_adjustment import *  # noqa: E402,F401,F403
from analysis_v2.evaluation.statistics.cost_adjustment import (  # noqa: E402,F401
    GapCostConfig,
    GapCostModel,
    evaluate_signal_net_of_gap,
)
