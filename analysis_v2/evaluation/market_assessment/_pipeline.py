"""[SHIM] 已迁移至 analysis_v2.evaluation.pipeline.market_assessment._pipeline — 计划下下个清理周期删除。"""

from __future__ import annotations

import warnings

warnings.warn(
    "analysis_v2.evaluation.market_assessment._pipeline 已迁移至 "
    "analysis_v2.evaluation.pipeline.market_assessment._pipeline，旧路径将在未来版本移除",
    DeprecationWarning,
    stacklevel=2,
)

from analysis_v2.evaluation.pipeline.market_assessment._pipeline import *  # noqa: E402,F401,F403
