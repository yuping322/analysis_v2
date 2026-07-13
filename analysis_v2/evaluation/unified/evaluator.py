"""[SHIM] 已迁移至 analysis_v2.evaluation.statistics.facade — 计划下下个清理周期删除。"""

from __future__ import annotations

import warnings

warnings.warn(
    "analysis_v2.evaluation.unified.evaluator 已迁移至 "
    "analysis_v2.evaluation.statistics.facade，旧路径将在未来版本移除",
    DeprecationWarning,
    stacklevel=2,
)

from analysis_v2.evaluation.statistics.facade import FactorEval  # noqa: E402,F401
