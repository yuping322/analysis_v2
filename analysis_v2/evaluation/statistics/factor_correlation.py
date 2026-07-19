"""[SHIM] 已迁移至 analysis_v2.evaluation.statistics.ic.factor_correlation — 计划下下个清理周期删除。"""

from __future__ import annotations

import warnings

warnings.warn(
    "analysis_v2.evaluation.statistics.factor_correlation 已迁移至 "
    "analysis_v2.evaluation.statistics.ic.factor_correlation，旧路径将在未来版本移除",
    DeprecationWarning,
    stacklevel=2,
)

from analysis_v2.evaluation.statistics.ic.factor_correlation import *  # noqa: E402,F401,F403
from analysis_v2.evaluation.statistics.ic.factor_correlation import (  # noqa: E402,F401
    FactorCorrelationResult,
    compute_factor_correlation,
    compute_factor_orthogonality,
    compute_rank_ic,
    dedup_by_correlation,
    effective_number_of_bets,
    partial_ic,
    run_correlation_report,
)
