"""[SHIM] 已迁移至 analysis_v2.evaluation.statistics.scoring.temporal_scoring — 计划下下个清理周期删除。"""

from __future__ import annotations

import warnings

warnings.warn(
    "analysis_v2.evaluation.statistics.temporal_scoring 已迁移至 "
    "analysis_v2.evaluation.statistics.scoring.temporal_scoring，旧路径将在未来版本移除",
    DeprecationWarning,
    stacklevel=2,
)

from analysis_v2.evaluation.statistics.scoring.temporal_scoring import *  # noqa: E402,F401,F403
from analysis_v2.evaluation.statistics.scoring.temporal_scoring import (  # noqa: E402,F401
    TemporalScoreConfig,
    CompositeScoreResult,
    FactorScore,
    compute_dynamic_weights,
    compute_temporal_score,
    percentile_normalize,
    zscore_normalize,
    exponential_weight,
)
