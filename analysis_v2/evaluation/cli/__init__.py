"""[SHIM] evaluation.cli — 已迁移至 analysis_v2.evaluation.pipeline。

新代码请用:
    from analysis_v2.evaluation.pipeline import EvaluationEngine, DataLoader, ...
"""

from __future__ import annotations

import warnings

warnings.warn(
    "analysis_v2.evaluation.cli 已迁移至 analysis_v2.evaluation.pipeline，"
    "旧路径将在未来版本移除",
    DeprecationWarning,
    stacklevel=2,
)

from analysis_v2.evaluation.pipeline import (
    DataLoader,
    EvaluationConfig,
    EvaluationEngine,
    FactorDiscovery,
    ReportGenerator,
    cmd_evaluate,
)

__all__ = [
    "DataLoader",
    "EvaluationConfig",
    "EvaluationEngine",
    "FactorDiscovery",
    "ReportGenerator",
    "cmd_evaluate",
]
