"""[SHIM] evaluation.unified — 已迁移至 analysis_v2.evaluation.statistics.facade。

新代码请用:
    from analysis_v2.evaluation.statistics import FactorEval
"""

from __future__ import annotations

import warnings

warnings.warn(
    "analysis_v2.evaluation.unified 已迁移至 "
    "analysis_v2.evaluation.statistics（FactorEval 门面），旧路径将在未来版本移除",
    DeprecationWarning,
    stacklevel=2,
)

from analysis_v2.evaluation.statistics.facade import FactorEval

__all__ = ["FactorEval"]
