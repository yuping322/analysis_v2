"""[SHIM] 已迁移至 analysis_v2.evaluation.statistics.audit.ledger — 计划下下个清理周期删除。"""

from __future__ import annotations

import warnings

warnings.warn(
    "analysis_v2.evaluation.statistics.ledger 已迁移至 "
    "analysis_v2.evaluation.statistics.audit.ledger，旧路径将在未来版本移除",
    DeprecationWarning,
    stacklevel=2,
)

from analysis_v2.evaluation.statistics.audit.ledger import *  # noqa: E402,F401,F403
from analysis_v2.evaluation.statistics.audit.ledger import (  # noqa: E402,F401
    Ledger,
)
