"""[SHIM] 已迁移至 analysis_v2.evaluation.pipeline.market_assessment — 计划下下个清理周期删除。"""

from __future__ import annotations

import warnings

warnings.warn(
    "analysis_v2.evaluation.market_assessment 已迁移至 "
    "analysis_v2.evaluation.pipeline.market_assessment，旧路径将在未来版本移除",
    DeprecationWarning,
    stacklevel=2,
)

from analysis_v2.evaluation.pipeline.market_assessment import *  # noqa: E402,F401,F403
from analysis_v2.evaluation.pipeline.market_assessment import (  # noqa: E402,F401
    assess,
    assess_4d,
    assess_active,
    assess_full,
    get_preset_dimensions,
    get_results,
    latest_report_path,
    list_presets,
    print_latest_report,
    print_summary,
)
