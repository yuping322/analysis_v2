"""platform.mining — GA-based factor mining (multi-period).

Absorbed from ``analysis_v2.ml.alpha_lab.mining``.
"""

from __future__ import annotations

from analysis_v2.ml.platform.mining.ga_runner import (
    GARunResult,
    _prepare_mining_panel,
    run_ga,
)
from analysis_v2.ml.platform.mining.multi_period_ga import (
    MultiPeriodGAResult,
    run_multi_period_ga,
)

__all__ = [
    "GARunResult",
    "MultiPeriodGAResult",
    "_prepare_mining_panel",
    "run_ga",
    "run_multi_period_ga",
]
