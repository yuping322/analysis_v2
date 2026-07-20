"""platform.evaluators — ML backtest metrics and stability diagnostics.

The alpha-lab grading/dedup/backtest-runner/walk-forward modules that used
to live here were retired along with the mining/alpha-lab pipeline
(2026-07-17 — see docs/design/foundation_consolidation_plan_20260717.md).
IC-level walk-forward now lives in
``analysis_v2.evaluation.statistics.robustness.walk_forward_ic``.
"""

from __future__ import annotations

from analysis_v2.ml.platform.evaluators.metrics_daily import (
    compute_all_metrics,
    compute_annualized_return,
    compute_ic_series,
    compute_ic_summary,
    compute_sharpe,
)
from analysis_v2.ml.platform.evaluators.stability import (
    compute_stability_score,
    rolling_metrics,
)

__all__ = [
    "compute_all_metrics",
    "compute_annualized_return",
    "compute_ic_series",
    "compute_ic_summary",
    "compute_sharpe",
    "compute_stability_score",
    "rolling_metrics",
]
