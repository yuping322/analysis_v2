"""platform.evaluators — factor grading, evaluation, backtesting, and migrated assessment modules.

Absorbed from ``analysis_v2.ml.alpha_lab``, ``analysis_v2.ml.v2/evaluation``,
and ``analysis_v2.ml.v3/evaluation`` — all evaluation, grading, and assessment
logic now lives here.
"""

from __future__ import annotations

from analysis_v2.evaluation.robustness.bootstrap import (
    block_bootstrap_ic_test,
)
from analysis_v2.evaluation.robustness.capacity import (
    estimate_capacity_decay,
)
from analysis_v2.evaluation.robustness.metrics_daily import (
    compute_all_metrics,
    compute_annualized_return,
    compute_ic_series,
    compute_ic_summary,
    compute_sharpe,
)
from analysis_v2.evaluation.robustness.redundancy import (
    FactorAdmissionManager,
    compute_effective_dimension,
    detect_redundant_pairs,
)
from analysis_v2.evaluation.robustness.stability import (
    compute_stability_score,
    rolling_metrics,
)
from analysis_v2.evaluation.robustness.walk_forward import (
    WalkForwardSummary,
    walk_forward_eval,
)
from analysis_v2.ml.platform.evaluators.a_plus_grader import (
    APlusScore,
    grade_a_plus,
)
from analysis_v2.ml.platform.evaluators.anti_overfit_wrap import (
    AntiOverfitSummary,
    run_anti_overfit,
)
from analysis_v2.ml.platform.evaluators.attribution import (
    attribute_by_sector,
)
from analysis_v2.ml.platform.evaluators.backtest_runner import (
    BacktestSummary,
    run_backtest,
)
from analysis_v2.ml.platform.evaluators.config import (
    AlphaLabConfig,
    APlusCriteria,
)
from analysis_v2.ml.platform.evaluators.dedup import (
    dedup_by_ic,
)
from analysis_v2.ml.platform.evaluators.freshness import (
    FreshnessDecayModule,
)
from analysis_v2.ml.platform.evaluators.full_evaluator import (
    FactorEvalResult,
    evaluate_factor,
)
from analysis_v2.ml.platform.evaluators.grade_thresholds import (
    A_PLUS_THRESHOLD,
    get_grade,
)
from analysis_v2.ml.platform.evaluators.multi_period import (
    PeriodICStats,
    compute_period_stats,
)
from analysis_v2.ml.platform.evaluators.pool_grader import (
    PoolScore,
    evaluate_pools,
)
from analysis_v2.ml.platform.evaluators.walk_forward_oof import (
    OOFPredictor,
    WalkForwardSplitter,
)

__all__ = [
    "A_PLUS_THRESHOLD",
    "APlusCriteria",
    "APlusScore",
    "AlphaLabConfig",
    "AntiOverfitSummary",
    "BacktestSummary",
    "FactorAdmissionManager",
    "FactorEvalResult",
    "FreshnessDecayModule",
    "PeriodICStats",
    "PoolScore",
    "WalkForwardSummary",
    "attribute_by_sector",
    "block_bootstrap_ic_test",
    "compute_all_metrics",
    "compute_annualized_return",
    "compute_effective_dimension",
    "compute_ic_series",
    "compute_ic_summary",
    "compute_period_stats",
    "compute_sharpe",
    "compute_stability_score",
    "dedup_by_ic",
    "detect_redundant_pairs",
    "estimate_capacity_decay",
    "evaluate_factor",
    "evaluate_pools",
    "get_grade",
    "grade_a_plus",
    "rolling_metrics",
    "run_anti_overfit",
    "run_backtest",
    "walk_forward_eval",
]
