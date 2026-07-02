"""platform.evaluators — factor grading, evaluation, and backtesting.

Absorbed from ``analysis_v2.ml.alpha_lab`` (alpha_lab deleted — all evaluation
and grading logic now lives here).
"""

from __future__ import annotations

from analysis_v2.ml.platform.evaluators.a_plus_grader import (
    APlusScore,
    grade_a_plus,
)
from analysis_v2.ml.platform.evaluators.anti_overfit_wrap import (
    AntiOverfitSummary,
    run_anti_overfit,
)
from analysis_v2.ml.platform.evaluators.backtest_runner import (
    BacktestSummary,
    run_backtest,
)
from analysis_v2.ml.platform.evaluators.config import (
    APlusCriteria,
    AlphaLabConfig,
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
from analysis_v2.ml.platform.evaluators.walk_forward import (
    WalkForwardSummary,
    walk_forward_eval,
)

__all__ = [
    "APlusCriteria",
    "APlusScore",
    "A_PLUS_THRESHOLD",
    "AlphaLabConfig",
    "AntiOverfitSummary",
    "BacktestSummary",
    "FactorEvalResult",
    "PeriodICStats",
    "PoolScore",
    "WalkForwardSummary",
    "compute_period_stats",
    "evaluate_factor",
    "evaluate_pools",
    "get_grade",
    "grade_a_plus",
    "run_backtest",
    "run_anti_overfit",
    "walk_forward_eval",
]
