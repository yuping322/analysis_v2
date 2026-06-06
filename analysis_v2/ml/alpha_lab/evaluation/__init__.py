"""alpha_lab.evaluation — 评估与回测包装。"""

from analysis_v2.ml.alpha_lab.evaluation.backtest_runner import (
    BacktestSummary,
    run_backtest,
)
from analysis_v2.ml.alpha_lab.evaluation.full_evaluator import (
    FactorEvalResult,
    evaluate_factor,
)
from analysis_v2.ml.alpha_lab.evaluation.walk_forward import (
    WalkForwardSummary,
    walk_forward_eval,
)

__all__ = [
    "BacktestSummary",
    "FactorEvalResult",
    "WalkForwardSummary",
    "evaluate_factor",
    "run_backtest",
    "walk_forward_eval",
]
