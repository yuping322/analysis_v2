"""analysis_v2.scoring — 资产评分模块

领域边界：ETF/基金/组合/拥挤度的评分逻辑。
与 analysis_v2.evaluation（因子/信号统计评估）完全独立。

Architecture constraint:
    This package must NOT import from analysis_v2.evaluation internal submodules
    (e.g., evaluation.fast_batch_evaluator). Only the public API
    (from analysis_v2.evaluation import X) is permitted.
    See tests/test_architecture.py for automated check.

子包:
    scoring.etf/         - ETF 产品评分（8 维度）
    scoring.fund/        - 主动基金评价
    scoring.portfolio/   - 四维度组合评估
    scoring.crowding/    - 拥挤度分析与警报
"""

from __future__ import annotations

from .crowding import CrowdingConfig, compute_crowding_score, render_dashboard_ascii
from .etf import ETFEvaluator
from .fund import FundScorer
from .portfolio import evaluate_all as evaluate_portfolio
from .portfolio import render_report as render_portfolio_report

__all__ = [
    "CrowdingConfig",
    "ETFEvaluator",
    "FundScorer",
    "compute_crowding_score",
    "evaluate_portfolio",
    "render_dashboard_ascii",
    "render_portfolio_report",
]
