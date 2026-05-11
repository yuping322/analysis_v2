"""
analysis_v2.evaluation.quality — 数据质量评估模块

提供完整性、准确性、时效性、一致性、可用性五个维度的评分函数，
以及随机抽测、交叉比对、信任矩阵等数据质量验证工具。

Usage:
    from analysis_v2.evaluation.quality.scorers import (
        score_completeness, score_accuracy, score_freshness,
        score_consistency, score_availability,
    )
    from analysis_v2.evaluation.quality.spot import (
        spot_check_daily, spot_check_valuation, spot_check_finance,
        spot_check_index_coverage, spot_check_timeseries_completeness,
    )
"""

from __future__ import annotations

from .scorers import (
    score_accuracy,
    score_availability,
    score_completeness,
    score_consistency,
    score_freshness,
)
from .spot import (
    spot_check_daily,
    spot_check_extreme_symbols,
    spot_check_finance,
    spot_check_index_coverage,
    spot_check_timeseries_completeness,
    spot_check_valuation,
)

__all__ = [
    "score_accuracy",
    "score_availability",
    "score_completeness",
    "score_consistency",
    "score_freshness",
    "spot_check_daily",
    "spot_check_extreme_symbols",
    "spot_check_finance",
    "spot_check_index_coverage",
    "spot_check_timeseries_completeness",
    "spot_check_valuation",
]
