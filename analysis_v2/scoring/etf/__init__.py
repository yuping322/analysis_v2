"""ETF & 主动基金多维度评价体系 (产品评分，与因子评估 IC/FDR/过拟合无关)

This module provides asset scoring for ETFs and active funds.
Domain boundary: product scoring, selection, categorization, star ratings.
This is separate from factor evaluation (IC, FDR, overfitting, gates) in the evaluation core.
"""

from .scorer import ETFEvaluator

__all__ = ["ETFEvaluator"]
