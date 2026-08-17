"""主动基金多维评分 (产品评分/选基，与因子评估 IC/FDR/过拟合无关)

This module provides asset scoring for active funds.
Domain boundary: fund selection, rating, categorization.
This is separate from factor evaluation (IC, FDR, overfitting, gates) in the evaluation core.
"""

from .scorer import FundScorer

__all__ = ["FundScorer"]
