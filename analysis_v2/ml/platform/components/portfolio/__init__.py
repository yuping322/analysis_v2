"""Portfolio Components — 等权建仓组件。

ADR-0014：QP 约束求解器（`qp_optimizer.py`）随组合构建层移入
`portfolio_lab/ml_portfolio/`。留在这里的是 top-k 等权建仓，它属于
单策略范围内的建仓层（分数表 → 权重表），不是组合优化。
"""

from analysis_v2.ml.platform.components.portfolio.optimizer import (
    EqualWeightPortfolioComponent,
    TopNEqualWeightOptimizer,
)

__all__ = [
    "EqualWeightPortfolioComponent",
    "TopNEqualWeightOptimizer",
]
