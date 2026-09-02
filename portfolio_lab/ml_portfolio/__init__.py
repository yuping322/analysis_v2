"""ml 侧 QP 组合优化组件（ADR-0014 移出主链）。

原 `analysis_v2/ml/platform/components/portfolio/qp_optimizer.py`。
等权建仓组件（`TopNEqualWeightOptimizer` / `EqualWeightPortfolioComponent`）
留在主链，因为它属于建仓层而非组合优化。
"""

from portfolio_lab.ml_portfolio.qp_optimizer import QPOptimizerComponent

__all__ = ["QPOptimizerComponent"]
