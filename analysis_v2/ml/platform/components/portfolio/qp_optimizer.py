"""QP Portfolio Optimizer — vendored from v2/portfolio/qp_optimizer.py.

Contains QPOptimizer (cvxpy-based quadratic programming optimizer) and
QPOptimizerComponent (platform Component wrapper).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from analysis_v2.ml.platform.protocols.context import Context

import logging

import numpy as np
import pandas as pd

from analysis_v2.core.component import (
    ComponentBase,
    ComponentMeta,
    Lifecycle,
)

logger = logging.getLogger(__name__)

# ═════════════════════════════════════════════════════════════════════════
#  Vendored: QPOptimizer (from v2/portfolio/qp_optimizer.py)
# ═════════════════════════════════════════════════════════════════════════


class QPOptimizer:
    """Quadratic programming portfolio optimizer.

    Objective:
        max_w  alpha' w
               - lambda_risk * w' Sigma w
               - lambda_tc_l1 * ||w - w_prev||_1
               - lambda_tc_l2 * ||w - w_prev||_2^2
               - lambda_hhi * ||w||_2^2

    Constraints:
        - w_i >= 0 (long-only)
        - sum(w_i) = 1
        - w_i <= max_single_weight
        - sector deviation <= max_sector_deviation
        - turnover <= max_turnover
        - non-tradable stock weights frozen

    Falls back to TopNEqualWeightOptimizer if cvxpy is unavailable.
    """

    def __init__(
        self,
        lambda_risk: float = 1.0,
        lambda_tc_l1: float = 0.5,
        lambda_tc_l2: float = 0.1,
        lambda_hhi: float = 0.1,
        max_single_weight: float = 0.03,
        max_sector_deviation: float = 0.05,
        max_turnover: float = 0.30,
    ):
        self.lambda_risk = lambda_risk
        self.lambda_tc_l1 = lambda_tc_l1
        self.lambda_tc_l2 = lambda_tc_l2
        self.lambda_hhi = lambda_hhi
        self.max_single_weight = max_single_weight
        self.max_sector_deviation = max_sector_deviation
        self.max_turnover = max_turnover

    def optimize(
        self,
        alpha: pd.Series,
        tradable_mask: pd.Series,
        covariance: np.ndarray | None = None,
        prev_weights: pd.Series | None = None,
        sector_map: pd.Series | None = None,
        benchmark_sector_weights: pd.Series | None = None,
    ) -> pd.Series:
        """Run quadratic programming optimization.

        Falls back to TopNEqualWeightOptimizer if cvxpy is unavailable.
        """
        try:
            import cvxpy as cp

            return self._optimize_cvxpy(
                alpha,
                tradable_mask,
                covariance,
                prev_weights,
                sector_map,
                benchmark_sector_weights,
                cp,
            )
        except ImportError:
            logger.warning(
                "cvxpy not installed, falling back to TopNEqualWeightOptimizer"
            )
            from analysis_v2.ml.platform.components.portfolio.optimizer import (
                TopNEqualWeightOptimizer,
            )

            fallback = TopNEqualWeightOptimizer(
                max_single_weight=self.max_single_weight,
                max_turnover=self.max_turnover,
            )
            return fallback.optimize(alpha, tradable_mask, prev_weights)
        except Exception as e:
            logger.error("QP optimization failed: %s, falling back to equal weight", e)
            from analysis_v2.ml.platform.components.portfolio.optimizer import (
                TopNEqualWeightOptimizer,
            )

            fallback = TopNEqualWeightOptimizer(
                max_single_weight=self.max_single_weight,
                max_turnover=self.max_turnover,
            )
            return fallback.optimize(alpha, tradable_mask, prev_weights)

    def _optimize_cvxpy(
        self,
        alpha: pd.Series,
        tradable_mask: pd.Series,
        covariance: np.ndarray | None,
        prev_weights: pd.Series | None,
        sector_map: pd.Series | None,
        benchmark_sector_weights: pd.Series | None,
        cp,
    ) -> pd.Series:
        """cvxpy quadratic programming implementation."""
        import cvxpy as cp

        stocks = alpha.index
        n = len(stocks)

        alpha_arr = alpha.values.astype(float)
        tradable_arr = tradable_mask.reindex(stocks, fill_value=False).values.astype(
            bool
        )

        if covariance is None:
            Sigma = np.eye(n)
        else:
            Sigma = covariance

        if prev_weights is not None:
            w_prev = prev_weights.reindex(stocks, fill_value=0.0).values
        else:
            w_prev = np.zeros(n)

        w = cp.Variable(n)

        objective = cp.Maximize(
            alpha_arr @ w
            - self.lambda_risk * cp.quad_form(w, Sigma)
            - self.lambda_tc_l1 * cp.norm1(w - w_prev)
            - self.lambda_tc_l2 * cp.sum_squares(w - w_prev)
            - self.lambda_hhi * cp.sum_squares(w)
        )

        constraints = [
            w >= 0,
            cp.sum(w) == 1,
            w <= self.max_single_weight,
        ]

        non_tradable_idx = np.where(~tradable_arr)[0]
        for i in non_tradable_idx:
            constraints.append(w[i] == w_prev[i])

        if prev_weights is not None:
            constraints.append(cp.norm1(w - w_prev) / 2 <= self.max_turnover)

        prob = cp.Problem(objective, constraints)
        prob.solve(solver=cp.OSQP, warm_start=True)

        if w.value is None:
            logger.warning(
                "QP solve failed (status=%s), falling back to equal weight", prob.status
            )
            from analysis_v2.ml.platform.components.portfolio.optimizer import (
                TopNEqualWeightOptimizer,
            )

            fallback = TopNEqualWeightOptimizer(
                max_single_weight=self.max_single_weight,
                max_turnover=self.max_turnover,
            )
            return fallback.optimize(alpha, tradable_mask, prev_weights)

        weights = pd.Series(w.value, index=stocks)
        weights = weights.clip(lower=0.0)
        total = weights.sum()
        if total > 1e-8:
            weights = weights / total

        return weights


# ═════════════════════════════════════════════════════════════════════════
#  Component Wrapper: QPOptimizerComponent
# ═════════════════════════════════════════════════════════════════════════


class QPOptimizerComponent(ComponentBase):
    """Quadratic programming portfolio optimizer wrapped as a platform Component.

    Reads alpha, tradable_mask, and optional prev_weights/covariance/sector_map
    from Context panels, runs QPOptimizer, and stores the resulting weight
    series in a new panel.
    """

    meta = ComponentMeta(
        name="qp_portfolio",
        category="portfolio",
        lifecycle=Lifecycle.PERIPHERY,
        depends_on=("alpha_panel", "tradable_panel"),
        description=(
            "QP-based portfolio optimizer. Falls back to equal-weight "
            "if cvxpy is unavailable."
        ),
    )

    def __init__(
        self,
        lambda_risk: float = 1.0,
        lambda_tc_l1: float = 0.5,
        lambda_tc_l2: float = 0.1,
        lambda_hhi: float = 0.1,
        max_single_weight: float = 0.03,
        max_turnover: float = 0.30,
    ):
        self._optimizer = QPOptimizer(
            lambda_risk=lambda_risk,
            lambda_tc_l1=lambda_tc_l1,
            lambda_tc_l2=lambda_tc_l2,
            lambda_hhi=lambda_hhi,
            max_single_weight=max_single_weight,
            max_turnover=max_turnover,
        )

    def __call__(self, ctx: Context) -> pd.DataFrame:

        alpha: pd.Series = ctx.panel("alpha_panel").iloc[:, 0]
        tradable: pd.Series = ctx.panel("tradable_panel").iloc[:, 0]

        prev_weights: pd.Series | None = None
        if ctx.has_panel("prev_weights"):
            prev_weights = ctx.panel("prev_weights").iloc[:, 0]

        covariance: np.ndarray | None = None
        if ctx.has_panel("covariance"):
            cov_df = ctx.panel("covariance")
            covariance = cov_df.values if isinstance(cov_df, pd.DataFrame) else cov_df

        sector_map: pd.Series | None = None
        if ctx.has_panel("sector_map"):
            sector_map = ctx.panel("sector_map").iloc[:, 0]

        weights = self._optimizer.optimize(
            alpha,
            tradable_mask=tradable,
            covariance=covariance,
            prev_weights=prev_weights,
            sector_map=sector_map,
        )
        return weights.to_frame("weight")


__all__ = ["QPOptimizer", "QPOptimizerComponent"]
