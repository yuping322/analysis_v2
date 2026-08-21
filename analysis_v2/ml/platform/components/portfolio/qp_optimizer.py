"""QP Portfolio Optimizer — platform Component wrapper.

The solve logic itself (formerly ``QPOptimizer``) moved to
``analysis_v2.backtesting.portfolio.builder.PortfolioBuilder`` in T2 (see
``docs/plans/backend_tasks/T2_qp_descent.md``) so the main chain
(strategies → backtesting) can use it — ADR-0009 forbids ``backtesting/``
from importing ``ml``, but the reverse (``ml`` → ``backtesting``) is legal.
This module keeps only ``QPOptimizerComponent``, the platform Component
wrapper, which now delegates to ``PortfolioBuilder``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

    from analysis_v2.ml.platform.protocols.context import Context

import pandas as pd

from analysis_v2.backtesting.portfolio.builder import PortfolioBuilder
from analysis_v2.core.component import (
    ComponentBase,
    ComponentMeta,
    Lifecycle,
)

# ═════════════════════════════════════════════════════════════════════════
#  Component Wrapper: QPOptimizerComponent
# ═════════════════════════════════════════════════════════════════════════


class QPOptimizerComponent(ComponentBase):
    """Quadratic programming portfolio optimizer wrapped as a platform Component.

    Reads alpha, tradable_mask, and optional prev_weights/covariance/sector_map
    from Context panels, runs PortfolioBuilder, and stores the resulting weight
    series in a new panel.
    """

    meta = ComponentMeta(
        name="qp_portfolio",
        category="portfolio",
        lifecycle=Lifecycle.PERIPHERY,
        depends_on=("alpha_panel", "tradable_panel"),
        description=(
            "QP-based portfolio optimizer. Requires cvxpy/osqp; raises "
            "SolverUnavailable/SolverFailed rather than degrading to "
            "equal-weight."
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
    ) -> None:
        self._builder = PortfolioBuilder(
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

        result = self._builder.build(
            alpha,
            tradable_mask=tradable,
            covariance=covariance,
            prev_weights=prev_weights,
            sector_map=sector_map,
        )
        return result.weights.to_frame("weight")


__all__ = ["QPOptimizerComponent"]
