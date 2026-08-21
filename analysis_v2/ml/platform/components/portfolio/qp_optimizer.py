"""QP Portfolio Optimizer — platform Component wrapper.

The solve logic itself (formerly ``QPOptimizer``) moved to
``analysis_v2.backtesting.portfolio.builder.PortfolioBuilder`` in T2 (see
``docs/plans/backend_tasks/T2_qp_descent.md``) so the main chain
(strategies → backtesting) can use it — ADR-0009 forbids ``backtesting/``
from importing ``ml``, but the reverse (``ml`` → ``backtesting``) is legal.
This module keeps only ``QPOptimizerComponent``, the platform Component
wrapper, which now delegates to ``PortfolioBuilder``.

T4 (``docs/plans/backend_tasks/T4_portfolio_builder.md``) replaced
``PortfolioBuilder``'s lambda-based constructor and dense-covariance
``build()`` with a ``ConstraintSet``-driven interface that takes a
``RiskModel`` (factor exposures + factor covariance + specific risk, not a
raw dense covariance — that's the whole point of the O(n*k) factor-structure
expansion T4 introduces). This component only ever had a dense covariance
panel to work with, so it keeps working by wrapping that covariance in a
degenerate identity-exposure ``RiskModel`` (``B=I``, ``Sigma_f=covariance``,
``specific_risk=0``) — mathematically identical to solving
``quad_form(w, covariance)`` directly, just expressed as a (still O(n^2),
no scale win here) factor model of ``k=n`` factors. That's fine for this
component's existing (small-n, e.g. ml pipeline) use — see T4's summary for
why the O(n^2)→O(n*k) win requires an actual multi-factor ``RiskModel``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from analysis_v2.ml.platform.protocols.context import Context

import pandas as pd

from analysis_v2.backtesting.portfolio.builder import PortfolioBuilder
from analysis_v2.backtesting.portfolio.constraints import ConstraintSet
from analysis_v2.core.component import (
    ComponentBase,
    ComponentMeta,
    Lifecycle,
)
from analysis_v2.factors.risk_model.model import RiskModel

# ═════════════════════════════════════════════════════════════════════════
#  Component Wrapper: QPOptimizerComponent
# ═════════════════════════════════════════════════════════════════════════


def _identity_risk_model(
    symbols: list[str], covariance: np.ndarray | None
) -> RiskModel:
    """Wrap a raw dense covariance (or ``None`` -> identity, matching the
    pre-T4 ``Sigma = np.eye(n)`` fallback) as a degenerate ``RiskModel``
    with ``k=n`` identity exposures — see module docstring."""
    n = len(symbols)
    sigma = covariance if covariance is not None else np.eye(n)
    exposures = pd.DataFrame(np.eye(n), index=symbols, columns=symbols)
    factor_cov = pd.DataFrame(sigma, index=symbols, columns=symbols)
    specific_risk = pd.Series(0.0, index=symbols)
    return RiskModel(
        date=pd.Timestamp.now(),
        exposures=exposures,
        factor_cov=factor_cov,
        specific_risk=specific_risk,
    )


class QPOptimizerComponent(ComponentBase):
    """Quadratic programming portfolio optimizer wrapped as a platform Component.

    Reads alpha, tradable_mask, and optional prev_weights/covariance from
    Context panels, runs PortfolioBuilder, and stores the resulting weight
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
        # lambda_hhi (a ||w||_2^2 diversification penalty) has no
        # ConstraintSet equivalent post-T4 (see T4 task summary) — accepted
        # for signature compatibility but no longer applied.
        del lambda_hhi
        self._constraints = ConstraintSet(
            abs_stock_cap=max_single_weight,
            turnover_limit=max_turnover,
            tc_penalty_l1=lambda_tc_l1,
            tc_penalty_l2=lambda_tc_l2,
            risk_aversion=2.0 * lambda_risk,  # utility uses (risk_aversion/2)*risk
        )
        self._builder = PortfolioBuilder(self._constraints)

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

        risk_model = _identity_risk_model(list(alpha.index), covariance)

        result = self._builder.build(
            alpha,
            risk_model,
            prev_weights=prev_weights,
            tradable=tradable,
        )
        return result.weights.to_frame("weight")


__all__ = ["QPOptimizerComponent"]
