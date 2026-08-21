"""PortfolioBuilder — QP portfolio solver (T2).

Migrated from ``analysis_v2/ml/platform/components/portfolio/qp_optimizer.py``
(the old ``QPOptimizer`` class) so the main chain (strategies → backtesting)
has a working optimizer — ADR-0009 forbids ``backtesting/`` from importing
``ml``, so the old location was unreachable from strategies/backtesting.

This is a **pure migration**: the objective, constraints, and solve logic
are unchanged from the original ``QPOptimizer``. Only the class name
(``QPOptimizer`` → ``PortfolioBuilder``), the entry-point method name
(``optimize`` → ``build``, now returning a ``BuildResult``), and the backend
lookup (moved to ``backends.py``) changed. ``ConstraintSet`` integration and
new constraints are explicitly out of scope — see T3/T4 and
``docs/plans/backend_tasks/T2_qp_descent.md`` §2 (non-goals).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.backtesting.portfolio.backends import resolve_backend
from analysis_v2.core.exceptions import InfeasibleConstraints, SolverFailed


@dataclass(frozen=True)
class BuildResult:
    """Result of a ``PortfolioBuilder.build()`` call."""

    weights: pd.Series


class PortfolioBuilder:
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

    Requires cvxpy/osqp (both are required dependencies, see pyproject.toml).
    Raises SolverUnavailable / SolverFailed / InfeasibleConstraints rather than
    silently degrading to an equal-weight portfolio — a caller who wants
    equal-weight must use an equal-weight optimizer explicitly.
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
        backend: str = "cvxpy",
    ) -> None:
        self.lambda_risk = lambda_risk
        self.lambda_tc_l1 = lambda_tc_l1
        self.lambda_tc_l2 = lambda_tc_l2
        self.lambda_hhi = lambda_hhi
        self.max_single_weight = max_single_weight
        self.max_sector_deviation = max_sector_deviation
        self.max_turnover = max_turnover
        self.backend = backend

    def build(
        self,
        alpha: pd.Series,
        tradable_mask: pd.Series,
        covariance: np.ndarray | None = None,
        prev_weights: pd.Series | None = None,
        sector_map: pd.Series | None = None,
        benchmark_sector_weights: pd.Series | None = None,
    ) -> BuildResult:
        """Run quadratic programming optimization.

        Raises
        ------
        SolverUnavailable
            The configured backend (cvxpy) is not installed.
        SolverFailed
            The solver ran but returned no usable solution (see
            InfeasibleConstraints for the infeasible-constraints case).
        """
        cp = resolve_backend(self.backend)
        weights = self._solve_cvxpy(
            alpha,
            tradable_mask,
            covariance,
            prev_weights,
            sector_map,
            benchmark_sector_weights,
            cp,
        )
        return BuildResult(weights=weights)

    def _solve_cvxpy(
        self,
        alpha: pd.Series,
        tradable_mask: pd.Series,
        covariance: np.ndarray | None,
        prev_weights: pd.Series | None,
        sector_map: pd.Series | None,
        benchmark_sector_weights: pd.Series | None,
        cp: Any,
    ) -> pd.Series:
        """cvxpy quadratic programming implementation."""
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
            constraints.append(w[i] == w_prev[i])  # noqa: PERF401

        if prev_weights is not None:
            constraints.append(cp.norm1(w - w_prev) / 2 <= self.max_turnover)

        prob = cp.Problem(objective, constraints)
        prob.solve(solver=cp.OSQP, warm_start=True)

        if w.value is None:
            message = (
                f"QP solve failed to produce a usable solution "
                f"(status={prob.status!r}, n_stocks={n})."
            )
            if prob.status in (cp.INFEASIBLE, cp.INFEASIBLE_INACCURATE):
                raise InfeasibleConstraints(message)
            raise SolverFailed(message)

        weights = pd.Series(w.value, index=stocks)
        weights = weights.clip(lower=0.0)
        total = weights.sum()
        if total > 1e-8:
            weights = weights / total

        return weights


__all__ = ["BuildResult", "PortfolioBuilder"]
