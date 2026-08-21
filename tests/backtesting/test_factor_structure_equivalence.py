"""T4 判据 2 — 因子结构展开的正确性保证.

n=200（此时稠密 quad_form(w, Sigma) 仍算得动）时，两种写法求解同一个问题：

    dense:    quad_form(w, B @ Sigma_f @ B.T + diag(delta**2))
    expanded: translate.factor_risk_expr(w, B, Sigma_f, delta, cp)  # O(n*k)

断言两者的最优解逐元素差 < 1e-6（见
``docs/plans/backend_tasks/T4_portfolio_builder.md`` §5 判据 2 — 这是"因子
结构展开没有偷偷改变问题"的正确性保证，不是可选优化）。
"""

from __future__ import annotations

import cvxpy as cp
import numpy as np
import pytest

from analysis_v2.backtesting.portfolio.translate import factor_risk_expr

N = 200
K = 40
TOLERANCE = 1e-6


@pytest.fixture(scope="module")
def synthetic_factor_data():
    rng = np.random.default_rng(42)
    B = rng.normal(size=(N, K))
    A = rng.normal(scale=0.02, size=(K, K))
    Sigma_f = A @ A.T + np.eye(K) * 1e-6
    delta = rng.uniform(0.01, 0.05, size=N)
    alpha = rng.normal(size=N)
    w_prev = np.full(N, 1.0 / N)
    return B, Sigma_f, delta, alpha, w_prev


def _solve(objective_risk_term, alpha, w_prev, n):
    w = cp.Variable(n)
    objective = cp.Maximize(
        alpha @ w - 0.5 * objective_risk_term(w) - 0.1 * cp.norm1(w - w_prev)
    )
    constraints = [w >= 0, cp.sum(w) == 1, w <= 0.05]
    prob = cp.Problem(objective, constraints)
    prob.solve(solver=cp.CLARABEL)
    assert prob.status == "optimal"
    return w.value


def test_dense_and_expanded_risk_terms_solve_to_the_same_weights(synthetic_factor_data):
    B, Sigma_f, delta, alpha, w_prev = synthetic_factor_data
    Sigma_dense = B @ Sigma_f @ B.T + np.diag(delta**2)

    w_dense = _solve(
        lambda w: cp.quad_form(w, cp.psd_wrap(Sigma_dense)), alpha, w_prev, N
    )
    w_expanded = _solve(
        lambda w: factor_risk_expr(w, B, Sigma_f, delta, cp), alpha, w_prev, N
    )

    max_diff = np.max(np.abs(w_dense - w_expanded))
    assert max_diff < TOLERANCE, (
        f"dense vs. factor-expanded weights differ by {max_diff}"
    )


def test_expanded_form_is_much_cheaper_asymptotically():
    """Sanity check on the complexity claim itself: O(n*k) << O(n^2) for the
    sizes T4 targets (not a timing assertion — that's the scale test's job;
    this just checks the element counts the docstring's arithmetic claims)."""
    n, k = 4000, 40
    dense_elements = n * n
    expanded_elements = n * k + k * k
    assert dense_elements / expanded_elements > 90
