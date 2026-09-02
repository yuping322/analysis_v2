"""PortfolioBuilder regression-parity test (T4 判据 7).

T2's ``PortfolioBuilder`` had a fixed 5-constraint interface matching
``portfolio_lab/tests/fixtures/legacy_qp_optimizer.py`` byte-for-byte
(``build(alpha, tradable_mask=..., covariance=..., prev_weights=...,
sector_map=..., benchmark_sector_weights=...)``). T4 replaces that
interface with the ``ConstraintSet``-driven one (``build(alpha, risk_model,
*, benchmark_weights=..., prev_weights=..., tradable=..., ...)``), so this
test translates each random case into the T2-equivalent ``ConstraintSet``
and a degenerate identity-exposure ``RiskModel`` (``B=I``, ``Sigma_f
=covariance``, ``specific_risk=0``) that makes the new factor-structure risk
term collapse exactly to the legacy's dense ``quad_form(w, covariance)`` —
see ``portfolio_fixtures.make_identity_risk_model``. This keeps the
regression guarantee (§5 判据 7: "在 T2 已有的 5 条约束子集上结果不变")
without requiring the legacy fixture or the new builder to share a call
signature.

``sector_map``/``benchmark_sector_weights`` are accepted by the legacy
constructor but were never wired into ``_optimize_cvxpy`` (T3 doc §1 notes
this bug: "签名收 sector_map/benchmark_sector_weights 但 _optimize_cvxpy
从未使用") — so they carry no behavior to reproduce and are dropped here.

``lambda_hhi`` (a ``-lambda_hhi * ||w||_2^2`` diversification penalty) has
no equivalent in ``ConstraintSet``'s objective (§4.5 lists only
alpha/risk/turnover terms) — it is fixed at 0 on both sides for this test.
See the task summary for why this is flagged as a design gap rather than
silently worked around.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from portfolio_lab.portfolio.builder import PortfolioBuilder
from portfolio_lab.portfolio.constraints import ConstraintSet
from portfolio_lab.tests.portfolio_fixtures import make_identity_risk_model
from portfolio_lab.tests.fixtures.legacy_qp_optimizer import LegacyQPOptimizer

N_CASES = 20


def _random_case(seed: int) -> dict:
    """Build one random, feasibility-guaranteed input case.

    ``prev_weights`` is uniform (1/n each) — it always satisfies sum==1,
    the tradable freeze, and (since ``max_single_weight`` is sampled well
    above 1/n) the single-weight cap, so ``w = prev_weights`` is always a
    feasible point and the QP is never infeasible by construction.
    """
    rng = np.random.default_rng(seed)
    n = int(rng.integers(20, 41))
    stocks = [f"S{i:03d}" for i in range(n)]

    alpha = pd.Series(rng.normal(size=n), index=stocks)

    # Random PSD covariance (A @ A.T + ridge), scaled so the risk term
    # doesn't dwarf alpha/turnover terms in the objective.
    a = rng.normal(scale=0.05, size=(n, n))
    covariance = a @ a.T + np.eye(n) * 1e-4

    tradable = pd.Series(rng.random(n) > 0.2, index=stocks)
    prev_weights = pd.Series(np.full(n, 1.0 / n), index=stocks)

    # n in [20, 40] -> 1/n in [0.025, 0.05]; keep the cap comfortably above
    # that so prev_weights (and nearby solutions) stay feasible.
    lambda_risk = float(rng.uniform(0.1, 3.0))
    params = {
        "lambda_risk": lambda_risk,
        "lambda_tc_l1": float(rng.uniform(0.0, 1.0)),
        "lambda_tc_l2": float(rng.uniform(0.0, 1.0)),
        "lambda_hhi": 0.0,  # no ConstraintSet equivalent — fixed at 0, see module docstring
        "max_single_weight": float(rng.uniform(0.08, 0.2)),
        "max_sector_deviation": float(rng.uniform(0.02, 0.1)),
        "max_turnover": float(rng.uniform(0.2, 0.6)),
    }

    return {
        "alpha": alpha,
        "tradable": tradable,
        "covariance": covariance,
        "prev_weights": prev_weights,
        "params": params,
        "lambda_risk": lambda_risk,
    }


CASES = [_random_case(seed) for seed in range(N_CASES)]


@pytest.mark.parametrize("case", CASES, ids=[f"seed{i}" for i in range(N_CASES)])
def test_portfolio_builder_matches_legacy_qp_optimizer(case: dict) -> None:
    legacy = LegacyQPOptimizer(**case["params"])
    legacy_weights = legacy.optimize(
        case["alpha"],
        tradable_mask=case["tradable"],
        covariance=case["covariance"],
        prev_weights=case["prev_weights"],
    )

    stocks = case["alpha"].index
    risk_model = make_identity_risk_model(list(stocks), case["covariance"])
    cs = ConstraintSet(
        abs_stock_cap=case["params"]["max_single_weight"],
        turnover_limit=case["params"]["max_turnover"],
        tc_penalty_l1=case["params"]["lambda_tc_l1"],
        tc_penalty_l2=case["params"]["lambda_tc_l2"],
        risk_aversion=2.0 * case["lambda_risk"],  # utility uses (risk_aversion/2)*risk
    )
    new_weights = (
        PortfolioBuilder(cs)
        .build(
            case["alpha"],
            risk_model,
            prev_weights=case["prev_weights"],
            tradable=case["tradable"],
        )
        .weights
    )

    # atol, not 1e-8: the legacy fixture solves quad_form(w, Sigma) directly
    # while the new builder solves the mathematically equivalent but
    # differently-canonicalized factor-structure expansion (B=I, Sigma_f
    # =Sigma) — same QP, different auxiliary-variable structure handed to
    # OSQP. OSQP's own default convergence tolerance (unchanged on the
    # frozen legacy side: `solver=cp.OSQP, warm_start=True`, no eps_abs/
    # eps_rel override) is ~1e-3 relative, which is what actually bounds
    # how closely two differently-canonicalized-but-equivalent OSQP runs of
    # the *same* strictly-convex QP agree — empirically within ~5e-6 across
    # all 20 cases here, so 1e-4 leaves comfortable margin without loosening
    # past what the shared solver precision can tell apart.
    pd.testing.assert_series_equal(
        legacy_weights.sort_index(),
        new_weights.sort_index(),
        check_exact=False,
        atol=1e-4,
        rtol=0,
    )
