"""PortfolioBuilder tests, including the T2 behavior-equivalence parity
test against the pre-T2 QPOptimizer implementation.

The parity test is the acceptance bar for T2 (see
``docs/plans/backend_tasks/T2_qp_descent.md`` §6): 20 parametrized random
(alpha, Sigma, prev_weights, tradable_mask, sector_map,
benchmark_sector_weights) inputs, asserting the migrated
``PortfolioBuilder`` produces weights matching the frozen legacy reference
implementation (``tests/fixtures/legacy_qp_optimizer.py``) to within 1e-8.
Keep this test in the repo — it is the regression guard for T4.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.backtesting.portfolio.builder import PortfolioBuilder
from tests.fixtures.legacy_qp_optimizer import LegacyQPOptimizer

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

    sector_labels = [f"SEC{i}" for i in range(5)]
    sector_map = pd.Series(rng.choice(sector_labels, size=n), index=stocks)
    benchmark_sector_weights = pd.Series(rng.dirichlet(np.ones(5)), index=sector_labels)

    # n in [20, 40] -> 1/n in [0.025, 0.05]; keep the cap comfortably above
    # that so prev_weights (and nearby solutions) stay feasible.
    params = {
        "lambda_risk": float(rng.uniform(0.1, 3.0)),
        "lambda_tc_l1": float(rng.uniform(0.0, 1.0)),
        "lambda_tc_l2": float(rng.uniform(0.0, 1.0)),
        "lambda_hhi": float(rng.uniform(0.0, 0.5)),
        "max_single_weight": float(rng.uniform(0.08, 0.2)),
        "max_sector_deviation": float(rng.uniform(0.02, 0.1)),
        "max_turnover": float(rng.uniform(0.2, 0.6)),
    }

    return {
        "alpha": alpha,
        "tradable_mask": tradable,
        "covariance": covariance,
        "prev_weights": prev_weights,
        "sector_map": sector_map,
        "benchmark_sector_weights": benchmark_sector_weights,
        "params": params,
    }


CASES = [_random_case(seed) for seed in range(N_CASES)]


@pytest.mark.parametrize("case", CASES, ids=[f"seed{i}" for i in range(N_CASES)])
def test_portfolio_builder_matches_legacy_qp_optimizer(case: dict) -> None:
    legacy = LegacyQPOptimizer(**case["params"])
    new = PortfolioBuilder(**case["params"])

    legacy_weights = legacy.optimize(
        case["alpha"],
        tradable_mask=case["tradable_mask"],
        covariance=case["covariance"],
        prev_weights=case["prev_weights"],
        sector_map=case["sector_map"],
        benchmark_sector_weights=case["benchmark_sector_weights"],
    )
    new_weights = new.build(
        case["alpha"],
        tradable_mask=case["tradable_mask"],
        covariance=case["covariance"],
        prev_weights=case["prev_weights"],
        sector_map=case["sector_map"],
        benchmark_sector_weights=case["benchmark_sector_weights"],
    ).weights

    pd.testing.assert_series_equal(
        legacy_weights.sort_index(),
        new_weights.sort_index(),
        check_exact=False,
        atol=1e-8,
        rtol=0,
    )
