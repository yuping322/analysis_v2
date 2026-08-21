"""T4 判据 5 — 诊断可用: 构造互斥约束，InfeasibleConstraints 的诊断信息要
能指出具体是哪两条约束冲突.

见 ``docs/plans/backend_tasks/T4_portfolio_builder.md`` §3.5/§5 判据 5,
``diagnostics.py::diagnose_infeasibility``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.backtesting.portfolio.builder import PortfolioBuilder
from analysis_v2.backtesting.portfolio.constraints import ConstraintSet
from analysis_v2.core.exceptions import InfeasibleConstraints
from tests.backtesting.portfolio_fixtures import make_risk_model, make_symbols


def test_active_stock_dev_and_industry_override_conflict_are_both_named():
    """A 2-stock industry with a near-zero active-deviation band cannot
    possibly deliver the >=50% active industry overweight the override
    demands (max achievable is ~2*active_stock_dev) — the two constraint
    groups are mathematically incompatible. Both must show up in
    ``diagnostics.conflicts`` since removing *either* one alone restores
    feasibility."""
    n = 20
    symbols = make_symbols(n)
    industry = pd.Series(["IND1"] * 2 + ["IND2"] * (n - 2), index=symbols)
    risk_model = make_risk_model(symbols, industry, n_style=1, seed=7)
    alpha = pd.Series(np.random.default_rng(7).normal(size=n), index=symbols)
    w_bench = pd.Series(np.full(n, 1.0 / n), index=symbols)

    cs = ConstraintSet(
        benchmark="test",
        active_stock_dev=0.001,
        industry_overrides={"IND1": (0.5, 1.0)},
    )
    with pytest.raises(InfeasibleConstraints) as excinfo:
        PortfolioBuilder(cs).build(
            alpha, risk_model, benchmark_weights=w_bench, industry=industry
        )

    diag = excinfo.value.diagnostics
    assert diag is not None
    assert set(diag.conflicts) == {"active_stock_dev", "industry_dev"}
    # each named group's LOO report is present, not just the winners
    report_names = {r.name for r in diag.reports}
    assert {"active_stock_dev", "industry_dev", "budget", "floor_cap"} <= report_names


def test_constituent_min_and_blacklist_of_all_constituents_conflict():
    """constituent_min requires >=90% weight in the benchmark constituents,
    but every constituent is blacklisted — mathematically impossible
    regardless of any other constraint."""
    n = 10
    symbols = make_symbols(n)
    is_constituent = pd.Series([True] * 5 + [False] * 5, index=symbols)
    w_bench = pd.Series(np.where(is_constituent, 0.2, 0.0), index=symbols)
    alpha = pd.Series(np.ones(n), index=symbols)
    industry = pd.Series(["X"] * n, index=symbols)
    risk_model = make_risk_model(symbols, industry, n_style=1, seed=8)

    cs = ConstraintSet(
        benchmark="test",
        constituent_min=0.9,
        blacklist=frozenset(symbols[:5]),
    )
    with pytest.raises(InfeasibleConstraints) as excinfo:
        PortfolioBuilder(cs).build(alpha, risk_model, benchmark_weights=w_bench)

    diag = excinfo.value.diagnostics
    assert set(diag.conflicts) == {"constituent_min", "blacklist"}


def test_diagnostics_notes_flag_deeper_conflicts_when_no_single_group_helps():
    """A genuine 3-way conflict — three groups pin the same scalar variable
    to three different, mutually exclusive values. Dropping any *one* group
    still leaves the other two contradicting each other, so leave-one-out
    must report an empty ``conflicts`` set and explain in ``notes`` that the
    conflict needs more than one group dropped — this is
    ``diagnose_infeasibility``'s fallback path, exercised directly since
    ``ConstraintSet``'s fields don't naturally express a 3-way-only
    conflict."""
    import cvxpy as cp

    from analysis_v2.backtesting.portfolio.diagnostics import diagnose_infeasibility

    x = cp.Variable(1)
    groups = [
        ("pin_to_1", [x == 1]),
        ("pin_to_2", [x == 2]),
        ("pin_to_3", [x == 3]),
    ]
    diag = diagnose_infeasibility(groups, x, cp, {"solver": cp.CLARABEL})
    assert diag.conflicts == ()
    assert diag.notes != ""
    assert {r.name for r in diag.reports} == {"pin_to_1", "pin_to_2", "pin_to_3"}
