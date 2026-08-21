"""T4 判据 1 — ConstraintSet 逐条约束翻译正确性.

每个字段一个用例，且构造**已知最优解**（不是只检查约束满足）：给一个凸问题
一个可以提前手算出来的最优点，断言求解结果逼近它。见
``docs/plans/backend_tasks/T4_portfolio_builder.md`` §5 判据 1/§6.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.backtesting.portfolio.builder import PortfolioBuilder
from analysis_v2.backtesting.portfolio.constraints import ConstraintSet
from analysis_v2.core.exceptions import InfeasibleConstraints
from analysis_v2.factors.risk_model.model import RiskModel
from tests.backtesting.portfolio_fixtures import (
    make_industry,
    make_risk_model,
    make_symbols,
)

ATOL = 1e-4


def _flat_risk_model(symbols: list[str], n_style: int = 1) -> RiskModel:
    """A risk model with zero cross-sectional signal (all exposures 0,
    tiny uniform specific risk) — the risk term is then (numerically) flat
    across any feasible point with equal specific risk, so the optimizer's
    choice is driven purely by alpha + the constraint being tested, which is
    what lets each case below predict its optimum by hand."""
    n = len(symbols)
    B = pd.DataFrame(
        np.zeros((n, n_style)),
        index=symbols,
        columns=[f"style_{i}" for i in range(n_style)],
    )
    Sigma_f = pd.DataFrame(np.eye(n_style) * 1e-8, index=B.columns, columns=B.columns)
    specific_risk = pd.Series(1e-6, index=symbols)
    return RiskModel(
        date=pd.Timestamp("2026-01-01"),
        exposures=B,
        factor_cov=Sigma_f,
        specific_risk=specific_risk,
    )


def test_active_stock_dev_binds_every_name_to_the_deviation_cap():
    """Uniform alpha (no reason to prefer one name over another) + a tight
    active-deviation band around an equal-weight benchmark: the only
    feasible, alpha-maximizing point under `sum(w)=1` is w = w_bench exactly
    (any deviation from equal weight in one name must be offset elsewhere,
    and since alpha is flat that offset has zero benefit but the same risk
    cost) — so the known optimum is w == w_bench."""
    n = 10
    symbols = make_symbols(n)
    w_bench = pd.Series(np.full(n, 1.0 / n), index=symbols)
    alpha = pd.Series(np.full(n, 1.0), index=symbols)  # flat: no name preferred
    cs = ConstraintSet(benchmark="test", active_stock_dev=0.02, risk_aversion=1000.0)
    result = PortfolioBuilder(cs).build(
        alpha, _flat_risk_model(symbols), benchmark_weights=w_bench
    )
    assert result.status == "optimal"
    pd.testing.assert_series_equal(
        result.weights, w_bench, atol=ATOL, check_names=False
    )


def test_abs_stock_cap_scalar_binds_the_top_alpha_names_to_the_cap():
    """cap=0.05 with n=30 (cap*n=1.5 > 1): with a strictly monotone alpha
    ranking, the QP optimum long-only maximizing linear alpha subject only
    to an individual cap and the budget is: fill the highest-alpha names up
    to the cap until the budget is exhausted (a fractional knapsack) — a
    closed form we can compute directly and compare against."""
    n = 30
    symbols = make_symbols(n)
    alpha = pd.Series(np.arange(n, dtype=float), index=symbols)  # S00029 highest
    cap = 0.05
    cs = ConstraintSet(abs_stock_cap=cap, risk_aversion=1e-6)
    result = PortfolioBuilder(cs).build(alpha, _flat_risk_model(symbols))
    assert result.status == "optimal"

    # Closed-form fractional-knapsack optimum: fill from the top down.
    order = alpha.sort_values(ascending=False).index
    expected = pd.Series(0.0, index=symbols)
    remaining = 1.0
    for sym in order:
        take = min(cap, remaining)
        expected[sym] = take
        remaining -= take
        if remaining <= 1e-12:
            break
    pd.testing.assert_series_equal(
        result.weights.reindex(symbols), expected, atol=ATOL, check_names=False
    )


def test_abs_stock_cap_series_supports_tiered_caps():
    """Per-symbol cap (market-cap tiering, e.g. Longqi's product line) —
    verify the Series form is honored per-symbol, not just the scalar path."""
    n = 5
    symbols = make_symbols(n)
    alpha = pd.Series(np.full(n, 1.0), index=symbols)
    cap = pd.Series([0.5, 0.3, 0.3, 0.3, 0.3], index=symbols)
    cs = ConstraintSet(abs_stock_cap=cap, risk_aversion=1e-6)
    result = PortfolioBuilder(cs).build(alpha, _flat_risk_model(symbols))
    assert result.status == "optimal"
    assert (result.weights <= cap + 1e-6).all()
    assert abs(result.weights.sum() - 1.0) < 1e-6


def test_style_bounds_caps_active_style_exposure():
    """Single style factor, exposure = symbol rank (0..n-1). Active exposure
    is bᵀa; with a symmetric benchmark and a bound s, the optimizer will
    push the active exposure to exactly +s in the direction alpha favors
    (alpha here is aligned with the style itself, so the bound binds)."""
    n = 10
    symbols = make_symbols(n)
    exposure = pd.Series(np.linspace(-1, 1, n), index=symbols)
    B = pd.DataFrame({"style_0": exposure})
    Sigma_f = pd.DataFrame([[1e-4]], index=["style_0"], columns=["style_0"])
    specific_risk = pd.Series(1e-6, index=symbols)
    risk_model = RiskModel(
        date=pd.Timestamp("2026-01-01"),
        exposures=B,
        factor_cov=Sigma_f,
        specific_risk=specific_risk,
    )
    alpha = exposure.copy()  # alpha rewards the same direction as the style
    w_bench = pd.Series(np.full(n, 1.0 / n), index=symbols)
    bound = 0.3
    cs = ConstraintSet(
        benchmark="test", style_bounds=bound, risk_aversion=1e-6, active_stock_dev=1.0
    )
    result = PortfolioBuilder(cs).build(alpha, risk_model, benchmark_weights=w_bench)
    assert result.status == "optimal"
    active_exposure = float(exposure @ (result.weights - w_bench))
    assert active_exposure == pytest.approx(bound, abs=1e-3)


def test_industry_dev_bounds_active_industry_weight():
    """Two industries, alpha entirely favors IND_A: with industry_dev=d the
    active weight of IND_A is capped at +d (and IND_B at -d, since active
    weights sum to 0 with a 2-industry partition covering the whole
    universe)."""
    n = 10
    symbols = make_symbols(n)
    industry = pd.Series(["A"] * 5 + ["B"] * 5, index=symbols)
    alpha = pd.Series([1.0] * 5 + [0.0] * 5, index=symbols)
    w_bench = pd.Series(np.full(n, 1.0 / n), index=symbols)
    d = 0.1
    cs = ConstraintSet(
        benchmark="test", industry_dev=d, risk_aversion=1e-6, active_stock_dev=1.0
    )
    risk_model = make_risk_model(symbols, industry, n_style=1, seed=1)
    result = PortfolioBuilder(cs).build(
        alpha, risk_model, benchmark_weights=w_bench, industry=industry
    )
    assert result.status == "optimal"
    active_a = float((result.weights - w_bench)[industry == "A"].sum())
    assert active_a == pytest.approx(d, abs=1e-3)


def test_industry_overrides_take_priority_over_industry_dev():
    """industry_dev=1.0 generally (loose), but IND_A is overridden to a
    *tighter* band (0.0, 0.05) — since B has no override it stays bound only
    by the loose default, so if the override on A were ignored (falling back
    to the loose default) A could swing much further than 0.05. The
    optimizer hitting exactly 0.05 proves the override — not the default —
    is what's binding A."""
    n = 10
    symbols = make_symbols(n)
    industry = pd.Series(["A"] * 5 + ["B"] * 5, index=symbols)
    alpha = pd.Series([1.0] * 5 + [0.0] * 5, index=symbols)
    w_bench = pd.Series(np.full(n, 1.0 / n), index=symbols)
    cs = ConstraintSet(
        benchmark="test",
        industry_dev=1.0,
        industry_overrides={"A": (0.0, 0.05)},
        risk_aversion=1e-6,
        active_stock_dev=1.0,
    )
    risk_model = make_risk_model(symbols, industry, n_style=1, seed=1)
    result = PortfolioBuilder(cs).build(
        alpha, risk_model, benchmark_weights=w_bench, industry=industry
    )
    assert result.status == "optimal"
    active_a = float((result.weights - w_bench)[industry == "A"].sum())
    assert active_a == pytest.approx(0.05, abs=1e-3)


def test_constituent_min_forces_minimum_benchmark_coverage():
    """Alpha entirely favors the 3 non-constituent names; constituent_min
    forces at least `theta` of the budget into the 7 constituent names —
    the optimum puts exactly `theta` into constituents (spread arbitrarily
    among them since alpha is flat there) and `1-theta` into the
    non-constituents."""
    n = 10
    symbols = make_symbols(n)
    is_constituent = pd.Series([True] * 7 + [False] * 3, index=symbols)
    w_bench = pd.Series(np.where(is_constituent, 1.0 / 7, 0.0), index=symbols)
    alpha = pd.Series(np.where(is_constituent, 0.0, 1.0), index=symbols)
    theta = 0.8
    cs = ConstraintSet(benchmark="test", constituent_min=theta, risk_aversion=1e-6)
    result = PortfolioBuilder(cs).build(
        alpha, _flat_risk_model(symbols), benchmark_weights=w_bench
    )
    assert result.status == "optimal"
    coverage = float(result.weights[is_constituent].sum())
    assert coverage == pytest.approx(theta, abs=1e-3)
    assert float(result.weights[~is_constituent].sum()) == pytest.approx(
        1 - theta, abs=1e-3
    )


def test_bucket_fit_bounds_bucket_weight_deviation_from_benchmark():
    n = 10
    symbols = make_symbols(n)
    buckets = pd.Series(["B1"] * 5 + ["B2"] * 5, index=symbols)
    w_bench = pd.Series(np.full(n, 1.0 / n), index=symbols)
    alpha = pd.Series([1.0] * 5 + [0.0] * 5, index=symbols)  # favors B1
    beta = 0.1
    cs = ConstraintSet(benchmark="test", bucket_fit=beta, risk_aversion=1e-6)
    result = PortfolioBuilder(cs).build(
        alpha, _flat_risk_model(symbols), benchmark_weights=w_bench, buckets=buckets
    )
    assert result.status == "optimal"
    bucket1_weight = float(result.weights[buckets == "B1"].sum())
    bench_bucket1 = float(w_bench[buckets == "B1"].sum())
    assert bucket1_weight - bench_bucket1 == pytest.approx(beta, abs=1e-3)


def test_turnover_limit_caps_one_way_turnover():
    n = 10
    symbols = make_symbols(n)
    prev = pd.Series(np.full(n, 1.0 / n), index=symbols)
    alpha = pd.Series(
        [1.0] * 5 + [0.0] * 5, index=symbols
    )  # wants to move toward first 5
    tau = 0.05
    cs = ConstraintSet(turnover_limit=tau, risk_aversion=1e-6)
    result = PortfolioBuilder(cs).build(
        alpha, _flat_risk_model(symbols), prev_weights=prev
    )
    assert result.status == "optimal"
    turnover = float((result.weights - prev).abs().sum() / 2)
    assert turnover == pytest.approx(tau, abs=1e-3)


def test_frozen_non_tradable_keeps_prior_weight_exactly():
    n = 6
    symbols = make_symbols(n)
    prev = pd.Series([0.3, 0.2, 0.1, 0.1, 0.15, 0.15], index=symbols)
    tradable = pd.Series([False, False, True, True, True, True], index=symbols)
    alpha = pd.Series(np.arange(n, dtype=float), index=symbols)
    cs = ConstraintSet(risk_aversion=1e-6)
    result = PortfolioBuilder(cs).build(
        alpha, _flat_risk_model(symbols), prev_weights=prev, tradable=tradable
    )
    assert result.status == "optimal"
    frozen = ~tradable
    pd.testing.assert_series_equal(
        result.weights[frozen], prev[frozen], atol=1e-6, check_names=False
    )


def test_blacklist_forces_zero_weight():
    n = 6
    symbols = make_symbols(n)
    alpha = pd.Series(np.full(n, 1.0), index=symbols)
    blacklist = frozenset({symbols[0], symbols[2]})
    cs = ConstraintSet(blacklist=blacklist, risk_aversion=1e-6)
    result = PortfolioBuilder(cs).build(alpha, _flat_risk_model(symbols))
    assert result.status == "optimal"
    assert result.weights[list(blacklist)].abs().max() < 1e-6
    assert abs(result.weights.sum() - 1.0) < 1e-6


def test_mcap_bounds_excludes_out_of_band_names():
    n = 6
    symbols = make_symbols(n)
    mcap = pd.Series([5e8, 50e8, 500e8, 5000e8, 50e8, 50e8], index=symbols)
    alpha = pd.Series(np.full(n, 1.0), index=symbols)
    cs = ConstraintSet(mcap_bounds=(20e8, 1000e8), risk_aversion=1e-6)
    result = PortfolioBuilder(cs).build(alpha, _flat_risk_model(symbols), mcap=mcap)
    assert result.status == "optimal"
    excluded = mcap[(mcap < 20e8) | (mcap > 1000e8)].index
    assert result.weights[excluded].abs().max() < 1e-6
    assert abs(result.weights.sum() - 1.0) < 1e-6


def test_abs_stock_floor_lower_bounds_every_weight():
    """allow_short + a negative floor: the optimizer can now short down to
    `floor`, so with alpha punishing a name it should hit the floor exactly
    (in a low-risk-aversion, high budget-slack setting)."""
    n = 6
    symbols = make_symbols(n)
    alpha = pd.Series([-1.0, 1.0, 1.0, 1.0, 1.0, 1.0], index=symbols)
    floor = -0.1
    cs = ConstraintSet(
        allow_short=True, abs_stock_floor=floor, abs_stock_cap=1.0, risk_aversion=1e-6
    )
    result = PortfolioBuilder(cs).build(alpha, _flat_risk_model(symbols))
    assert result.status == "optimal"
    assert result.weights[symbols[0]] == pytest.approx(floor, abs=1e-3)
    assert (result.weights >= floor - 1e-6).all()


def test_te_target_caps_active_risk():
    """TE target with a nontrivial factor structure: the optimizer should
    push active risk right up to (not past) the te_target budget when alpha
    keeps rewarding more active exposure."""
    n = 20
    symbols = make_symbols(n)
    industry = make_industry(symbols, n_industries=3, seed=5)
    risk_model = make_risk_model(symbols, industry, n_style=5, seed=5)
    w_bench = pd.Series(np.full(n, 1.0 / n), index=symbols)
    alpha = pd.Series(np.arange(n, dtype=float), index=symbols)
    te = 0.02
    cs = ConstraintSet(benchmark="test", te_target=te, active_stock_dev=1.0)
    result = PortfolioBuilder(cs).build(alpha, risk_model, benchmark_weights=w_bench)
    assert result.status == "optimal"

    from analysis_v2.backtesting.portfolio.translate import factor_risk_expr

    a = (result.weights - w_bench).to_numpy()
    B = risk_model.exposures.reindex(symbols).to_numpy()
    Sigma_f = risk_model.factor_cov.to_numpy()
    delta = risk_model.specific_risk.reindex(symbols).to_numpy()
    realized_te2 = float(a @ B @ Sigma_f @ B.T @ a + np.sum((delta * a) ** 2))
    assert realized_te2 == pytest.approx(te**2, rel=0.05)


def test_alpha_max_objective_requires_te_target():
    n = 5
    symbols = make_symbols(n)
    alpha = pd.Series(np.full(n, 1.0), index=symbols)
    cs = ConstraintSet(benchmark="test", objective="alpha_max")
    with pytest.raises(ValueError, match="te_target"):
        PortfolioBuilder(cs).build(
            alpha,
            _flat_risk_model(symbols),
            benchmark_weights=pd.Series(np.full(n, 1.0 / n), index=symbols),
        )


def test_sharpe_objective_solves_with_and_without_te_target():
    n = 8
    symbols = make_symbols(n)
    alpha = pd.Series(np.arange(n, dtype=float), index=symbols)
    risk_model = _flat_risk_model(symbols)
    for te in (None, 0.05):
        cs = ConstraintSet(objective="sharpe", te_target=te, abs_stock_cap=0.3)
        result = PortfolioBuilder(cs).build(alpha, risk_model)
        assert result.status == "optimal"
        assert abs(result.weights.sum() - 1.0) < 1e-6
