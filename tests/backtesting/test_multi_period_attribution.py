"""Tests for the T10 日频超额多期归因链
(``docs/plans/backend_tasks/T10_attribution.md``).

判据 1（归因恒等式）是本任务最重要的正确性验证：各期各项 Carino 调整后
贡献之和必须等于总超额（几何累积），误差 < 1e-8。判据 2/3 用构造出的
已知答案的合成组合验证单期分解与 Pure Alpha 口径。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.backtesting.attribution import (
    AttributionPeriod,
    decompose_excess_period,
    link_multi_period_attribution,
)

_IDENTITY_TOLERANCE = 1e-8


def _synthetic_periods(
    n_periods: int = 12,
    n_symbols: int = 10,
    style_factors: tuple[str, ...] = ("value", "momentum"),
    industry_factors: tuple[str, ...] = ("ind_A", "ind_B"),
    seed: int = 0,
    with_cost: bool = True,
) -> list[AttributionPeriod]:
    """构造已知风格暴露 + 因子收益 + 特异收益的合成多期场景。

    每期个股收益按 ``r_i = B_i · f_t + s_i`` 精确合成（B 静态、f/s/权重
    逐日变化），这样单期恒等式与手算完全对得上，同时给多期链接一个非
    平凡（组合/基准收益逐日变化）的测试场景。
    """
    rng = np.random.default_rng(seed)
    symbols = [f"S{i:03d}" for i in range(n_symbols)]
    all_factors = list(style_factors) + list(industry_factors)

    # 静态暴露矩阵：风格因子用连续值，行业哑变量用 0/1（每只股票属于
    # 恰好一个行业）。
    exposures = pd.DataFrame(index=symbols, columns=all_factors, dtype=float)
    for f in style_factors:
        exposures[f] = rng.normal(0, 1, n_symbols)
    industry_assignment = rng.integers(0, len(industry_factors), n_symbols)
    for j, f in enumerate(industry_factors):
        exposures[f] = (industry_assignment == j).astype(float)

    dates = pd.date_range("2026-01-05", periods=n_periods, freq="B")

    periods = []
    for date in dates:
        factor_return = pd.Series(
            rng.normal(0, 0.01, len(all_factors)), index=all_factors
        )
        specific_return = pd.Series(rng.normal(0, 0.02, n_symbols), index=symbols)
        stock_return = exposures.to_numpy() @ factor_return.to_numpy() + (
            specific_return.to_numpy()
        )
        stock_return = pd.Series(stock_return, index=symbols)

        port_raw = rng.dirichlet(np.ones(n_symbols))
        bench_raw = rng.dirichlet(np.ones(n_symbols) * 2)  # 更均匀，模拟基准
        portfolio_weight = pd.Series(port_raw, index=symbols)
        benchmark_weight = pd.Series(bench_raw, index=symbols)

        cost = float(rng.uniform(0.0002, 0.0015)) if with_cost else 0.0

        period = decompose_excess_period(
            date=date,
            portfolio_weight=portfolio_weight,
            benchmark_weight=benchmark_weight,
            stock_return=stock_return,
            exposures=exposures,
            factor_return=factor_return,
            style_factors=list(style_factors),
            industry_factors=list(industry_factors),
            cost=cost,
        )
        periods.append(period)

    return periods


# ── 判据 1: 归因恒等式（最重要）──────────────────────────────────────
def test_identity_holds_across_periods():
    periods = _synthetic_periods()
    result = link_multi_period_attribution(periods)

    assert result.identity_error < _IDENTITY_TOLERANCE

    reconstructed = (
        sum(result.linked_style_contributions.values())
        + sum(result.linked_industry_contributions.values())
        + result.linked_specific_contribution
        + result.linked_cost_contribution
    )
    assert reconstructed == pytest.approx(result.total_excess_net, abs=1e-8)


def test_identity_holds_with_zero_cost():
    periods = _synthetic_periods(with_cost=False)
    result = link_multi_period_attribution(periods)
    assert result.identity_error < _IDENTITY_TOLERANCE
    # 无成本时 net == gross
    assert result.total_excess_net == pytest.approx(
        result.total_excess_gross, abs=1e-10
    )


def test_identity_holds_single_period():
    periods = _synthetic_periods(n_periods=1)
    result = link_multi_period_attribution(periods)
    assert result.identity_error < _IDENTITY_TOLERANCE
    # 单期时 Carino 缩放系数恒为 1，链接后贡献应与单期原始贡献相等
    p = periods[0]
    assert result.linked_specific_contribution == pytest.approx(
        p.specific_contribution, abs=1e-10
    )


def test_identity_holds_many_periods_larger_universe():
    periods = _synthetic_periods(n_periods=60, n_symbols=40, seed=7)
    result = link_multi_period_attribution(periods)
    assert result.identity_error < _IDENTITY_TOLERANCE


def test_link_multi_period_attribution_empty_input():
    result = link_multi_period_attribution([])
    assert result.identity_error == 0.0
    assert result.total_excess_net == 0.0
    assert np.isnan(result.pure_alpha_ratio_net)


# ── 判据 2: 单期分解正确性（与手算一致）────────────────────────────────
def test_single_period_matches_hand_calculation():
    symbols = ["A", "B", "C"]
    exposures = pd.DataFrame(
        {
            "value": [1.0, -1.0, 0.0],
            "ind_1": [1.0, 0.0, 1.0],
            "ind_2": [0.0, 1.0, 0.0],
        },
        index=symbols,
    )
    factor_return = pd.Series({"value": 0.02, "ind_1": 0.01, "ind_2": -0.005})

    portfolio_weight = pd.Series({"A": 0.5, "B": 0.3, "C": 0.2})
    benchmark_weight = pd.Series({"A": 0.3, "B": 0.3, "C": 0.4})
    active = portfolio_weight - benchmark_weight  # A:+0.2, B:0, C:-0.2

    # 手算：specific returns 已知
    specific = pd.Series({"A": 0.01, "B": -0.02, "C": 0.005})
    stock_return = (exposures @ factor_return) + specific

    period = decompose_excess_period(
        date=pd.Timestamp("2026-03-02"),
        portfolio_weight=portfolio_weight,
        benchmark_weight=benchmark_weight,
        stock_return=stock_return,
        exposures=exposures,
        factor_return=factor_return,
        style_factors=["value"],
        industry_factors=["ind_1", "ind_2"],
        cost=0.001,
    )

    # 手算 active exposure: value = 0.2*1 + 0*(-1) + (-0.2)*0 = 0.2
    expected_style = {"value": 0.2 * 0.02}
    # ind_1: 0.2*1 + 0*0 + (-0.2)*1 = 0.0 -> 贡献 0
    # ind_2: 0.2*0 + 0*1 + (-0.2)*0 = 0.0 -> 贡献 0
    expected_industry = {"ind_1": 0.0, "ind_2": 0.0}
    expected_specific = float((active * specific).sum())

    assert period.style_contributions["value"] == pytest.approx(
        expected_style["value"], abs=1e-12
    )
    for name, val in expected_industry.items():
        assert period.industry_contributions[name] == pytest.approx(val, abs=1e-12)
    assert period.specific_contribution == pytest.approx(expected_specific, abs=1e-10)

    expected_excess_gross = float((active * stock_return).sum())
    assert period.excess_gross == pytest.approx(expected_excess_gross, abs=1e-10)
    assert period.excess_net == pytest.approx(expected_excess_gross - 0.001, abs=1e-10)

    # 单期恒等式
    total = (
        sum(period.style_contributions.values())
        + sum(period.industry_contributions.values())
        + period.specific_contribution
    )
    assert total == pytest.approx(period.excess_gross, abs=1e-10)


def test_missing_exposure_symbol_absorbed_into_specific():
    """风险模型没覆盖到的 symbol：暴露按 0 处理，收益仍完整计入超额，
    因此被特异收益残差吸收，不会静默丢失（模块 docstring 承诺的行为）。"""
    portfolio_weight = pd.Series({"A": 0.6, "B": 0.4})
    benchmark_weight = pd.Series({"A": 0.5, "B": 0.5})
    stock_return = pd.Series({"A": 0.03, "B": -0.01})
    # exposures 只覆盖 A，B 完全没有风险模型快照
    exposures = pd.DataFrame({"value": [2.0]}, index=["A"])
    factor_return = pd.Series({"value": 0.01})

    period = decompose_excess_period(
        date=pd.Timestamp("2026-03-03"),
        portfolio_weight=portfolio_weight,
        benchmark_weight=benchmark_weight,
        stock_return=stock_return,
        exposures=exposures,
        factor_return=factor_return,
        style_factors=["value"],
        industry_factors=[],
    )
    active = portfolio_weight - benchmark_weight
    expected_style = float(active["A"] * 2.0 * 0.01)  # B 的暴露按 0 处理
    assert period.style_contributions["value"] == pytest.approx(
        expected_style, abs=1e-12
    )
    total = sum(period.style_contributions.values()) + period.specific_contribution
    assert total == pytest.approx(period.excess_gross, abs=1e-12)


# ── 判据 3: Pure Alpha 边界测试 ─────────────────────────────────────────
def test_pure_alpha_ratio_near_100_pct_for_pure_specific_portfolio():
    """风格/行业暴露全为 0 的合成组合，Pure Alpha 占比应 ≈ 100%。"""
    rng = np.random.default_rng(42)
    symbols = [f"S{i}" for i in range(6)]
    dates = pd.date_range("2026-02-02", periods=8, freq="B")
    style_factors = ["value"]
    industry_factors = ["ind_1"]

    exposures = pd.DataFrame(
        0.0, index=symbols, columns=style_factors + industry_factors
    )  # 全 0 暴露

    periods = []
    for date in dates:
        factor_return = pd.Series(
            {"value": rng.normal(0, 0.02), "ind_1": rng.normal(0, 0.02)}
        )
        specific_return = pd.Series(rng.normal(0, 0.015, len(symbols)), index=symbols)
        stock_return = specific_return  # 全部来自特异收益（暴露为 0）

        portfolio_weight = pd.Series(
            rng.dirichlet(np.ones(len(symbols))), index=symbols
        )
        benchmark_weight = pd.Series(
            rng.dirichlet(np.ones(len(symbols))), index=symbols
        )

        periods.append(
            decompose_excess_period(
                date=date,
                portfolio_weight=portfolio_weight,
                benchmark_weight=benchmark_weight,
                stock_return=stock_return,
                exposures=exposures,
                factor_return=factor_return,
                style_factors=style_factors,
                industry_factors=industry_factors,
                cost=0.0,  # 无成本，net == gross，比例应干净地 ≈ 100%
            )
        )

    result = link_multi_period_attribution(periods)
    assert result.identity_error < _IDENTITY_TOLERANCE
    assert result.pure_alpha_ratio_net == pytest.approx(1.0, abs=1e-6)
    assert result.pure_alpha_ratio_gross == pytest.approx(1.0, abs=1e-6)
    # 风格/行业贡献确实是 0（不是碰巧约掉）
    assert result.linked_style_contributions["value"] == pytest.approx(0.0, abs=1e-12)
    assert result.linked_industry_contributions["ind_1"] == pytest.approx(
        0.0, abs=1e-12
    )
