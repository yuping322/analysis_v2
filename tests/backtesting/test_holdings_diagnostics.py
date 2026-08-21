"""Tests for the T10 持仓结构诊断八项
(``docs/plans/backend_tasks/T10_attribution.md`` §3.3)。

用合成 Provider 快照（轻量假 `ReadableStore`，与 `tests/data/providers/
_store.py::ReadableStore` docstring 建议的注入方式一致）驱动真实的
`IndexWeights` / `MultiIndustry` 查询路径，而不是绕过 Provider 直接拼数字
——判据 4/5 都要求诊断产出经过真实的 Provider 语义（as-of 精确匹配等）。
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from analysis_v2.backtesting.holdings_diagnostics import (
    benchmark_membership_distribution,
    broad_bucket_fit,
    compute_holdings_diagnostics,
    industry_distribution_deviation,
    style_exposure_timeseries,
)
from analysis_v2.data.providers import IndexWeights, MultiIndustry
from analysis_v2.factors.risk_model.model import RiskModel

SYMBOLS = [f"S{i:03d}" for i in range(10)]
DATES = pd.date_range("2026-04-06", periods=5, freq="B")
INDEX_MEMBERS = SYMBOLS[:6]  # 前 6 支属于 csi300 成分
INDUSTRY_OF = {s: ("ind_1" if i % 2 == 0 else "ind_2") for i, s in enumerate(SYMBOLS)}
INDEX_CODE = "csi300"
RESOLVED_INDEX_CODE = "000300.SH"


class _FakeStore:
    """`ReadableStore` 协议的轻量假实现，只按 `where` 做精确 mask 过滤。"""

    def __init__(self, tables: dict[str, pd.DataFrame]) -> None:
        self._tables = tables

    def read(
        self,
        table: str,
        where: dict[str, Any] | None = None,
        columns: list[str] | None = None,
        order_by: list[str] | None = None,
        limit: int | None = None,
        partition_value: str | None = None,
    ) -> pd.DataFrame:
        df = self._tables.get(table, pd.DataFrame())
        if df.empty or not where:
            return df
        mask = pd.Series(True, index=df.index)
        for k, v in where.items():
            mask &= df[k].astype(str) == str(v)
        return df[mask].reset_index(drop=True)


def _build_store() -> _FakeStore:
    stock_info = pd.DataFrame(
        {
            "symbol": SYMBOLS,
            "list_date": [pd.Timestamp("2015-01-01")] * len(SYMBOLS),
            "delist_date": [pd.NaT] * len(SYMBOLS),
            "fetch_date": [DATES[0].strftime("%Y-%m-%d")] * len(SYMBOLS),
        }
    )

    index_rows = [
        {
            "index_code": RESOLVED_INDEX_CODE,
            "date": d.strftime("%Y-%m-%d"),
            "symbol": s,
            "weight": 1.0 / len(INDEX_MEMBERS),
        }
        for d in DATES
        for s in INDEX_MEMBERS
    ]
    index_weight = pd.DataFrame(index_rows)

    industry_rows = [
        {
            "symbol": s,
            "industry_l1": INDUSTRY_OF[s],
            "industry_l2": INDUSTRY_OF[s],
            "industry_l3": INDUSTRY_OF[s],
            "fetch_date": d.strftime("%Y-%m-%d"),
        }
        for d in DATES
        for s in SYMBOLS
    ]
    industry = pd.DataFrame(industry_rows)

    return _FakeStore(
        {"stock_info": stock_info, "index_weight": index_weight, "industry": industry}
    )


@pytest.fixture
def benchmark_provider() -> IndexWeights:
    return IndexWeights(store=_build_store())


@pytest.fixture
def industry_provider() -> MultiIndustry:
    return MultiIndustry(scheme="sw", store=_build_store())


def _replicating_weights() -> pd.DataFrame:
    """完全复制基准（csi300）成分权重的组合：只持有指数成分，权重相同。"""
    row = {
        s: (1.0 / len(INDEX_MEMBERS) if s in INDEX_MEMBERS else 0.0) for s in SYMBOLS
    }
    return pd.DataFrame([row] * len(DATES), index=DATES)


def _general_weights(seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for _ in DATES:
        w = rng.dirichlet(np.ones(len(SYMBOLS)))
        rows.append(dict(zip(SYMBOLS, w, strict=True)))
    return pd.DataFrame(rows, index=DATES)


def _risk_models() -> dict[pd.Timestamp, RiskModel]:
    style_factors = ["value", "momentum"]
    rng = np.random.default_rng(1)
    models = {}
    for d in DATES:
        exposures = pd.DataFrame(
            rng.normal(0, 1, (len(SYMBOLS), len(style_factors))),
            index=SYMBOLS,
            columns=style_factors,
        )
        factor_cov = pd.DataFrame(
            np.eye(len(style_factors)) * 1e-4,
            index=style_factors,
            columns=style_factors,
        )
        specific_risk = pd.Series(0.02, index=SYMBOLS)
        factor_returns = pd.Series(
            rng.normal(0, 0.01, len(style_factors)), index=style_factors
        )
        models[d] = RiskModel(
            date=d,
            exposures=exposures,
            factor_cov=factor_cov,
            specific_risk=specific_risk,
            factor_returns=factor_returns,
        )
    return models


# ── 成分内外分布 ─────────────────────────────────────────────────────
def test_benchmark_membership_distribution_sums_to_portfolio_total(benchmark_provider):
    weights = _general_weights(seed=1)
    result = benchmark_membership_distribution(weights, benchmark_provider, INDEX_CODE)
    assert not result.isna().any().any()
    assert (result["in"] + result["out"]).sub(weights.sum(axis=1)).abs().max() < 1e-9


# ── 宽基桶权重拟合度 ──────────────────────────────────────────────────
def test_broad_bucket_fit_near_zero_for_full_replication(benchmark_provider):
    weights = _replicating_weights()
    fit = broad_bucket_fit(weights, benchmark_provider, INDEX_CODE)
    assert not fit.isna().any()
    assert fit.abs().max() < 1e-9


def test_broad_bucket_fit_nonzero_for_divergent_portfolio(benchmark_provider):
    # 组合完全反着来：只持有指数外的股票 -> in/out 比例与基准（100% in）
    # 偏离到底，拟合度显著大于 0。
    off_index = [s for s in SYMBOLS if s not in INDEX_MEMBERS]
    row = {s: (1.0 / len(off_index) if s in off_index else 0.0) for s in SYMBOLS}
    weights = pd.DataFrame([row] * len(DATES), index=DATES)
    fit = broad_bucket_fit(weights, benchmark_provider, INDEX_CODE)
    assert not fit.isna().any()
    assert fit.min() > 0.1


# ── 行业分布与偏离 ────────────────────────────────────────────────────
def test_industry_distribution_deviation_no_nan_and_sums_match(industry_provider):
    port = _general_weights(seed=2)
    bench = _replicating_weights()
    result = industry_distribution_deviation(port, bench, industry_provider, level=1)
    assert not result.empty
    assert (
        not result[["portfolio_weight", "benchmark_weight", "deviation"]]
        .isna()
        .any()
        .any()
    )
    for d in DATES:
        sub = result[result["date"] == d]
        assert sub["portfolio_weight"].sum() == pytest.approx(1.0, abs=1e-9)
        assert sub["deviation"].sum() == pytest.approx(
            sub["portfolio_weight"].sum() - sub["benchmark_weight"].sum(), abs=1e-9
        )


# ── 风格暴露时序 ──────────────────────────────────────────────────────
def test_style_exposure_timeseries_no_nan():
    port = _general_weights(seed=3)
    bench = _replicating_weights()
    active = port.sub(bench, fill_value=0.0)
    risk_models = _risk_models()
    result = style_exposure_timeseries(active, risk_models, ["value", "momentum"])
    assert len(result) == len(DATES)
    assert not result.isna().any().any()


# ── 全部八项一次性产出，无 NaN ────────────────────────────────────────
def test_compute_holdings_diagnostics_all_eight_no_nan(
    benchmark_provider, industry_provider
):
    port = _general_weights(seed=4)
    bench = _replicating_weights()
    rng = np.random.default_rng(5)
    market_cap = pd.DataFrame(
        rng.uniform(1e8, 1e11, (len(DATES), len(SYMBOLS))), index=DATES, columns=SYMBOLS
    )

    return_dates = pd.date_range("2026-01-05", periods=80, freq="B")
    # 确定性构造：前 20 天超额为负（制造一次回撤），之后持续正超额直至
    # 创新高 -> 保证第 7 项（超额修复天数）在本场景下不是 nan（T0 语义：
    # 一直没恢复才是 nan，本测试要覆盖"确实恢复了"的分支）。
    benchmark_returns = pd.Series(0.0005, index=return_dates)
    portfolio_returns = benchmark_returns.copy()
    portfolio_returns.iloc[:20] -= 0.006
    portfolio_returns.iloc[20:] += 0.004

    diagnostics = compute_holdings_diagnostics(
        portfolio_weights=port,
        benchmark_weights=bench,
        market_cap=market_cap,
        portfolio_returns=portfolio_returns,
        benchmark_returns=benchmark_returns,
        benchmark_provider=benchmark_provider,
        industry_provider=industry_provider,
        risk_models=_risk_models(),
        style_factors=["value", "momentum"],
        index_code=INDEX_CODE,
    )

    assert not diagnostics.market_cap_tiers.isna().any().any()
    assert not diagnostics.benchmark_membership.isna().any().any()
    assert not diagnostics.broad_bucket_fit.isna().any()
    assert (
        not diagnostics.industry_distribution[
            ["portfolio_weight", "benchmark_weight", "deviation"]
        ]
        .isna()
        .any()
        .any()
    )
    assert not diagnostics.style_exposure.isna().any().any()
    assert not diagnostics.effective_holdings.isna().any()
    assert not pd.isna(diagnostics.excess_recovery_days)
    assert not pd.isna(diagnostics.excess_win_rate_monthly)
    assert not pd.isna(diagnostics.excess_win_rate_weekly)
    assert diagnostics.effective_holdings.gt(0).all()


def test_compute_holdings_diagnostics_recovery_days_is_finite_when_recovered():
    """专项验证第 7 项在"确实恢复过"的场景下不是 NaN（T0 语义：未恢复才是 nan）。"""
    dates = pd.date_range("2026-01-05", periods=40, freq="B")
    # 前 10 天超额下跌，之后持续正超额直至新高 -> 一定会恢复
    strat = pd.Series(0.0, index=dates)
    bench = pd.Series(0.0, index=dates)
    strat.iloc[:10] = -0.01
    strat.iloc[10:] = 0.01
    from analysis_v2.backtesting.metrics import calculate_excess_recovery_days

    days = calculate_excess_recovery_days(strat, bench)
    assert not pd.isna(days)
    assert days > 0
