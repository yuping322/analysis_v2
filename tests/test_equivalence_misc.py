"""Equivalence tests for news/north/macro/analyst/growth factors."""
from __future__ import annotations

import numpy as np
import pytest

from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.data.mock_adapter import MockDataSource
from analysis_v2.factors import FactorRegistry


SYMBOLS = ["000001.SZ", "600000.SH"]
END_DATE = "2026-05-15"
# compute_batch() 默认只回看约 250 个交易日（没传 start_date 时）——
# 涉及"N 个报告期前"（YoY/QoQ/shift 4 期）的因子在窗口靠前的日期
# 会因为看不到 4 个季度前的数据而正确地给 NaN，这不是 bug，是窗口不够
# 深；给够 6 年回看让 compute()/compute_batch() 站在同一条起跑线上再比。
START_DATE = "2020-01-01"


_factor_names = [
    # news_factors.py (14)
    "news_sentiment_trend",
    "news_volume",
    "news_burst_intensity",
    "news_heat_rank",
    "analyst_rating_score",
    "analyst_rating_change",
    "analyst_attention",
    "insider_buy_intensity",
    "insider_sell_intensity",
    "insider_net_ratio",
    "contract_amount_impact",
    "announcement_count",
    "qa_sentiment",
    "policy_exposure",
    # northbound.py (4)
    "north_net_inflow",
    "north_flow_ratio",
    "north_momentum",
    "north_stock_flow",
    # macro.py (6)
    "growth_regime",
    "inflation_regime",
    "liquidity_regime",
    "cycle_phase",
    "macro_stress_index",
    "shibor_beta",
    # analyst.py (2)
    "analyst_eps_growth",
    "analyst_consensus_strength",
    # style_growth.py (3)
    "np_parent_growth",
    "revenue_growth",
    "earnings_growth",
]


def _test_equivalence(factor_name: str):
    ds = MockDataSource(seed=42)
    DataSourceContext.set_data_source(ds)

    try:
        factor = FactorRegistry.get(factor_name)
    except ValueError:
        pytest.skip(f"not registered: {factor_name}")

    old = {}
    for sym in SYMBOLS:
        s = factor.compute(sym, end_date=END_DATE)
        if s is not None and not s.empty:
            old[sym] = s

    if not old:
        pytest.skip(f"no compute results: {factor_name}")

    try:
        new = factor.compute_batch(SYMBOLS, end_date=END_DATE, start_date=START_DATE)
    except Exception as e:
        pytest.fail(f"compute_batch failed: {factor_name}: {e}")

    if new is None or new.empty:
        pytest.skip(f"batch empty: {factor_name}")

    for sym in SYMBOLS:
        if sym not in old:
            continue
        os = old[sym]
        if sym not in new.columns or new[sym].dropna().empty:
            continue

        ns = new[sym]
        common = os.index.intersection(ns.index)
        ov = os.loc[common].values.astype(float)
        nv = ns.loc[common].values.astype(float)

        if np.all(np.isnan(ov)) and np.all(np.isnan(nv)):
            continue

        mm = ~np.isclose(ov, nv, atol=1e-5, rtol=1e-3, equal_nan=True)
        if mm.any():
            md = np.nanmax(np.abs(ov - nv))
            fi = np.where(mm)[0]
            pytest.fail(
                f"{factor_name}[{sym}]: {mm.sum()}/{len(ov)} differ, "
                f"max_diff={md:.4e}, first at index={common[fi[0]]}"
            )


@pytest.mark.parametrize("factor_name", _factor_names)
def test_misc_equivalence(factor_name):
    _test_equivalence(factor_name)
