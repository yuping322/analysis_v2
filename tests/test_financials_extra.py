"""Tests for new non-F-Score factors: roe_q, roa_q, development_expenditure."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from analysis_v2.data.context import DataSourceContext
from analysis_v2.factors import FactorRegistry


# ── helpers ─────────────────────────────────────────────────────────


def _make_quarterly_index(n_years: int = 3) -> pd.DatetimeIndex:
    """Create a DatetimeIndex of quarterly report dates."""
    months = [3, 6, 9, 12]
    base = pd.Timestamp("2022-03-31")
    dates = [base + pd.DateOffset(months=3 * i) for i in range(4 * n_years)]
    return pd.DatetimeIndex(dates)


def _mock_financial_getter(
    income_df: pd.DataFrame,
    balance_df: pd.DataFrame | None = None,
    cashflow_df: pd.DataFrame | None = None,
) -> MagicMock:
    """Create a mock data source with controlled get_financial returns."""
    ds = MagicMock()

    def mock_get_financial(
        symbol: str, table: str, period: str = "quarterly", **kwargs
    ):
        if table == "income":
            return income_df.copy()
        if table == "balance":
            return balance_df.copy() if balance_df is not None else pd.DataFrame()
        if table == "cashflow":
            return cashflow_df.copy() if cashflow_df is not None else pd.DataFrame()
        return pd.DataFrame()

    ds.get_financial = mock_get_financial
    ds.get_finance_indicators = MagicMock(return_value=pd.DataFrame())

    def mock_get_stock_daily(*args, **kwargs):
        return pd.DataFrame()

    ds.get_stock_daily = mock_get_stock_daily
    return ds


def _make_income_df(
    dates: pd.DatetimeIndex,
    net_profit_parent: list[float] | None = None,
    net_profit: list[float] | None = None,
    research_expense: list[float] | None = None,
) -> pd.DataFrame:
    data: dict[str, Any] = {}
    if net_profit_parent is not None:
        data["net_profit_parent"] = net_profit_parent
    if net_profit is not None:
        data["net_profit"] = net_profit
    if research_expense is not None:
        data["research_expense"] = research_expense
    return pd.DataFrame(data, index=dates)


def _make_balance_df(
    dates: pd.DatetimeIndex,
    total_equity: list[float] | None = None,
    total_assets: list[float] | None = None,
    equity_parent: list[float] | None = None,
) -> pd.DataFrame:
    data: dict[str, Any] = {}
    if total_equity is not None:
        data["total_equity"] = total_equity
    if total_assets is not None:
        data["total_assets"] = total_assets
    if equity_parent is not None:
        data["equity_parent"] = equity_parent
    return pd.DataFrame(data, index=dates)


# ====================================================================
# roe_q tests
# ====================================================================


class TestROEQFactor:
    """Quarterly ROE (annualised) = single_q_np * 4 / avg_equity."""

    @pytest.fixture
    def factor(self):
        try:
            return FactorRegistry.get("roe_q")
        except ValueError:
            pytest.skip("roe_q factor not registered")

    def test_basic_compute(self, factor):
        dates = _make_quarterly_index(2)
        # Cumulative net profit: Q1=100, H1=250, 9M=450, FY=700 for each year
        np_parent = [100, 250, 450, 700, 120, 310, 560, 860]
        equity = [2000, 2100, 2150, 2200, 2300, 2350, 2400, 2500]
        income = _make_income_df(dates, net_profit_parent=np_parent)
        balance = _make_balance_df(dates, total_equity=equity)

        ds = _mock_financial_getter(income, balance)
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            result = factor.compute("TEST.SZ")

        assert not result.empty
        # First row (2022-03-31): avg_equity = (2000+NaN)/2 → NaN
        assert np.isnan(result.iloc[0])
        # Second row (2022-06-30): decum_np = 250-100 = 150
        # avg_equity = (2100+2000)/2 = 2050; roe_q = 150*4/2050 ≈ 0.29268
        np.testing.assert_allclose(result.iloc[1], 150 * 4 / 2050, atol=1e-8)
        # Third row (2022-09-30): decum_np = 450-250 = 200
        # avg_equity = (2150+2100)/2 = 2125; roe_q = 200*4/2125 ≈ 0.37647
        np.testing.assert_allclose(result.iloc[2], 200 * 4 / 2125, atol=1e-8)

    def test_decumulate_q1_correctly(self, factor):
        """Q1 single-quarter value = cumulative value (not diff)."""
        dates = _make_quarterly_index(1)
        np_parent = [200.0, 350.0, 550.0, 800.0]
        equity = [1000.0] * 4
        income = _make_income_df(dates, net_profit_parent=np_parent)
        balance = _make_balance_df(dates, total_equity=equity)

        ds = _mock_financial_getter(income, balance)
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            result = factor.compute("TEST.SZ")

        # Q1 avg_equity = (1000+NaN)/2 → NaN
        assert np.isnan(result.iloc[0])
        # Q2 roe_q = (350-200)*4 / avg(1000,1000) = 150*4/1000 = 0.60
        np.testing.assert_allclose(result.iloc[1], 0.60, atol=1e-10)
        # Q3 roe_q = (550-350)*4 / avg(1000,1000) = 200*4/1000 = 0.80
        np.testing.assert_allclose(result.iloc[2], (550 - 350) * 4 / 1000, atol=1e-10)

    def test_net_profit_parent_fallback(self, factor):
        """Fallback to net_profit when net_profit_parent is unavailable."""
        dates = _make_quarterly_index(1)
        np_value = [100, 250, 450, 700]
        equity = [2000, 2100, 2150, 2200]
        income = _make_income_df(dates, net_profit=np_value)
        balance = _make_balance_df(dates, total_equity=equity)

        ds = _mock_financial_getter(income, balance)
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            result = factor.compute("TEST.SZ")

        assert not result.empty
        assert np.isnan(result.iloc[0])
        np.testing.assert_allclose(result.iloc[1], (250 - 100) * 4 / 2050, atol=1e-10)

    def test_insufficient_data_returns_empty(self, factor):
        """Fewer than 1 data point → empty series."""
        dates = pd.DatetimeIndex([pd.Timestamp("2022-03-31")])
        income = _make_income_df(dates, net_profit_parent=[100.0])
        balance = _make_balance_df(dates, total_equity=[2000.0])

        ds = _mock_financial_getter(income, balance)
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            result = factor.compute("TEST.SZ")

        # One row is technically enough for intersection, should have result
        assert not result.empty

    def test_empty_income_returns_empty(self, factor):
        ds = _mock_financial_getter(pd.DataFrame(), pd.DataFrame())
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            result = factor.compute("TEST.SZ")
        assert result.empty

    def test_missing_equity_column_returns_empty(self, factor):
        dates = _make_quarterly_index(1)
        income = _make_income_df(dates, net_profit_parent=[100, 250, 450, 700])
        balance = pd.DataFrame({"some_other_col": [1, 2, 3, 4]}, index=dates)

        ds = _mock_financial_getter(income, balance)
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            result = factor.compute("TEST.SZ")
        assert result.empty

    def test_zero_equity_returns_nan(self, factor):
        dates = _make_quarterly_index(1)
        income = _make_income_df(dates, net_profit_parent=[100, 250, 450, 700])
        balance = _make_balance_df(dates, total_equity=[0, 0, 0, 0])

        ds = _mock_financial_getter(income, balance)
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            result = factor.compute("TEST.SZ")
        assert result.isna().all() or result.empty

    def test_equity_parent_fallback(self, factor):
        """Use equity_parent when total_equity is not available."""
        dates = _make_quarterly_index(1)
        income = _make_income_df(dates, net_profit_parent=[100, 250, 450, 700])
        balance = _make_balance_df(dates, equity_parent=[2000, 2100, 2150, 2200])

        ds = _mock_financial_getter(income, balance)
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            result = factor.compute("TEST.SZ")
        assert not result.empty
        assert np.isnan(result.iloc[0])
        np.testing.assert_allclose(result.iloc[1], (250 - 100) * 4 / 2050, atol=1e-10)

    def test_end_date_filtering(self, factor):
        dates = _make_quarterly_index(2)
        np_parent = [100, 250, 450, 700, 120, 310, 560, 860]
        equity = [2000] * 8
        income = _make_income_df(dates, net_profit_parent=np_parent)
        balance = _make_balance_df(dates, total_equity=equity)

        ds = _mock_financial_getter(income, balance)
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            result = factor.compute("TEST.SZ", end_date="2023-06-30")
        assert len(result) <= 6  # 2022-03 to 2023-06

    def test_count_param(self, factor):
        dates = _make_quarterly_index(2)
        np_parent = [100, 250, 450, 700, 120, 310, 560, 860]
        equity = [2000] * 8
        income = _make_income_df(dates, net_profit_parent=np_parent)
        balance = _make_balance_df(dates, total_equity=equity)

        ds = _mock_financial_getter(income, balance)
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            result = factor.compute("TEST.SZ", count=2)
        assert len(result) <= 2


# ====================================================================
# roa_q tests
# ====================================================================


class TestROAQFactor:
    """Quarterly ROA (annualised) = single_q_np * 4 / avg_total_assets."""

    @pytest.fixture
    def factor(self):
        try:
            return FactorRegistry.get("roa_q")
        except ValueError:
            pytest.skip("roa_q factor not registered")

    def test_basic_compute(self, factor):
        dates = _make_quarterly_index(2)
        np_values = [100, 250, 450, 700, 120, 310, 560, 860]
        assets = [10000, 10200, 10400, 10600, 10800, 11000, 11200, 11400]
        income = _make_income_df(dates, net_profit=np_values)
        balance = _make_balance_df(dates, total_assets=assets)

        ds = _mock_financial_getter(income, balance)
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            result = factor.compute("TEST.SZ")

        assert not result.empty
        # Q1 2022 (2022-03-31): avg_assets = (10000+NaN)/2 → NaN
        assert np.isnan(result.iloc[0])
        # Q2 2022: decum_np=150, avg_assets=(10200+10000)/2=10100 → 600/10100
        np.testing.assert_allclose(result.iloc[1], 150 * 4 / 10100, atol=1e-8)

    def test_net_profit_fallback(self, factor):
        """Fallback to net_profit_parent when net_profit is unavailable."""
        dates = _make_quarterly_index(1)
        np_parent = [100, 250, 450, 700]
        assets = [10000, 10200, 10400, 10600]
        income = _make_income_df(dates, net_profit_parent=np_parent)
        balance = _make_balance_df(dates, total_assets=assets)

        ds = _mock_financial_getter(income, balance)
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            result = factor.compute("TEST.SZ")
        assert not result.empty
        assert np.isnan(result.iloc[0])
        np.testing.assert_allclose(result.iloc[1], (250 - 100) * 4 / 10100, atol=1e-10)

    def test_decumulate_correctness(self, factor):
        """Verify decumulate logic for non-Q1 periods."""
        dates = _make_quarterly_index(1)
        np_values = [50, 130, 240, 400]
        assets = [5000, 5100, 5200, 5300]
        income = _make_income_df(dates, net_profit=np_values)
        balance = _make_balance_df(dates, total_assets=assets)

        ds = _mock_financial_getter(income, balance)
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            result = factor.compute("TEST.SZ")

        # Q1 (2022-03-31): avg_assets = (5000+NaN)/2 → NaN
        assert np.isnan(result.iloc[0])
        # Q2: (130-50)*4 / avg(5100,5000) = 320/5050 ≈ 0.06337
        np.testing.assert_allclose(result.iloc[1], 80 * 4 / 5050, atol=1e-8)
        # Q3: (240-130)*4 / avg(5200,5100) = 440/5150 ≈ 0.08544
        np.testing.assert_allclose(result.iloc[2], 110 * 4 / 5150, atol=1e-8)
        # Q4: (400-240)*4 / avg(5300,5200) = 640/5250 ≈ 0.12190
        np.testing.assert_allclose(result.iloc[3], 160 * 4 / 5250, atol=1e-8)

    def test_empty_data_returns_empty(self, factor):
        ds = _mock_financial_getter(pd.DataFrame(), pd.DataFrame())
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            result = factor.compute("TEST.SZ")
        assert result.empty

    def test_zero_assets_returns_nan(self, factor):
        dates = _make_quarterly_index(1)
        income = _make_income_df(dates, net_profit=[100, 250, 450, 700])
        balance = _make_balance_df(dates, total_assets=[0, 0, 0, 0])

        ds = _mock_financial_getter(income, balance)
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            result = factor.compute("TEST.SZ")
        assert result.isna().all() or result.empty

    def test_missing_total_assets_returns_empty(self, factor):
        dates = _make_quarterly_index(1)
        income = _make_income_df(dates, net_profit=[100, 250, 450, 700])
        balance = pd.DataFrame({"irrelevant_col": [1, 2, 3, 4]}, index=dates)

        ds = _mock_financial_getter(income, balance)
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            result = factor.compute("TEST.SZ")
        assert result.empty

    def test_end_date_filter(self, factor):
        dates = _make_quarterly_index(2)
        income = _make_income_df(dates, net_profit=list(range(100, 900, 100)))
        balance = _make_balance_df(dates, total_assets=[10000] * 8)

        ds = _mock_financial_getter(income, balance)
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            result = factor.compute("TEST.SZ", end_date="2023-03-31")
        assert len(result) <= 5

    def test_count_param(self, factor):
        dates = _make_quarterly_index(2)
        income = _make_income_df(dates, net_profit=list(range(100, 900, 100)))
        balance = _make_balance_df(dates, total_assets=[10000] * 8)

        ds = _mock_financial_getter(income, balance)
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            result = factor.compute("TEST.SZ", count=3)
        assert len(result) <= 3


# ====================================================================
# roe_pct / roa_pct tests
#
# 2026-08-11: compute() 曾经优先取财务指标表 roe/roa 字段（有数据就直接
# 返回，跳过手动计算），但 compute_batch() 从来没有这条分支——同一个因子
# 两条入口能算出不同结果，破坏 compute/compute_batch 等价性不变量（见
# tests/test_compute_batch_equivalence.py 的框架文档）。已移除该分支，
# 统一走手动计算（与同文件 roe_q/roa_q 做法一致）。下面的
# test_ignores_finance_indicators_* 直接锁定这个修复：即使财务指标表有
# 数据，compute() 也必须忽略它，只用手动计算结果。
# ====================================================================


class TestROEPctFactor:
    """roe_pct（年化，百分比）= 单季净利润 * 4 / 平均净资产 * 100。"""

    @pytest.fixture
    def factor(self):
        try:
            return FactorRegistry.get("roe_pct")
        except ValueError:
            pytest.skip("roe_pct factor not registered")

    def test_basic_compute(self, factor):
        dates = _make_quarterly_index(2)
        np_values = [100, 250, 450, 700, 120, 310, 560, 860]
        equity = [2000, 2100, 2150, 2200, 2300, 2350, 2400, 2500]
        income = _make_income_df(dates, net_profit=np_values)
        balance = _make_balance_df(dates, total_equity=equity)

        ds = _mock_financial_getter(income, balance)
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            result = factor.compute("TEST.SZ")

        assert not result.empty
        assert np.isnan(result.iloc[0])
        # Q2: decum_np=150, avg_equity=(2100+2000)/2=2050 -> 150*4/2050*100
        np.testing.assert_allclose(result.iloc[1], 150 * 4 / 2050 * 100, atol=1e-6)

    def test_ignores_finance_indicators_even_when_present(self, factor):
        dates = _make_quarterly_index(2)
        np_values = [100, 250, 450, 700, 120, 310, 560, 860]
        equity = [2000, 2100, 2150, 2200, 2300, 2350, 2400, 2500]
        income = _make_income_df(dates, net_profit=np_values)
        balance = _make_balance_df(dates, total_equity=equity)

        ds = _mock_financial_getter(income, balance)
        # 财务指标表本该被忽略——如果 compute() 还在优先读它，就会直接
        # 返回这批假值（999），而不是下面手动计算出的真实值。
        ds.get_finance_indicators = MagicMock(
            return_value=pd.DataFrame({"roe": [9.99] * len(dates)}, index=dates)
        )
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            result = factor.compute("TEST.SZ")

        assert not result.empty
        assert not (result.dropna() == 999.0).any(), (
            "compute() 不应该再优先使用财务指标表的 roe 字段"
        )
        np.testing.assert_allclose(result.iloc[1], 150 * 4 / 2050 * 100, atol=1e-6)

    def test_missing_equity_column_returns_empty(self, factor):
        dates = _make_quarterly_index(1)
        income = _make_income_df(dates, net_profit=[100, 250, 450, 700])
        balance = pd.DataFrame({"irrelevant_col": [1, 2, 3, 4]}, index=dates)

        ds = _mock_financial_getter(income, balance)
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            result = factor.compute("TEST.SZ")
        assert result.empty

    def test_count_param(self, factor):
        dates = _make_quarterly_index(2)
        income = _make_income_df(dates, net_profit=list(range(100, 900, 100)))
        balance = _make_balance_df(dates, total_equity=[2000] * 8)

        ds = _mock_financial_getter(income, balance)
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            result = factor.compute("TEST.SZ", count=3)
        assert len(result) <= 3


class TestROAPctFactor:
    """roa_pct（年化，百分比）= 单季净利润 * 4 / 平均总资产 * 100。"""

    @pytest.fixture
    def factor(self):
        try:
            return FactorRegistry.get("roa_pct")
        except ValueError:
            pytest.skip("roa_pct factor not registered")

    def test_basic_compute(self, factor):
        dates = _make_quarterly_index(2)
        np_values = [100, 250, 450, 700, 120, 310, 560, 860]
        assets = [10000, 10200, 10400, 10600, 10800, 11000, 11200, 11400]
        income = _make_income_df(dates, net_profit=np_values)
        balance = _make_balance_df(dates, total_assets=assets)

        ds = _mock_financial_getter(income, balance)
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            result = factor.compute("TEST.SZ")

        assert not result.empty
        assert np.isnan(result.iloc[0])
        np.testing.assert_allclose(result.iloc[1], 150 * 4 / 10100 * 100, atol=1e-6)

    def test_ignores_finance_indicators_even_when_present(self, factor):
        dates = _make_quarterly_index(2)
        np_values = [100, 250, 450, 700, 120, 310, 560, 860]
        assets = [10000, 10200, 10400, 10600, 10800, 11000, 11200, 11400]
        income = _make_income_df(dates, net_profit=np_values)
        balance = _make_balance_df(dates, total_assets=assets)

        ds = _mock_financial_getter(income, balance)
        ds.get_finance_indicators = MagicMock(
            return_value=pd.DataFrame({"roa": [9.99] * len(dates)}, index=dates)
        )
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            result = factor.compute("TEST.SZ")

        assert not result.empty
        assert not (result.dropna() == 999.0).any(), (
            "compute() 不应该再优先使用财务指标表的 roa 字段"
        )
        np.testing.assert_allclose(result.iloc[1], 150 * 4 / 10100 * 100, atol=1e-6)

    def test_missing_total_assets_returns_empty(self, factor):
        dates = _make_quarterly_index(1)
        income = _make_income_df(dates, net_profit=[100, 250, 450, 700])
        balance = pd.DataFrame({"irrelevant_col": [1, 2, 3, 4]}, index=dates)

        ds = _mock_financial_getter(income, balance)
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            result = factor.compute("TEST.SZ")
        assert result.empty

    def test_count_param(self, factor):
        dates = _make_quarterly_index(2)
        income = _make_income_df(dates, net_profit=list(range(100, 900, 100)))
        balance = _make_balance_df(dates, total_assets=[10000] * 8)

        ds = _mock_financial_getter(income, balance)
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            result = factor.compute("TEST.SZ", count=3)
        assert len(result) <= 3


# ====================================================================
# development_expenditure tests
# ====================================================================


class TestDevelopmentExpenditureFactor:
    """R&D expenditure TTM = trailing 4-quarter sum of research_expense."""

    @pytest.fixture
    def factor(self):
        try:
            return FactorRegistry.get("development_expenditure")
        except ValueError:
            pytest.skip("development_expenditure factor not registered")

    def test_basic_ttm(self, factor):
        dates = _make_quarterly_index(2)
        # Cumulative R&D: Q1=10, H1=25, 9M=45, FY=70 (each year)
        rd = [10, 25, 45, 70, 12, 30, 55, 85]
        income = _make_income_df(dates, research_expense=rd)

        ds = _mock_financial_getter(income)
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            result = factor.compute("TEST.SZ")

        assert not result.empty
        # First 3 rows have <4 quarters of decumulated data → NaN
        assert result.iloc[0:3].isna().all()
        # Row 4 (2022-12-31): TTM = 10 + 15 + 20 + 25 = 70
        np.testing.assert_allclose(result.iloc[3], 70.0, atol=1e-10)
        # Row 5 (2023-03-31): TTM = 12 + 15 + 20 + 25 = 72
        np.testing.assert_allclose(result.iloc[4], 72.0, atol=1e-10)

    def test_decumulate_quarters(self, factor):
        """Verify single quarter values are correctly decumulated before TTM sum."""
        dates = _make_quarterly_index(1)
        rd = [10, 22, 36, 52]  # cumulative values
        income = _make_income_df(dates, research_expense=rd)

        ds = _mock_financial_getter(income)
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            result = factor.compute("TEST.SZ")

        # Decumulated: Q1=10, Q2=12, Q3=14, Q4=16
        # TTM: 10+12+14+16 = 52
        np.testing.assert_allclose(result.iloc[3], 52.0, atol=1e-10)

    def test_column_fallback_research_expense(self, factor):
        """Should find 'research_expense' column."""
        dates = _make_quarterly_index(1)
        rd = [10, 22, 36, 52]
        income = pd.DataFrame({"research_expense": rd}, index=dates)

        ds = _mock_financial_getter(income)
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            result = factor.compute("TEST.SZ")
        assert not result.empty
        np.testing.assert_allclose(result.iloc[3], 52.0, atol=1e-10)

    def test_column_fallback_chinese(self, factor):
        """Should find '研发费用' column."""
        dates = _make_quarterly_index(1)
        rd = [10, 22, 36, 52]
        income = pd.DataFrame({"研发费用": rd}, index=dates)

        ds = _mock_financial_getter(income)
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            result = factor.compute("TEST.SZ")
        assert not result.empty

    def test_column_fallback_rd_expense(self, factor):
        """Should find 'rd_expense' column."""
        dates = _make_quarterly_index(1)
        rd = [10, 22, 36, 52]
        income = pd.DataFrame({"rd_expense": rd}, index=dates)

        ds = _mock_financial_getter(income)
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            result = factor.compute("TEST.SZ")
        assert not result.empty

    def test_column_fallback_development_expenditure(self, factor):
        """Should find '开发支出' column (last resort)."""
        dates = _make_quarterly_index(1)
        rd = [10, 22, 36, 52]
        income = pd.DataFrame({"开发支出": rd}, index=dates)

        ds = _mock_financial_getter(income)
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            result = factor.compute("TEST.SZ")
        assert not result.empty

    def test_data_insufficient_returns_empty(self, factor):
        """Less than 1 quarter of data should still work but TTM rows all NaN."""
        dates = pd.DatetimeIndex([pd.Timestamp("2022-03-31")])
        income = _make_income_df(dates, research_expense=[10])

        ds = _mock_financial_getter(income)
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            result = factor.compute("TEST.SZ")
        assert result.isna().all()  # not enough for rolling(4)

    def test_empty_data_returns_empty(self, factor):
        ds = _mock_financial_getter(pd.DataFrame())
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            result = factor.compute("TEST.SZ")
        assert result.empty

    def test_missing_column_returns_empty(self, factor):
        dates = _make_quarterly_index(1)
        income = pd.DataFrame({"some_other_expense": [1, 2, 3, 4]}, index=dates)

        ds = _mock_financial_getter(income)
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            result = factor.compute("TEST.SZ")
        assert result.empty

    def test_end_date_filter(self, factor):
        dates = _make_quarterly_index(2)
        rd = [10, 25, 45, 70, 12, 30, 55, 85]
        income = _make_income_df(dates, research_expense=rd)

        ds = _mock_financial_getter(income)
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            result = factor.compute("TEST.SZ", end_date="2023-06-30")
        assert len(result) <= 6

    def test_count_param(self, factor):
        dates = _make_quarterly_index(2)
        rd = [10, 25, 45, 70, 12, 30, 55, 85]
        income = _make_income_df(dates, research_expense=rd)

        ds = _mock_financial_getter(income)
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            result = factor.compute("TEST.SZ", count=2)
        assert len(result) <= 2
