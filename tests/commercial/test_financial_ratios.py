"""
Tests for financial ratio factors from financial_ratios.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import numpy as np
import pandas as pd
from analysis_v2.factors.commercial.financial_ratios import (
    AverageShareTurnoverQuarterlyFactor,
    NetProfitToTotalOperateRevenueTTMFactor,
    NonCurrentAssetRatioFactor,
    OperatingCostToOperatingRevenueRatioFactor,
    OperatingProfitGrowthRateFactor,
    OperatingProfitToOperatingRevenueFactor,
    OperatingProfitToTotalProfitFactor,
    SaleExpenseToOperatingRevenueFactor,
    SalesGrowthFactor,
    SalesToPriceRatioFactor,
    TotalAssetGrowthRateFactor,
    TotalOperatingCostTTMFactor,
    TotalOperatingRevenuePerShareFactor,
    TotalOperatingRevenuePerShareTTMFactor,
    TotalProfitToCostRatioFactor,
)

from analysis_v2.data.abstract_data_source import DataSourceContext


class MockFactorDataSource:
    """Mock data source providing get_financial / get_valuation / get_stock_daily.

    Returns DataFrames with English column names so that _normalize_income
    etc. pass them through unchanged, and _get_col finds them directly.
    """

    def __init__(self, seed: int = 42):
        self._rng = np.random.default_rng(seed)

    @staticmethod
    def _cumulative(values: np.ndarray) -> np.ndarray:
        result = values.copy()
        for yr in range(3):
            base = yr * 4
            for q in range(1, 4):
                result[base + q] += result[base + q - 1]
        return result

    def get_financial(
        self, symbol: str, table: str = "income", period: str = "quarterly"
    ):
        dates = pd.date_range("2022-03-31", periods=12, freq="QE")
        n = len(dates)
        rng = self._rng

        if table == "income":
            q_rev = rng.uniform(3e9, 8e9, size=n)
            q_cost = q_rev * rng.uniform(0.45, 0.65, size=n)
            q_sale = q_rev * rng.uniform(0.05, 0.15, size=n)

            rev = self._cumulative(q_rev)
            cost = self._cumulative(q_cost)
            sale = self._cumulative(q_sale)
            op = rev - cost - sale
            tp = op * rng.uniform(1.05, 1.25, size=n)
            np_val = tp * rng.uniform(0.75, 0.85, size=n)
            shares = rng.uniform(1e8, 5e9, size=n)

            return pd.DataFrame(
                {
                    "operating_revenue": rev,
                    "total_revenue": rev,
                    "operating_cost": cost,
                    "sale_expense": sale,
                    "operating_profit": op,
                    "total_profit": tp,
                    "net_profit": np_val,
                    "total_shares": shares,
                },
                index=dates,
            )

        if table == "balance":
            ta = rng.uniform(5e10, 1e11, size=n)
            ta = ta - ta[0] + rng.uniform(8e10, 2e11)
            nca = ta * rng.uniform(0.3, 0.6, size=n)
            tl = ta * rng.uniform(0.35, 0.65, size=n)
            te = ta - tl
            eq_parent = te * rng.uniform(0.9, 1.0, size=n)
            ca = ta - nca
            cl = tl * rng.uniform(0.4, 0.7, size=n)
            shares_bs = rng.uniform(1e8, 5e9, size=n)

            return pd.DataFrame(
                {
                    "total_assets": ta,
                    "total_liabilities": tl,
                    "total_equity": te,
                    "equity_parent": eq_parent,
                    "current_assets": ca,
                    "current_liabilities": cl,
                    "non_current_assets": nca,
                    "total_shares": shares_bs,
                },
                index=dates,
            )

        if table == "cashflow":
            q_ocf = rng.uniform(-1e9, 5e9, size=n)
            ocf = self._cumulative(np.abs(q_ocf)) * np.sign(q_ocf)
            return pd.DataFrame(
                {
                    "operating_cash_flow": ocf,
                },
                index=dates,
            )

        return pd.DataFrame()

    def get_valuation(self, symbol: str, end_date: str = None):
        if end_date is None:
            end_date = "2025-12-31"
        dates = pd.date_range("2022-03-31", periods=12, freq="QE")
        n = len(dates)
        rng = self._rng
        price = rng.uniform(10, 50, size=n)
        mcap = price * rng.uniform(1e8, 5e9)
        return pd.DataFrame(
            {
                "market_cap": mcap,
                "pe_ratio": price / rng.uniform(0.3, 3.0),
                "pb_ratio": price / rng.uniform(5, 30),
            },
            index=dates,
        )

    def get_stock_daily(
        self, symbol: str, end_date: str = None, count: int = 300, adjust: str = "qfq"
    ):
        if end_date is None:
            end_date = "2025-12-31"
        dates = pd.date_range(end=pd.Timestamp(end_date), periods=count, freq="B")
        n = len(dates)
        rng = self._rng
        close = np.cumsum(rng.normal(0, 1, n)) + 20
        close = np.maximum(close, 1)
        high = close + np.abs(rng.normal(0, 0.5, n))
        low = close - np.abs(rng.normal(0, 0.5, n))
        volume = rng.uniform(1e5, 1e8, n)
        tr = rng.uniform(0.5, 5.0, n)
        return pd.DataFrame(
            {
                "open": low + rng.uniform(size=n) * (high - low),
                "high": high,
                "low": low,
                "close": close,
                "volume": volume,
                "amount": volume * close,
                "turnover_rate": tr,
            },
            index=dates,
        )


class TestFinancialRatios:
    def setup_method(self):
        self.ds = MockFactorDataSource(seed=42)
        DataSourceContext.set_data_source(self.ds)

    def teardown_method(self):
        DataSourceContext.reset()

    # ── Helper ──────────────────────────────────────────────────────
    def _compute(self, factor_cls, symbol="000001.SZ", end_date="2025-12-31", **kwargs):
        factor = factor_cls()
        return factor.compute(symbol, end_date=end_date, **kwargs)

    # ── 1. OperatingProfitToOperatingRevenueFactor ────────────────
    def test_operating_profit_to_operating_revenue(self):
        result = self._compute(OperatingProfitToOperatingRevenueFactor, count=4)
        assert isinstance(result, pd.Series)
        assert len(result) == 4
        assert result.notna().all()
        assert (result > 0).all()
        assert (result < 1).all()

    # ── 2. OperatingProfitToTotalProfitFactor ─────────────────────
    def test_operating_profit_to_total_profit(self):
        result = self._compute(OperatingProfitToTotalProfitFactor, count=4)
        assert isinstance(result, pd.Series)
        assert len(result) == 4
        assert result.notna().all()
        assert (result > 0).all()

    # ── 3. TotalOperatingRevenuePerShareFactor ────────────────────
    def test_total_operating_revenue_per_share(self):
        result = self._compute(TotalOperatingRevenuePerShareFactor, count=4)
        assert isinstance(result, pd.Series)
        assert len(result) == 4
        assert result.notna().all()
        assert (result > 0).all()

    # ── 4. TotalOperatingRevenuePerShareTTMFactor ────────────────
    def test_total_operating_revenue_per_share_ttm(self):
        result = self._compute(TotalOperatingRevenuePerShareTTMFactor, count=4)
        assert isinstance(result, pd.Series)
        assert len(result) == 4
        assert result.notna().all()
        assert (result > 0).all()

    # ── 5. TotalOperatingCostTTMFactor ────────────────────────────
    def test_total_operating_cost_ttm(self):
        result = self._compute(TotalOperatingCostTTMFactor, count=4)
        assert isinstance(result, pd.Series)
        assert len(result) == 4
        assert result.notna().all()
        assert (result > 0).all()

    # ── 6. OperatingCostToOperatingRevenueRatioFactor ─────────────
    def test_operating_cost_to_operating_revenue_ratio(self):
        result = self._compute(OperatingCostToOperatingRevenueRatioFactor, count=4)
        assert isinstance(result, pd.Series)
        assert len(result) == 4
        assert result.notna().all()
        assert (result > 0).all()
        assert (result < 1).all()

    # ── 7. NetProfitToTotalOperateRevenueTTMFactor ────────────────
    def test_net_profit_to_total_operate_revenue_ttm(self):
        result = self._compute(NetProfitToTotalOperateRevenueTTMFactor, count=4)
        assert isinstance(result, pd.Series)
        assert len(result) == 4
        assert result.notna().all()
        assert (result > 0).all()
        assert (result < 1).all()

    # ── 8. TotalProfitToCostRatioFactor ───────────────────────────
    def test_total_profit_to_cost_ratio(self):
        result = self._compute(TotalProfitToCostRatioFactor, count=4)
        assert isinstance(result, pd.Series)
        assert len(result) == 4
        assert result.notna().all()
        assert (result > 0).all()

    # ── 9. SalesToPriceRatioFactor ────────────────────────────────
    def test_sales_to_price_ratio(self):
        result = self._compute(SalesToPriceRatioFactor, count=4)
        assert isinstance(result, pd.Series)
        assert len(result) == 4
        assert result.notna().all()
        assert (result > 0).all()

    # ── 10. TotalAssetGrowthRateFactor ────────────────────────────
    def test_total_asset_growth_rate(self):
        result = self._compute(TotalAssetGrowthRateFactor, count=4)
        assert isinstance(result, pd.Series)
        assert len(result) == 4
        assert result.notna().all()

    # ── 11. OperatingProfitGrowthRateFactor ───────────────────────
    def test_operating_profit_growth_rate(self):
        result = self._compute(OperatingProfitGrowthRateFactor, count=4)
        assert isinstance(result, pd.Series)
        assert len(result) == 4
        assert result.notna().all()

    # ── 12. SalesGrowthFactor ─────────────────────────────────────
    def test_sales_growth(self):
        result = self._compute(SalesGrowthFactor, count=4)
        assert isinstance(result, pd.Series)
        assert len(result) == 4
        assert result.notna().all()

    # ── 13. NonCurrentAssetRatioFactor ────────────────────────────
    def test_non_current_asset_ratio(self):
        result = self._compute(NonCurrentAssetRatioFactor, count=4)
        assert isinstance(result, pd.Series)
        assert len(result) == 4
        assert result.notna().all()
        assert (result > 0).all()
        assert (result < 1).all()

    # ── 14. SaleExpenseToOperatingRevenueFactor ──────────────────
    def test_sale_expense_to_operating_revenue(self):
        result = self._compute(SaleExpenseToOperatingRevenueFactor, count=4)
        assert isinstance(result, pd.Series)
        assert len(result) == 4
        assert result.notna().all()
        assert (result > 0).all()
        assert (result < 1).all()

    # ── 15. AverageShareTurnoverQuarterlyFactor ──────────────────
    def test_average_share_turnover_quarterly(self):
        result = self._compute(AverageShareTurnoverQuarterlyFactor, count=4)
        assert isinstance(result, pd.Series)
        assert len(result) == 4
        assert result.notna().all()
        assert (result > 0).all()

    # ── Empty case: empty data source ────────────────────────────
    def test_returns_empty_when_data_source_empty(self):
        class EmptyMock:
            def get_financial(self, *args, **kwargs):
                return pd.DataFrame()

            def get_valuation(self, *args, **kwargs):
                return pd.DataFrame()

            def get_stock_daily(self, *args, **kwargs):
                return pd.DataFrame()

        DataSourceContext.set_data_source(EmptyMock())
        factor = OperatingProfitToOperatingRevenueFactor()
        result = factor.compute("000001.SZ", end_date="2025-12-31")
        assert isinstance(result, pd.Series)
        assert result.empty
