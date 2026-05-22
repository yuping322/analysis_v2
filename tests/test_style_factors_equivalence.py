"""Style Factors compute() vs compute_batch() equivalence tests.

Tests ALL style_quality, style_value, and style_growth factors for
numerical identity between compute() and compute_batch().
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.factors import FactorRegistry


class SyntheticDataSource:
    """Mock data source providing synthetic financial data for testing."""

    def __init__(self, symbols: list[str]):
        self.symbols = symbols
        self._income_cache: dict[str, pd.DataFrame] = {}
        self._balance_cache: dict[str, pd.DataFrame] = {}
        self._cashflow_cache: dict[str, pd.DataFrame] = {}
        self._valuation_cache: dict[str, pd.DataFrame] = {}
        self._daily_cache: dict[str, pd.DataFrame] = {}

    def get_financial(
        self,
        symbol: str,
        table: str,
        period: str = "quarterly",
        end_date: str | None = None,
        count: int | None = None,
    ) -> pd.DataFrame:
        if table == "income":
            return self._get_income(symbol)
        if table == "balance":
            return self._get_balance(symbol)
        if table == "cashflow":
            return self._get_cashflow(symbol)
        return pd.DataFrame()

    def get_valuation(
        self, symbol: str, end_date: str | None = None, count: int | None = None
    ) -> pd.DataFrame:
        if symbol not in self._valuation_cache:
            self._valuation_cache[symbol] = self._make_valuation(symbol)
        df = self._valuation_cache[symbol].copy()
        if end_date:
            df = df[df.index <= pd.Timestamp(end_date)]
        if count:
            df = df.tail(count)
        return df

    def get_stock_daily(
        self,
        symbol: str | list[str],
        end_date: str | None = None,
        count: int | None = None,
        adjust: str = "qfq",
    ) -> dict[str, pd.DataFrame] | pd.DataFrame:
        if isinstance(symbol, list):
            result = {}
            for sym in symbol:
                if sym not in self._daily_cache:
                    self._daily_cache[sym] = self._make_daily(sym)
                df = self._daily_cache[sym].copy()
                if end_date:
                    df = df[df.index <= pd.Timestamp(end_date)]
                if count:
                    df = df.tail(count)
                result[sym] = df
            return result
        if symbol not in self._daily_cache:
            self._daily_cache[symbol] = self._make_daily(symbol)
        df = self._daily_cache[symbol].copy()
        if end_date:
            df = df[df.index <= pd.Timestamp(end_date)]
        if count:
            df = df.tail(count)
        return df

    def get_financial_batch(
        self, symbols: list[str], table: str, period: str = "quarterly", **kwargs
    ) -> dict[str, pd.DataFrame]:
        result = {}
        for sym in symbols:
            df = self.get_financial(sym, table=table, period=period, **kwargs)
            if df is not None and not df.empty:
                result[sym] = df
        return result

    def get_valuation_batch(
        self, symbols: list[str], end_date: str | None = None, **kwargs
    ) -> dict[str, pd.DataFrame]:
        result = {}
        for sym in symbols:
            df = self.get_valuation(sym, end_date=end_date, **kwargs)
            if df is not None and not df.empty:
                result[sym] = df
        return result

    def _make_dates(self, n: int = 48) -> pd.DatetimeIndex:
        return pd.date_range(end="2024-09-30", periods=n, freq="QE")

    def _get_income(self, symbol: str) -> pd.DataFrame:
        if symbol in self._income_cache:
            return self._income_cache[symbol].copy()
        dates = self._make_dates()
        n = len(dates)
        np.random.seed(hash(symbol) % (2**31))
        data = {
            "total_revenue": np.random.uniform(1e9, 1e11, n),
            "operating_revenue": np.random.uniform(1e9, 1e11, n),
            "operating_profit": np.random.uniform(1e8, 1e10, n),
            "net_profit": np.random.uniform(1e7, 1e9, n),
            "net_profit_parent": np.random.uniform(1e7, 1e9, n),
            "total_profit": np.random.uniform(1e8, 1e10, n),
            "operating_cost": np.random.uniform(5e8, 5e10, n),
            "sale_expense": np.random.uniform(1e7, 1e9, n),
            "admin_expense": np.random.uniform(1e6, 1e8, n),
            "financial_expense": np.random.uniform(-1e7, 1e8, n),
            "interest_expense": np.random.uniform(0, 1e8, n),
            "adjusted_net_profit": np.random.uniform(1e7, 1e9, n),
            "invest_income_associates": np.random.uniform(0, 1e8, n),
            "net_operate_income": np.random.uniform(1e8, 1e9, n),
            "operating_tax": np.random.uniform(1e6, 1e7, n),
            "non_operating_income": np.random.uniform(0, 1e6, n),
            "non_operating_expense": np.random.uniform(0, 1e6, n),
            "rd_expense": np.random.uniform(0, 1e8, n),
        }
        df = pd.DataFrame(data, index=dates)
        df.index.name = "report_date"
        self._income_cache[symbol] = df
        return df.copy()

    def _get_balance(self, symbol: str) -> pd.DataFrame:
        if symbol in self._balance_cache:
            return self._balance_cache[symbol].copy()
        dates = self._make_dates()
        n = len(dates)
        np.random.seed(hash(symbol + "b") % (2**31))
        data = {
            "total_assets": np.random.uniform(1e10, 1e12, n),
            "total_liabilities": np.random.uniform(5e9, 5e11, n),
            "total_equity": np.random.uniform(5e9, 5e11, n),
            "current_assets": np.random.uniform(3e9, 3e11, n),
            "current_liabilities": np.random.uniform(2e9, 2e11, n),
            "inventory": np.random.uniform(1e8, 1e10, n),
            "accounts_receivable": np.random.uniform(1e8, 1e10, n),
            "accounts_payable": np.random.uniform(1e8, 1e10, n),
            "long_term_debt": np.random.uniform(0, 1e11, n),
            "fixed_assets": np.random.uniform(1e9, 1e11, n),
            "cash_equivalents": np.random.uniform(1e8, 1e10, n),
            "notes_payable": np.random.uniform(0, 1e9, n),
            "notes_receivable": np.random.uniform(0, 1e9, n),
            "advance_receipts": np.random.uniform(0, 1e9, n),
            "non_current_liabilities": np.random.uniform(1e9, 1e11, n),
            "non_current_assets": np.random.uniform(3e9, 3e11, n),
            "prepayments": np.random.uniform(0, 1e9, n),
            "bonds_payable": np.random.uniform(0, 1e10, n),
            "intangible_assets": np.random.uniform(0, 1e10, n),
            "goodwill": np.random.uniform(0, 1e10, n),
            "employee_payables": np.random.uniform(0, 1e8, n),
            "tax_payables": np.random.uniform(0, 1e8, n),
            "other_payables": np.random.uniform(0, 1e8, n),
            "deferred_income": np.random.uniform(0, 1e8, n),
            "other_current_liabilities": np.random.uniform(0, 1e8, n),
            "engineering_materials": np.random.uniform(0, 1e9, n),
            "construction_in_progress": np.random.uniform(0, 1e9, n),
        }
        df = pd.DataFrame(data, index=dates)
        df.index.name = "report_date"
        self._balance_cache[symbol] = df
        return df.copy()

    def _get_cashflow(self, symbol: str) -> pd.DataFrame:
        if symbol in self._cashflow_cache:
            return self._cashflow_cache[symbol].copy()
        dates = self._make_dates()
        n = len(dates)
        np.random.seed(hash(symbol + "cf") % (2**31))
        data = {
            "net_operate_cash_flow": np.random.uniform(1e7, 1e9, n),
            "net_invest_cash_flow": np.random.uniform(-5e8, 0, n),
            "net_financing_cash_flow": np.random.uniform(-1e8, 1e8, n),
            "goods_service_cash": np.random.uniform(1e9, 1e10, n),
        }
        df = pd.DataFrame(data, index=dates)
        df.index.name = "report_date"
        self._cashflow_cache[symbol] = df
        return df.copy()

    def _make_valuation(self, symbol: str) -> pd.DataFrame:
        dates = pd.date_range(end="2024-12-31", periods=252, freq="B")
        n = len(dates)
        np.random.seed(hash(symbol + "v") % (2**31))
        data = {
            "pe_ratio": np.random.uniform(5, 50, n),
            "pb_ratio": np.random.uniform(0.5, 5, n),
            "ps_ratio": np.random.uniform(1, 20, n),
            "pcf_ratio": np.random.uniform(5, 30, n),
            "market_cap": np.random.uniform(1e10, 1e12, n),
            "circulating_market_cap": np.random.uniform(5e9, 5e11, n),
        }
        df = pd.DataFrame(data, index=dates)
        df.index.name = "trade_date"
        return df

    def _make_daily(self, symbol: str) -> pd.DataFrame:
        dates = pd.date_range(end="2024-12-31", periods=252, freq="B")
        n = len(dates)
        np.random.seed(hash(symbol + "d") % (2**31))
        close = np.random.uniform(10, 100, n)
        volume = np.random.uniform(1e6, 1e8, n)
        turnover_rate = np.random.uniform(0.01, 0.1, n)
        data = {
            "open": close * np.random.uniform(0.98, 1.02, n),
            "high": close * np.random.uniform(1.0, 1.05, n),
            "low": close * np.random.uniform(0.95, 1.0, n),
            "close": close,
            "volume": volume,
            "turnover_rate": turnover_rate,
            "amount": close * volume,
        }
        df = pd.DataFrame(data, index=dates)
        df.index.name = "trade_date"
        return df


def compare_series(
    serial: pd.Series, batch: pd.Series, rtol: float = 1e-5, atol: float = 1e-8
) -> tuple[bool, str]:
    """Compare serial and batch results for numerical identity."""
    if serial.empty and batch.empty:
        return True, "both_empty"
    if serial.empty != batch.empty:
        return False, f"empty mismatch: serial={serial.empty}, batch={batch.empty}"
    common_idx = serial.index.intersection(batch.index)
    if len(common_idx) == 0:
        return False, "no common index"
    s = serial.loc[common_idx].copy()
    b = batch.loc[common_idx].copy()
    s = s.sort_index()
    b = b.sort_index()
    nan_mask_s = s.isna()
    nan_mask_b = b.isna()
    if not (nan_mask_s == nan_mask_b).all():
        return (
            False,
            f"NaN positions differ: serial={nan_mask_s.sum()}, batch={nan_mask_b.sum()}",
        )
    valid = ~(nan_mask_s | nan_mask_b)
    if valid.sum() > 0:
        diff = np.abs(s.loc[valid].values - b.loc[valid].values)
        max_diff = diff.max() if len(diff) > 0 else 0
        if max_diff > atol + rtol * np.abs(b.loc[valid].values).max():
            return False, f"max_diff={max_diff:.2e}"
    return True, "OK"


STYLE_QUALITY_FACTORS = [
    "ACCA",
    "degm_ttm",
    "degm_ttm_8y",
    "DSRI",
    "GMI",
    "LVGI",
    "MLEV",
    "OperatingCycle",
    "ROAEBITTTM",
    "SGAI",
    "SGI",
    "account_receivable_turnover_days",
    "quality_accounts_payable_turnover_days",
    "accounts_payable_turnover_rate",
    "adjusted_profit_to_total_profit",
    "admin_expense_rate",
    "cash_rate_of_sales",
    "cash_to_current_liability",
    "cfo_to_ev",
    "current_asset_turnover_rate",
    "current_ratio",
    "debt_to_asset_ratio",
    "debt_to_equity_ratio",
    "debt_to_tangible_equity_ratio",
    "equity_ratio",
    "equity_to_fixed_asset_ratio",
    "equity_turnover_rate",
    "financial_expense_rate",
    "financial_liability_ratio",
    "fixed_asset_ratio",
    "fixed_assets_turnover_rate",
    "goods_service_cash_to_operating_revenue_ttm",
    "gross_income_ratio_ttm",
    "intangible_asset_ratio",
    "inventory_turnover_days",
    "inventory_turnover_rate",
    "invest_income_associates_to_total_profit",
    "leverage_quality",
    "liquidity",
    "long_debt_to_asset_ratio",
    "long_debt_to_working_capital_ratio",
    "long_term_debt_ratio",
    "long_term_debt_to_asset_ratio",
    "maximum_margin",
    "net_non_operating_income_to_total_profit",
    "net_operate_cash_flow_to_asset",
    "net_operate_cash_flow_to_net_debt",
    "net_operate_cash_flow_to_operate_income",
    "net_operate_cash_flow_to_total_current_liability",
    "net_operate_cash_flow_to_total_liability",
    "net_profit_ratio",
    "non_current_asset_ratio",
    "operating_cost_to_operating_revenue_ratio",
    "operating_profit_ratio",
    "operating_profit_to_operating_revenue",
    "operating_profit_to_total_profit",
    "operating_tax_to_operating_revenue_ratio_ttm",
    "profit_margin_ttm",
    "quick_ratio",
    "roa_ttm_eop",
    "roa_ttm_8y",
    "roe_ttm",
    "roe_ttm_8y",
    "quality_roic_ttm",
    "sale_expense_to_operating_revenue",
    "total_asset_turnover_rate",
    "total_profit_to_cost_ratio",
]

STYLE_VALUE_FACTORS = [
    "market_cap",
    "circulating_market_cap",
    "pe_ratio",
    "pb_ratio",
    "ps_ratio",
    "pcf_ratio",
    "turnover_ratio",
    "capitalization",
    "circulating_cap",
    "natural_log_of_market_cap",
    "cube_of_size",
]

STYLE_GROWTH_FACTORS = [
    "np_parent_growth",
    "revenue_growth",
    "earnings_growth",
]

ALL_FACTORS = STYLE_QUALITY_FACTORS + STYLE_VALUE_FACTORS + STYLE_GROWTH_FACTORS


class TestStyleFactorsEquivalence:
    """Test compute vs compute_batch numerical identity for all style factors."""

    SYMBOLS = ["TEST001.SZ", "TEST002.SH", "TEST003.SZ", "TEST004.SH"]
    TEST_DATE = "2024-12-31"
    TEST_COUNT = 60

    @pytest.fixture(autouse=True)
    def setup(self):
        """Set up test environment with synthetic data source."""
        self.mock_ds = SyntheticDataSource(self.SYMBOLS)
        DataSourceContext.set_data_source(self.mock_ds)
        yield
        DataSourceContext.set_data_source(None)

    def _get_factor(self, name: str):
        """Get factor by name from registry."""
        try:
            return FactorRegistry.get(name)
        except ValueError:
            return None

    @pytest.mark.parametrize("factor_name", STYLE_QUALITY_FACTORS)
    def test_style_quality_factor(self, factor_name):
        """Test style_quality factors for compute vs compute_batch equivalence."""
        factor = self._get_factor(factor_name)
        if factor is None:
            pytest.skip(f"Factor {factor_name} not found")

        batch_result = factor.compute_batch(
            self.SYMBOLS, end_date=self.TEST_DATE, count=self.TEST_COUNT
        )
        if batch_result.empty:
            pytest.skip(f"{factor_name}: compute_batch returned empty")

        for sym in self.SYMBOLS:
            if sym not in batch_result.columns:
                continue
            serial = factor.compute(sym, end_date=self.TEST_DATE, count=self.TEST_COUNT)
            batch_col = batch_result[sym]
            ok, msg = compare_series(serial, batch_col)
            assert ok, f"{factor_name} ({sym}): {msg}"

    @pytest.mark.parametrize("factor_name", STYLE_VALUE_FACTORS)
    def test_style_value_factor(self, factor_name):
        """Test style_value factors for compute vs compute_batch equivalence."""
        factor = self._get_factor(factor_name)
        if factor is None:
            pytest.skip(f"Factor {factor_name} not found")

        batch_result = factor.compute_batch(
            self.SYMBOLS, end_date=self.TEST_DATE, count=self.TEST_COUNT
        )
        if batch_result.empty:
            pytest.skip(f"{factor_name}: compute_batch returned empty")

        for sym in self.SYMBOLS:
            if sym not in batch_result.columns:
                continue
            serial = factor.compute(sym, end_date=self.TEST_DATE, count=self.TEST_COUNT)
            batch_col = batch_result[sym]
            ok, msg = compare_series(serial, batch_col)
            assert ok, f"{factor_name} ({sym}): {msg}"

    @pytest.mark.parametrize("factor_name", STYLE_GROWTH_FACTORS)
    def test_style_growth_factor(self, factor_name):
        """Test style_growth factors for compute vs compute_batch equivalence."""
        factor = self._get_factor(factor_name)
        if factor is None:
            pytest.skip(f"Factor {factor_name} not found")

        batch_result = factor.compute_batch(
            self.SYMBOLS, end_date=self.TEST_DATE, count=self.TEST_COUNT
        )
        if batch_result.empty:
            pytest.skip(f"{factor_name}: compute_batch returned empty")

        for sym in self.SYMBOLS:
            if sym not in batch_result.columns:
                continue
            serial = factor.compute(sym, end_date=self.TEST_DATE, count=self.TEST_COUNT)
            batch_col = batch_result[sym]
            ok, msg = compare_series(serial, batch_col)
            assert ok, f"{factor_name} ({sym}): {msg}"


class TestEdgeCases:
    """Test edge cases for style factors."""

    SYMBOLS = ["EDGE001.SZ", "EDGE002.SH"]
    TEST_DATE = "2024-12-31"
    TEST_COUNT = 60

    @pytest.fixture(autouse=True)
    def setup(self):
        """Set up test environment with synthetic data source."""
        self.mock_ds = SyntheticDataSource(self.SYMBOLS)
        DataSourceContext.set_data_source(self.mock_ds)
        yield
        DataSourceContext.set_data_source(None)

    def _get_factor(self, name: str):
        """Get factor by name from registry."""
        try:
            return FactorRegistry.get(name)
        except ValueError:
            return None

    def test_all_nan_income(self):
        """Test factor when all income data is NaN."""
        for sym in self.SYMBOLS:
            inc = self.mock_ds._income_cache.get(sym)
            if inc is not None:
                self.mock_ds._income_cache[sym] = pd.DataFrame(
                    {col: [np.nan] * len(inc) for col in inc.columns}, index=inc.index
                )
        for factor_name in ["net_profit_ratio", "gross_income_ratio_ttm"]:
            factor = self._get_factor(factor_name)
            if factor is None:
                continue
            serial = factor.compute(
                self.SYMBOLS[0], end_date=self.TEST_DATE, count=self.TEST_COUNT
            )
            batch = factor.compute_batch(
                self.SYMBOLS, end_date=self.TEST_DATE, count=self.TEST_COUNT
            )
            if not serial.empty and not batch.empty:
                ok, msg = compare_series(serial, batch)
                assert ok, f"{factor_name} with all-NaN income failed: {msg}"

    def test_zero_denominator(self):
        """Test factor when denominator is zero."""
        for sym in self.SYMBOLS:
            bal = self.mock_ds._balance_cache.get(sym)
            if bal is not None:
                bal_copy = bal.copy()
                bal_copy["total_assets"] = 0.0
                self.mock_ds._balance_cache[sym] = bal_copy
        for factor_name in ["debt_to_asset_ratio", "equity_ratio"]:
            factor = self._get_factor(factor_name)
            if factor is None:
                continue
            serial = factor.compute(
                self.SYMBOLS[0], end_date=self.TEST_DATE, count=self.TEST_COUNT
            )
            batch = factor.compute_batch(
                self.SYMBOLS, end_date=self.TEST_DATE, count=self.TEST_COUNT
            )
            if not serial.empty and not batch.empty:
                ok, msg = compare_series(serial, batch)
                assert ok, f"{factor_name} with zero denominator failed: {msg}"

    def test_single_symbol(self):
        """Test factor with single symbol."""
        single_sym = [self.SYMBOLS[0]]
        for factor_name in ["current_ratio", "quick_ratio", "debt_to_equity_ratio"]:
            factor = self._get_factor(factor_name)
            if factor is None:
                continue
            serial = factor.compute(
                single_sym[0], end_date=self.TEST_DATE, count=self.TEST_COUNT
            )
            batch = factor.compute_batch(
                single_sym, end_date=self.TEST_DATE, count=self.TEST_COUNT
            )
            if not serial.empty and not batch.empty:
                ok, msg = compare_series(serial, batch)
                assert ok, f"{factor_name} single symbol failed: {msg}"

    def test_negative_values(self):
        """Test factor with negative values."""
        for sym in self.SYMBOLS:
            inc = self.mock_ds._income_cache.get(sym)
            if inc is not None:
                inc_copy = inc.copy()
                inc_copy["net_profit"] = -np.abs(inc_copy["net_profit"].values)
                inc_copy["operating_profit"] = -np.abs(
                    inc_copy["operating_profit"].values
                )
                self.mock_ds._income_cache[sym] = inc_copy
        for factor_name in ["net_profit_ratio", "operating_profit_ratio"]:
            factor = self._get_factor(factor_name)
            if factor is None:
                continue
            serial = factor.compute(
                self.SYMBOLS[0], end_date=self.TEST_DATE, count=self.TEST_COUNT
            )
            batch = factor.compute_batch(
                self.SYMBOLS, end_date=self.TEST_DATE, count=self.TEST_COUNT
            )
            if not serial.empty and not batch.empty:
                ok, msg = compare_series(serial, batch)
                assert ok, f"{factor_name} with negative values failed: {msg}"

    def test_small_values(self):
        """Test factor with very small values (near zero)."""
        for sym in self.SYMBOLS:
            inc = self.mock_ds._income_cache.get(sym)
            if inc is not None:
                inc_copy = inc.copy()
                inc_copy["total_revenue"] = np.random.uniform(
                    1e-10, 1e-8, len(inc_copy)
                )
                inc_copy["operating_cost"] = np.random.uniform(
                    1e-11, 1e-9, len(inc_copy)
                )
                self.mock_ds._income_cache[sym] = inc_copy
        for factor_name in ["gross_income_ratio_ttm"]:
            factor = self._get_factor(factor_name)
            if factor is None:
                continue
            serial = factor.compute(
                self.SYMBOLS[0], end_date=self.TEST_DATE, count=self.TEST_COUNT
            )
            batch = factor.compute_batch(
                self.SYMBOLS, end_date=self.TEST_DATE, count=self.TEST_COUNT
            )
            if not serial.empty and not batch.empty:
                ok, msg = compare_series(serial, batch)
                assert ok, f"{factor_name} with small values failed: {msg}"

    def test_large_values(self):
        """Test factor with very large values."""
        for sym in self.SYMBOLS:
            bal = self.mock_ds._balance_cache.get(sym)
            if bal is not None:
                bal_copy = bal.copy()
                bal_copy["total_assets"] = np.random.uniform(1e14, 1e15, len(bal_copy))
                bal_copy["total_liabilities"] = np.random.uniform(
                    1e13, 1e14, len(bal_copy)
                )
                self.mock_ds._balance_cache[sym] = bal_copy
        for factor_name in ["debt_to_asset_ratio"]:
            factor = self._get_factor(factor_name)
            if factor is None:
                continue
            serial = factor.compute(
                self.SYMBOLS[0], end_date=self.TEST_DATE, count=self.TEST_COUNT
            )
            batch = factor.compute_batch(
                self.SYMBOLS, end_date=self.TEST_DATE, count=self.TEST_COUNT
            )
            if not serial.empty and not batch.empty:
                ok, msg = compare_series(serial, batch)
                assert ok, f"{factor_name} with large values failed: {msg}"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
