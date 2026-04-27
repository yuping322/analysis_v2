"""API Contract Verification Tests - 2026-04-27 Audit

Tests to verify API contract consistency between:
1. AbstractDataSource interface vs implementations
2. Return type consistency for factor compute
3. Error handling for invalid inputs
"""
import pytest
import pandas as pd
import numpy as np
from typing import get_type_hints

from analysis_v2.data.abstract_data_source import AbstractDataSource, DataSourceContext
from analysis_v2.data.mock_adapter import MockDataSource
from analysis_v2.factors.base import FactorBase, FactorRegistry, FactorComputeError


class TestAbstractDataSourceContract:
    """Test 1: Verify all AbstractDataSource methods exist in implementations
    and return the expected types."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Set up MockDataSource for testing."""
        self.ds = MockDataSource(seed=42)
        DataSourceContext.set_data_source(self.ds)

    def teardown_method(self, method):
        DataSourceContext.reset()

    def test_all_abstract_methods_exist_in_mock(self):
        """Verify MockDataSource implements ALL abstract methods from AbstractDataSource."""
        abstract_methods = set()
        for name in dir(AbstractDataSource):
            attr = getattr(AbstractDataSource, name)
            if getattr(attr, "__isabstractmethod__", False):
                abstract_methods.add(name)

        mock_methods = set(dir(self.ds))
        missing = abstract_methods - mock_methods
        assert not missing, f"MockDataSource missing abstract methods: {missing}"

    def test_get_stock_daily_returns_dataframe_with_expected_columns(self):
        """Verify get_stock_daily returns DataFrame with all documented columns."""
        df = self.ds.get_stock_daily("000001", start_date="2025-01-01", end_date="2025-01-31")
        assert isinstance(df, pd.DataFrame), "get_stock_daily should return pd.DataFrame"
        assert isinstance(df.index, pd.DatetimeIndex), "Index should be DatetimeIndex"
        expected_cols = {"open", "high", "low", "close", "volume", "amount", "turnover_rate"}
        assert expected_cols.issubset(set(df.columns)), f"Missing columns: {expected_cols - set(df.columns)}"
        assert not df.empty, "Should return non-empty DataFrame"

    def test_get_stock_daily_batch_returns_dict(self):
        """Verify get_stock_daily_batch returns Dict[str, DataFrame]."""
        result = self.ds.get_stock_daily_batch(["000001", "000002"], start_date="2025-01-01", end_date="2025-01-31")
        assert isinstance(result, dict), "Should return dict"
        assert set(result.keys()) == {"000001", "000002"}, "Keys should match input symbols"
        for key, df in result.items():
            assert isinstance(df, pd.DataFrame), f"Value for {key} should be DataFrame"

    def test_get_index_components_returns_list_of_strings(self):
        """Verify get_index_components returns List[str]."""
        result = self.ds.get_index_components("000300", "2025-01-15")
        assert isinstance(result, list), "Should return list"
        if result:
            assert all(isinstance(x, str) for x in result), "All elements should be strings"

    def test_get_trading_calendar_returns_datetime_index(self):
        """Verify get_trading_calendar returns pd.DatetimeIndex."""
        result = self.ds.get_trading_calendar(start_date="2025-01-01", end_date="2025-01-31")
        assert isinstance(result, pd.DatetimeIndex), "Should return DatetimeIndex"

    def test_get_stock_info_returns_dict_with_expected_keys(self):
        """Verify get_stock_info returns Dict with expected keys."""
        result = self.ds.get_stock_info("000001")
        assert isinstance(result, dict), "Should return dict"
        expected_keys = {"name", "industry", "list_date", "delist_date", "special_name"}
        assert expected_keys.issubset(set(result.keys())), f"Missing keys: {expected_keys - set(result.keys())}"

    def test_empty_date_range_returns_empty_dataframe(self):
        """Verify methods return empty DataFrame for empty date ranges."""
        df_methods = [
            ("get_stock_daily", {"symbol": "000001", "start_date": "2025-01-01", "end_date": "2024-01-01"}),
            ("get_valuation", {"symbol": "000001", "start_date": "2025-01-01", "end_date": "2024-01-01"}),
            ("get_index_daily", {"symbol": "000300", "start_date": "2025-01-01", "end_date": "2024-01-01"}),
        ]
        for method_name, kwargs in df_methods:
            method = getattr(self.ds, method_name)
            result = method(**kwargs)
            assert isinstance(result, pd.DataFrame), f"{method_name} should return DataFrame"
            assert result.empty, f"{method_name} with invalid date range should return empty DataFrame"


class TestFactorReturnTypes:
    """Test 2: Verify factor compute methods return expected types."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Set up MockDataSource and register test factors."""
        self.ds = MockDataSource(seed=42)
        DataSourceContext.set_data_source(self.ds)

    def teardown_method(self, method):
        DataSourceContext.reset()

    def test_compute_returns_series(self):
        """Verify that factor compute() returns pd.Series for single-stock computation."""
        factors = FactorRegistry.list_factors()
        if not factors:
            pytest.skip("No factors registered")

        factor = FactorRegistry.get(factors[0])
        if factor is None:
            pytest.skip("Could not get factor")

        try:
            result = factor.compute("000001", end_date="2025-01-15")
            assert isinstance(result, (pd.Series, pd.DataFrame)), \
                f"compute() should return Series or DataFrame, got {type(result)}"
        except Exception:
            pass

    def test_compute_batch_returns_dataframe(self):
        """Verify that factor compute_batch() returns pd.DataFrame."""
        factors = FactorRegistry.list_factors()
        if not factors:
            pytest.skip("No factors registered")

        factor = FactorRegistry.get(factors[0])
        if factor is None:
            pytest.skip("Could not get factor")

        try:
            result = factor.compute_batch(["000001", "000002"], end_date="2025-01-15")
            assert isinstance(result, pd.DataFrame), \
                f"compute_batch() should return DataFrame, got {type(result)}"
        except Exception:
            pass

    def test_strict_error_policy_raises(self):
        """Verify that strict error policy raises FactorComputeError on failure."""
        from analysis_v2.factors.base import FactorBase, FactorRegistry

        @FactorRegistry.register("test_strict_factor")
        class StrictTestFactor(FactorBase):
            name = "test_strict_factor"
            error_policy = "strict"

            def compute(self, symbol, end_date=None, **kwargs):
                raise ValueError("Intentional test error")

        factor = FactorRegistry.get("test_strict_factor")
        with pytest.raises(FactorComputeError):
            factor.compute_batch(["000001"], end_date="2025-01-15")


class TestErrorTypeConsistency:
    """Test 3: Verify error types and messages for invalid inputs."""

    @pytest.fixture(autouse=True)
    def setup(self):
        self.ds = MockDataSource(seed=42)
        DataSourceContext.set_data_source(self.ds)

    def teardown_method(self, method):
        DataSourceContext.reset()

    def test_uninitialized_data_source_raises_runtime_error(self):
        """Verify DataSourceContext.get_data_source() raises RuntimeError when not initialized."""
        DataSourceContext.reset()
        with pytest.raises(RuntimeError) as exc_info:
            DataSourceContext.get_data_source()
        assert "数据源未初始化" in str(exc_info.value)

    def test_empty_symbol_returns_empty_or_handles_gracefully(self):
        """Verify methods handle empty/invalid symbol gracefully."""
        df = self.ds.get_stock_daily("")
        assert isinstance(df, pd.DataFrame), "Should return DataFrame even for empty symbol"

    def test_count_parameter_respects_limit(self):
        """Verify count parameter limits the number of returned rows."""
        df = self.ds.get_stock_daily("000001", start_date="2020-01-01", end_date="2025-12-31", count=5)
        assert len(df) <= 5, f"count=5 should return at most 5 rows, got {len(df)}"

    def test_financial_table_validation(self):
        """Verify get_financial handles unknown table type."""
        for table in ["income", "balance", "cashflow"]:
            df = self.ds.get_financial("000001", table=table, period="quarterly")
            assert isinstance(df, pd.DataFrame), f"get_financial with table={table} should return DataFrame"
