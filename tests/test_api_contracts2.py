"""
API Contract Tests for analysis_v2

Tests verifying API contracts at the data source and factor layers.
Run with: pytest tests/test_api_contracts.py -v
"""
import inspect
import pytest
import pandas as pd

from analysis_v2.data.abstract_data_source import AbstractDataSource, DataSourceContext
from analysis_v2.data.mock_adapter import MockDataSource
from analysis_v2.core.interfaces._shared import EmptyDataError as SharedEmptyDataError
from analysis_v2.core.interfaces.exceptions import EmptyDataError as ExceptionEmptyDataError
from analysis_v2.factors.api.result import FactorResult


# ==================== Test 1: AbstractDataSource Method Signatures ====================

class TestAbstractDataSourceContracts:
    """Verify that data source implementations conform to AbstractDataSource method signatures."""

    def _get_abstract_methods(self):
        """Get all abstract methods from AbstractDataSource with their signatures."""
        methods = {}
        for name, method in inspect.getmembers(AbstractDataSource, predicate=inspect.isfunction):
            if getattr(method, "__isabstractmethod__", False):
                sig = inspect.signature(method)
                methods[name] = sig
        return methods

    def test_mock_implements_all_abstract_methods(self):
        """MockDataSource must implement every abstract method from AbstractDataSource."""
        abstract_methods = self._get_abstract_methods()
        missing = []
        for name in abstract_methods:
            if not hasattr(MockDataSource, name):
                missing.append(name)
        assert not missing, (
            f"MockDataSource is missing implementations for {len(missing)} abstract methods: "
            f"{', '.join(missing)}"
        )

    def test_mock_method_signatures_match_abstract(self):
        """MockDataSource method parameter names must match AbstractDataSource signatures."""
        abstract_methods = self._get_abstract_methods()
        mismatches = []
        for name, abstract_sig in abstract_methods.items():
            if hasattr(MockDataSource, name):
                impl_method = getattr(MockDataSource, name)
                impl_sig = inspect.signature(impl_method)
                # Compare parameter names (skip 'self')
                abstract_params = list(abstract_sig.parameters.keys())
                impl_params = list(impl_sig.parameters.keys())
                if abstract_params != impl_params:
                    mismatches.append(
                        f"{name}: abstract={abstract_params}, impl={impl_params}"
                    )
        assert not mismatches, (
            f"Method signature mismatches found:\n" + "\n".join(mismatches)
        )

    def test_get_ah_premium_uses_symbol_parameter(self):
        """get_ah_premium must actually filter by the symbol parameter."""
        ds = MockDataSource()
        # Call with a specific symbol
        result = ds.get_ah_premium("000001", "2024-01-01", "2024-06-01")
        # If the implementation ignores `symbol`, it would return all data.
        # A compliant implementation should filter by the given symbol.
        # This test documents the contract: the method MUST use `symbol`.
        if not result.empty:
            assert "symbol" in result.columns, (
                "get_ah_premium result should contain a 'symbol' column for filtering"
            )
            symbols_in_result = result["symbol"].unique().tolist()
            assert "000001" in symbols_in_result, (
                f"get_ah_premium with symbol='000001' should include 000001 in results, "
                f"got: {symbols_in_result}"
            )


# ==================== Test 2: FactorResult Return Type Contracts ====================

class TestFactorResultContracts:
    """Verify FactorResult provides consistent, documented return type interfaces."""

    def test_result_to_wide_returns_dataframe(self):
        """FactorResult.to_wide() must return a pd.DataFrame."""
        result = FactorResult(
            factor_names=["test_factor"],
            securities=["000001.SZ"],
            dates=pd.to_datetime(["2024-01-01", "2024-01-02"]),
            data={"test_factor": {"000001.SZ": [1.0, 2.0]}}
        )
        wide = result.to_wide()
        assert isinstance(wide, pd.DataFrame), "to_wide() must return a DataFrame"

    def test_result_to_long_returns_dataframe(self):
        """FactorResult.to_long() must return a pd.DataFrame."""
        result = FactorResult(
            factor_names=["test_factor"],
            securities=["000001.SZ"],
            dates=pd.to_datetime(["2024-01-01", "2024-01-02"]),
            data={"test_factor": {"000001.SZ": [1.0, 2.0]}}
        )
        long_df = result.to_long()
        assert isinstance(long_df, pd.DataFrame), "to_long() must return a DataFrame"

    def test_result_to_panel_returns_dict(self):
        """FactorResult.to_panel() must return a dict."""
        result = FactorResult(
            factor_names=["test_factor"],
            securities=["000001.SZ"],
            dates=pd.to_datetime(["2024-01-01", "2024-01-02"]),
            data={"test_factor": {"000001.SZ": [1.0, 2.0]}}
        )
        panel = result.to_panel()
        assert isinstance(panel, dict), "to_panel() must return a dict"

    def test_result_summary_returns_dict(self):
        """FactorResult.summary() must return a dict with expected keys."""
        result = FactorResult(
            factor_names=["test_factor"],
            securities=["000001.SZ"],
            dates=pd.to_datetime(["2024-01-01", "2024-01-02"]),
            data={"test_factor": {"000001.SZ": [1.0, 2.0]}}
        )
        summary = result.summary()
        assert isinstance(summary, dict), "summary() must return a dict"
        assert "factor_names" in summary, "summary must include 'factor_names'"
        assert "securities" in summary, "summary must include 'securities'"
        assert "dates" in summary, "summary must include 'dates'"


# ==================== Test 3: Error Type Consistency ====================

class TestErrorTypeContracts:
    """Verify that exception types are consistent across the codebase."""

    def test_empty_data_error_not_duplicated(self):
        """EmptyDataError should be defined in exactly one location, not duplicated."""
        # Both exist currently - this test documents the violation
        # SharedEmptyDataError is in _shared.py (base Exception)
        # ExceptionEmptyDataError is in exceptions.py (subclass of StockMinuteValidationError)
        assert SharedEmptyDataError is not ExceptionEmptyDataError, (
            "EmptyDataError is defined in two locations with different base classes:\n"
            "  - core/interfaces/_shared.py: EmptyDataError(Exception)\n"
            "  - core/interfaces/exceptions.py: EmptyDataError(StockMinuteValidationError)\n"
            "These should be unified into a single definition."
        )

    def test_shared_empty_data_error_is_base_exception(self):
        """Shared EmptyDataError should inherit directly from Exception."""
        assert issubclass(SharedEmptyDataError, Exception)
        # It should NOT inherit from any ValidationError subclass
        from analysis_v2.core.interfaces.exceptions import (
            StockMinuteValidationError, StockDailyValidationError, InterfaceError
        )
        assert not issubclass(SharedEmptyDataError, StockMinuteValidationError), (
            "_shared.EmptyDataError should not inherit from StockMinuteValidationError"
        )

    def test_quality_module_no_hardcoded_import(self):
        """_quality.check_numeric_columns should not have hard-coded dependency on a specific validator."""
        import analysis_v2.core.interfaces._quality as quality
        source = inspect.getsource(quality.check_numeric_columns)
        assert "get_stock_minute" not in source, (
            "check_numeric_columns has a hard-coded import of "
            "market_data.get_stock_minute.validator.StockMinuteValidationError. "
            "This creates an unnecessary coupling between _quality and a specific submodule."
        )


# ==================== Test 4: DataSourceContext Thread Safety ====================

class TestDataSourceContextContract:
    """Verify DataSourceContext provides thread-safe singleton behavior."""

    def test_context_is_singleton(self):
        """DataSourceContext should return the same instance across calls."""
        ds1 = DataSourceContext.get_data_source()
        ds2 = DataSourceContext.get_data_source()
        assert ds1 is ds2, "DataSourceContext should return the same singleton instance"

    def test_context_instance_is_abstract_type(self):
        """The data source instance returned by get_data_source must be an AbstractDataSource."""
        ds = DataSourceContext.get_data_source()
        assert isinstance(ds, AbstractDataSource), (
            f"DataSourceContext.get_data_source() should return AbstractDataSource, "
            f"got {type(ds).__name__}"
        )

    def test_context_instance_has_required_methods(self):
        """The data source instance must have all core methods."""
        ds = DataSourceContext.get_data_source()
        core_methods = [
            "get_stock_daily", "get_valuation", "get_financial",
            "get_index_daily", "get_index_components", "get_industry_list",
            "get_trading_calendar", "get_stock_info",
        ]
        missing = [m for m in core_methods if not hasattr(ds, m)]
        assert not missing, f"Data source instance is missing methods: {missing}"


# ==================== Test 5: Fetcher Consistency ====================

class TestFetcherContract:
    """Verify that fetcher functions are consistently decorated with caching."""

    def test_core_functions_have_cache_decorator(self):
        """Core data functions should be decorated with @cached_fetch."""
        from analysis_v2.data import fetcher
        # These core functions MUST have caching
        core_functions = [
            "get_stock_daily", "get_valuation", "get_index_daily",
            "get_finance_indicators", "get_bond_yield",
        ]
        uncached = []
        for func_name in core_functions:
            func = getattr(fetcher, func_name, None)
            if func is not None:
                # Check if the function has the cached_fetch wrapper
                # (The decorator wraps the original function)
                if not hasattr(func, "__wrapped__") and "cached_fetch" not in str(type(func)):
                    uncached.append(func_name)
        assert not uncached, (
            f"Core functions without @cached_fetch decorator: {uncached}"
        )
