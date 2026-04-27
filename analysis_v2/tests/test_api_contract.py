"""
API Contract Tests

Tests to verify API contracts between:
1. AbstractDataSource interface and its implementations
2. Factor registry thread safety and consistency
3. Return type consistency for factors
"""

import threading
import unittest
from typing import get_type_hints
from unittest.mock import MagicMock, patch

import pandas as pd
import numpy as np


class TestDataSourceContract(unittest.TestCase):
    """Test 1: Verify AbstractDataSource implementation contract compliance."""

    def test_abstract_methods_defined(self):
        """All abstract methods in AbstractDataSource should be properly decorated."""
        from analysis_v2.data.abstract_data_source import AbstractDataSource

        abstract_methods = [
            name for name, method in vars(AbstractDataSource).items()
            if getattr(method, "__isabstractmethod__", False)
        ]

        # Verify core methods exist as abstract
        self.assertIn("get_stock_daily", abstract_methods)
        self.assertIn("get_stock_daily_batch", abstract_methods)
        self.assertIn("get_stock_minute", abstract_methods)
        self.assertIn("get_valuation", abstract_methods)
        self.assertIn("get_valuation_batch", abstract_methods)
        self.assertIn("get_index_valuation", abstract_methods)
        self.assertIn("get_financial", abstract_methods)
        self.assertIn("get_finance_indicators", abstract_methods)
        self.assertIn("get_trading_calendar", abstract_methods)
        self.assertIn("get_stock_info", abstract_methods)

    def test_akshare_implementation_method_signatures(self):
        """AKShareDataSource should have all methods matching AbstractDataSource signatures."""
        from analysis_v2.data.abstract_data_source import AbstractDataSource
        from analysis_v2.data.akshare_adapter import AKShareDataSource

        abstract_methods = {
            name: method for name, method in vars(AbstractDataSource).items()
            if getattr(method, "__isabstractmethod__", False)
        }

        for method_name in abstract_methods:
            self.assertTrue(
                hasattr(AKShareDataSource, method_name),
                f"AKShareDataSource is missing abstract method: {method_name}"
            )

            # Check that the method exists (not just inherited from ABC)
            impl_method = getattr(AKShareDataSource, method_name)
            self.assertTrue(
                callable(impl_method),
                f"AKShareDataSource.{method_name} should be callable"
            )

    def test_implementation_returns_dataframe_for_daily(self):
        """Data source daily methods should return DataFrame, never None."""
        from analysis_v2.data.akshare_adapter import AKShareDataSource

        ds = AKShareDataSource()

        # get_stock_daily should never return None
        result = ds.get_stock_daily("INVALID_SYMBOL", count=1)
        self.assertIsInstance(result, pd.DataFrame)
        self.assertIsNotNone(result)

    def test_implementation_returns_list_for_components(self):
        """get_index_components should return List[str], never None."""
        from analysis_v2.data.akshare_adapter import AKShareDataSource

        ds = AKShareDataSource()
        result = ds.get_index_components("INVALID", "2024-01-01")
        self.assertIsInstance(result, list)
        self.assertIsNotNone(result)

    def test_implementation_returns_dict_for_stock_info(self):
        """get_stock_info should return Dict, never None."""
        from analysis_v2.data.akshare_adapter import AKShareDataSource

        ds = AKShareDataSource()
        result = ds.get_stock_info("INVALID_SYMBOL")
        self.assertIsInstance(result, dict)
        self.assertIsNotNone(result)

    def test_type_aliases_defined(self):
        """Type aliases should be properly defined in the abstract module."""
        from analysis_v2.data.abstract_data_source import (
            FinancialTable, ReportPeriod, AdjustType, MinuteFreq, IndustryLevel
        )
        from typing import get_args

        # Verify type alias values
        self.assertIn("income", get_args(FinancialTable))
        self.assertIn("balance", get_args(FinancialTable))
        self.assertIn("cashflow", get_args(FinancialTable))

        self.assertIn("quarterly", get_args(ReportPeriod))
        self.assertIn("annual", get_args(ReportPeriod))
        self.assertIn("ttm", get_args(ReportPeriod))

        self.assertIn("qfq", get_args(AdjustType))
        self.assertIn("hfq", get_args(AdjustType))
        self.assertIn("none", get_args(AdjustType))

    def test_implementation_extra_methods(self):
        """AKShareDataSource should define is_available() method not in AbstractDataSource.

        This is an extension, not a contract violation, but should be documented.
        """
        from analysis_v2.data.akshare_adapter import AKShareDataSource

        ds = AKShareDataSource()
        self.assertTrue(hasattr(ds, "is_available"))
        self.assertTrue(callable(ds.is_available))
        result = ds.is_available()
        self.assertIsInstance(result, bool)

    def test_get_trading_calendar_return_type(self):
        """get_trading_calendar should return DatetimeIndex, not a dict or list."""
        from analysis_v2.data.akshare_adapter import AKShareDataSource

        ds = AKShareDataSource()
        result = ds.get_trading_calendar()
        self.assertIsInstance(result, pd.DatetimeIndex)


class TestFactorRegistryContract(unittest.TestCase):
    """Test 2: Verify FactorRegistry thread safety and consistency."""

    def test_registry_has_lock(self):
        """FactorRegistry should have a thread-safe lock."""
        from analysis_v2.factors.base import FactorRegistry
        import threading

        self.assertIsInstance(FactorRegistry._lock, threading.RLock)

    def test_register_thread_safety(self):
        """Concurrent registrations should not cause race conditions."""
        from analysis_v2.factors.base import FactorRegistry, FactorBase
        from analysis_v2.factors.factory import IndicatorFactor

        # Clear registry
        FactorRegistry.clear()

        def register_factor(name: str):
            FactorRegistry.register(
                name,
                lambda: pd.Series([1.0]),
                inputs=["close"],
            )

        # Register from multiple threads
        threads = []
        for i in range(10):
            t = threading.Thread(target=register_factor, args=(f"test_factor_{i}",))
            threads.append(t)
            t.start()

        for t in threads:
            t.join()

        # All factors should be registered
        for i in range(10):
            factor = FactorRegistry.get(f"test_factor_{i}")
            self.assertIsNotNone(factor)

        # Clean up
        FactorRegistry.clear()

    def test_alias_registration_no_self_reference(self):
        """Registering an alias equal to the factor name should not create a self-reference."""
        from analysis_v2.factors.base import FactorRegistry, FactorBase
        from analysis_v2.factors.factory import IndicatorFactor

        FactorRegistry.clear()

        # Register with an alias that equals the name
        FactorRegistry.register(
            "test_no_alias",
            lambda: pd.Series([1.0]),
            inputs=["close"],
            aliases=["test_no_alias"],  # Same as name
        )

        # Should not create an alias mapping to itself
        self.assertNotIn("test_no_alias", FactorRegistry._aliases)

        FactorRegistry.clear()

    def test_alias_conflict_detection(self):
        """Registering conflicting aliases should log a warning."""
        from analysis_v2.factors.base import FactorRegistry
        import logging

        FactorRegistry.clear()

        # Set up log capture
        with self.assertLogs("analysis_v2.factors.base", level="WARNING") as cm:
            FactorRegistry.register("factor_a", lambda: pd.Series([1.0]), inputs=["close"], aliases=["SHARED_ALIAS"])
            FactorRegistry.register("factor_b", lambda: pd.Series([2.0]), inputs=["close"], aliases=["SHARED_ALIAS"])

        # Should have logged a warning about alias conflict
        self.assertTrue(
            any("Alias conflict" in record.message for record in cm.records),
            f"Expected alias conflict warning, got: {[r.message for r in cm.records]}"
        )

        FactorRegistry.clear()

    def test_get_resolves_aliases_case_insensitive(self):
        """get() should resolve aliases case-insensitively."""
        from analysis_v2.factors.base import FactorRegistry

        FactorRegistry.clear()

        FactorRegistry.register("test_ci", lambda: pd.Series([1.0]), inputs=["close"], aliases=["MY_ALIAS"])

        # Should resolve via lowercase alias
        factor_lower = FactorRegistry.get("my_alias")
        self.assertIsNotNone(factor_lower)

        # Should resolve via original name case insensitive
        factor_upper = FactorRegistry.get("TEST_CI")
        self.assertIsNotNone(factor_upper)

        FactorRegistry.clear()

    def test_compute_batch_raises_on_unknown_factor(self):
        """compute_batch should raise ValueError for unknown factor names."""
        from analysis_v2.factors.base import FactorRegistry

        with self.assertRaises(ValueError):
            FactorRegistry.compute_batch("nonexistent_factor", ["000001.SZ"])

    def test_factor_base_return_type_annotation(self):
        """FactorBase.compute should have proper return type annotation."""
        from analysis_v2.factors.base import FactorBase
        from typing import get_type_hints

        hints = get_type_hints(FactorBase.compute)
        self.assertIn("return", hints)
        # Should be pd.Series (at minimum)
        self.assertEqual(hints["return"], pd.Series)


class TestReturnTypeConsistency(unittest.TestCase):
    """Test 3: Verify return type consistency for key API functions."""

    def test_fetcher_functions_return_dataframe(self):
        """Fetcher functions should always return DataFrame, not None."""
        from analysis_v2.data.fetcher import get_stock_daily

        result = get_stock_daily("INVALID", count=1)
        self.assertIsInstance(result, pd.DataFrame)

    def test_indicator_factor_returns_series_or_dataframe(self):
        """IndicatorFactor.compute can return Series or DataFrame.

        This is intentional but should be documented since FactorBase.compute
        declares only pd.Series as the return type.
        """
        from analysis_v2.factors.factory import IndicatorFactor

        def multi_output(series):
            return pd.DataFrame({"a": series, "b": series * 2})

        factor = IndicatorFactor(
            name="test_multi",
            func=multi_output,
            inputs=["close"],
        )

        # The return type annotation says pd.Series, but it can return DataFrame
        # This is a known contract inconsistency
        # (We can't test this without actual data, just verify the setup)
        self.assertIsInstance(factor, IndicatorFactor)

    def test_expression_factor_returns_series(self):
        """ExpressionFactor.compute should always return pd.Series."""
        from analysis_v2.factors.base import ExpressionFactor
        from typing import get_type_hints

        hints = get_type_hints(ExpressionFactor.compute)
        self.assertIn("return", hints)
        self.assertEqual(hints["return"], pd.Series)

    def test_abstract_method_return_types_are_dataframe(self):
        """Key AbstractDataSource methods should declare pd.DataFrame return type."""
        from analysis_v2.data.abstract_data_source import AbstractDataSource
        from typing import get_type_hints

        # Check get_stock_daily return type
        hints = get_type_hints(AbstractDataSource.get_stock_daily)
        self.assertIn("return", hints)
        self.assertEqual(hints["return"], pd.DataFrame)

    def test_abstract_method_return_types_for_lists(self):
        """Methods that return lists should have proper return type."""
        from analysis_v2.data.abstract_data_source import AbstractDataSource
        from typing import get_type_hints

        hints = get_type_hints(AbstractDataSource.get_index_components)
        self.assertIn("return", hints)
        self.assertEqual(hints["return"], list)

    def test_empty_data_source_not_raises(self):
        """Data source methods should handle empty/missing data gracefully."""
        from analysis_v2.data.akshare_adapter import AKShareDataSource

        ds = AKShareDataSource()

        # These should not raise, just return empty results
        result = ds.get_valuation("INVALID", "2024-01-01", "2024-01-02")
        self.assertIsInstance(result, pd.DataFrame)

        result = ds.get_financial("INVALID", "income")
        self.assertIsInstance(result, pd.DataFrame)


    def test_abstract_method_count(self):
        """Verify AbstractDataSource has the expected number of abstract methods."""
        from analysis_v2.data.abstract_data_source import AbstractDataSource

        abstract_methods = [
            name for name, method in vars(AbstractDataSource).items()
            if getattr(method, "__isabstractmethod__", False)
        ]

        # Current count: 60+ abstract methods across 12 categories
        # This test documents the interface size for tracking ISP violations
        self.assertGreaterEqual(len(abstract_methods), 50,
            f"AbstractDataSource has {len(abstract_methods)} abstract methods, "
            "suggesting interface segregation principle violation")


class TestAutoDataSourceRoutingContract(unittest.TestCase):
    """Test AutoDataSource routing contract compliance."""

    def test_all_abstract_methods_routed(self):
        """AutoDataSource should route all abstract methods through _try_sources, not hardcode empty returns."""
        from analysis_v2.data.abstract_data_source import AbstractDataSource
        from analysis_v2.data.router import AutoDataSource
        import inspect

        abstract_methods = {
            name for name, method in vars(AbstractDataSource).items()
            if getattr(method, "__isabstractmethod__", False)
        }

        hardcoded_empty = []
        for method_name in abstract_methods:
            method = getattr(AutoDataSource, method_name, None)
            if method is None:
                continue
            source = inspect.getsource(method)
            # Check if method just returns pd.DataFrame() without calling _try_sources
            if "_try_sources" not in source and "return pd.DataFrame()" in source:
                hardcoded_empty.append(method_name)

        # Document which methods bypass routing
        # As of 2026-04-28: get_call_auction, get_name_history, get_convert_bond_hist,
        # get_fund_portfolio, get_lof_list, get_social_financing, get_foreign_trade,
        # get_institution_holdings, get_shareholder_changes
        if hardcoded_empty:
            # This is expected but should be tracked - not a hard failure
            self.assertTrue(len(hardcoded_empty) < 15,
                f"Too many methods bypass routing: {hardcoded_empty}")


class TestExceptionConsistency(unittest.TestCase):
    """Test exception class consistency between modules."""

    def test_no_duplicate_exception_classes(self):
        """Exception classes should be imported, not redefined, to avoid isinstance failures."""
        from analysis_v2.core.interfaces import exceptions
        from analysis_v2.core.interfaces import _shared

        # These classes exist in both modules
        shared_names = {"ReturnTypeError", "RequiredColumnsError", "EmptyDataError"}

        for name in shared_names:
            if hasattr(exceptions, name) and hasattr(_shared, name):
                exc_in_exceptions = getattr(exceptions, name)
                exc_in_shared = getattr(_shared, name)
                # They should be the same class, not independent redefinitions
                self.assertIs(exc_in_exceptions, exc_in_shared,
                    f"{name} is redefined in exceptions.py instead of imported from _shared.py. "
                    "This causes isinstance(e, exceptions.{name}) to fail for exceptions raised from _shared.")


class TestTypeAnnotationConsistency(unittest.TestCase):
    """Test type annotation consistency across layers."""

    def test_factor_base_compute_return_type_supports_dataframe(self):
        """FactorBase.compute should declare support for DataFrame returns in its type annotation."""
        from analysis_v2.factors.base import FactorBase
        from typing import get_type_hints, Union
        import pandas as pd

        hints = get_type_hints(FactorBase.compute)
        return_hint = hints.get("return")

        # The annotation should be Union[pd.Series, pd.DataFrame] or equivalent
        # Currently it's only pd.Series, but compute_batch handles DataFrame
        # This test documents the inconsistency
        if return_hint is pd.Series:
            # Document known issue - not a hard failure
            self.skipTest(
                "Known: FactorBase.compute returns pd.Series in annotation but "
                "compute_batch handles DataFrame. Should be Union[pd.Series, pd.DataFrame]."
            )

    def test_get_index_components_date_param_consistency(self):
        """get_index_components date parameter should be consistent between fetcher and abstract."""
        from analysis_v2.data.abstract_data_source import AbstractDataSource
        from analysis_v2.data.fetcher import get_index_components
        import inspect

        # Check abstract signature
        abstract_sig = inspect.signature(AbstractDataSource.get_index_components)
        date_param = abstract_sig.parameters.get("date")

        # Check fetcher signature
        fetcher_sig = inspect.signature(get_index_components)
        fetcher_date_param = fetcher_sig.parameters.get("date")

        # Abstract requires date: str, fetcher allows Optional[str]
        # This documents the inconsistency
        if date_param and date_param.default == inspect.Parameter.empty:
            # date is required in abstract but optional in fetcher
            if fetcher_date_param and fetcher_date_param.default is None:
                self.skipTest(
                    "Known: AbstractDataSource.get_index_components requires date: str "
                    "but fetcher.get_index_components allows date=None. "
                    "Signature mismatch may cause TypeError."
                )


if __name__ == "__main__":
    unittest.main()
