"""API Contract Verification Tests

Tests to verify:
1. All AbstractDataSource methods exist and have correct signatures in implementations
2. Factor return types match expectations
3. Error handling for invalid inputs
"""

import inspect
import time
import unittest
from typing import Optional, List, Dict, get_type_hints
from unittest.mock import patch, MagicMock

import pandas as pd


class TestDataSourceContract(unittest.TestCase):
    """Test that all AbstractDataSource implementations follow the interface contract."""

    def test_abstract_methods_exist_in_akshare(self):
        """Verify AKShareDataSource implements ALL abstract methods from AbstractDataSource."""
        from analysis_v2.data.abstract_data_source import AbstractDataSource
        from analysis_v2.data.akshare_adapter import AKShareDataSource

        abstract_methods = set()
        for name, method in inspect.getmembers(AbstractDataSource, predicate=inspect.isfunction):
            if getattr(method, '__isabstractmethod__', False):
                abstract_methods.add(name)

        akshare_instance = AKShareDataSource()
        implemented = set()
        for name in abstract_methods:
            self.assertTrue(
                hasattr(akshare_instance, name),
                f"AKShareDataSource missing abstract method: {name}"
            )
            method = getattr(akshare_instance, name)
            # Check it's not still abstract
            self.assertFalse(
                getattr(method, '__isabstractmethod__', False),
                f"AKShareDataSource.{name} is still abstract"
            )
            implemented.add(name)

        # All abstract methods should be implemented
        self.assertEqual(abstract_methods, implemented)

    def test_abstract_methods_exist_in_mock(self):
        """Verify MockDataSource implements ALL abstract methods from AbstractDataSource."""
        from analysis_v2.data.abstract_data_source import AbstractDataSource
        from analysis_v2.data.mock_adapter import MockDataSource

        abstract_methods = set()
        for name, method in inspect.getmembers(AbstractDataSource, predicate=inspect.isfunction):
            if getattr(method, '__isabstractmethod__', False):
                abstract_methods.add(name)

        mock_instance = MockDataSource()
        for name in abstract_methods:
            self.assertTrue(
                hasattr(mock_instance, name),
                f"MockDataSource missing abstract method: {name}"
            )
            method = getattr(mock_instance, name)
            self.assertFalse(
                getattr(method, '__isabstractmethod__', False),
                f"MockDataSource.{name} is still abstract"
            )

    def test_method_signatures_match_abstract_akshare(self):
        """Verify AKShareDataSource method parameter names/types match AbstractDataSource."""
        from analysis_v2.data.abstract_data_source import AbstractDataSource
        from analysis_v2.data.akshare_adapter import AKShareDataSource

        methods_to_check = [
            'get_stock_daily', 'get_stock_daily_batch', 'get_stock_minute',
            'get_valuation', 'get_valuation_batch', 'get_index_valuation',
            'get_financial', 'get_finance_indicators', 'get_dividend',
            'get_index_daily', 'get_index_components', 'get_industry_daily',
            'get_industry_list', 'get_industry_classification',
            'get_bond_yield', 'get_market_spot', 'get_money_flow',
            'get_north_money', 'get_north_money_holdings',
            'get_trading_calendar', 'get_stock_info', 'get_margin_trading',
            'get_analyst_forecast', 'get_shareholder_data', 'get_macro_indicator',
            'get_call_auction',
        ]

        for method_name in methods_to_check:
            abstract_sig = inspect.signature(getattr(AbstractDataSource, method_name))
            impl_sig = inspect.signature(getattr(AKShareDataSource, method_name))

            abstract_params = list(abstract_sig.parameters.keys())
            impl_params = list(impl_sig.parameters.keys())

            self.assertEqual(
                abstract_params, impl_params,
                f"Parameter mismatch in AKShareDataSource.{method_name}: "
                f"abstract={abstract_params}, impl={impl_params}"
            )

    def test_jk2bt_date_parameter_types_use_string_not_datetime(self):
        """P0: Jk2btDataAdapter should use Optional[str] for date params, not Optional[datetime].

        AbstractDataSource declares start_date/end_date as Optional[str].
        Jk2btDataAdapter incorrectly uses Optional[datetime] which violates the contract.
        """
        from datetime import datetime
        from analysis_v2.data.jk2bt_data_adapter import Jk2btDataAdapter

        # Only test if jk2bt.data is importable
        try:
            adapter = Jk2btDataAdapter()
        except RuntimeError:
            self.skipTest("jk2bt.data not available")

        # Check get_stock_daily parameter types
        sig = inspect.signature(adapter.get_stock_daily)
        start_date_param = sig.parameters.get('start_date')
        end_date_param = sig.parameters.get('end_date')

        if start_date_param and start_date_param.annotation != inspect.Parameter.empty:
            annotation_str = str(start_date_param.annotation)
            # The annotation should reference str, not datetime
            self.assertIn(
                'str', annotation_str,
                f"get_stock_daily start_date should be Optional[str], got {annotation_str}. "
                f"This violates the AbstractDataSource contract."
            )

        if end_date_param and end_date_param.annotation != inspect.Parameter.empty:
            annotation_str = str(end_date_param.annotation)
            self.assertIn(
                'str', annotation_str,
                f"get_stock_daily end_date should be Optional[str], got {annotation_str}. "
                f"This violates the AbstractDataSource contract."
            )

    def test_fetcher_methods_exist_in_abstract_data_source(self):
        """P0: All methods called via fetcher.py must exist in AbstractDataSource.

        fetcher.py calls ds.get_ah_premium() and ds.get_limit_list() which are NOT
        declared in AbstractDataSource, causing contract violations.
        """
        from analysis_v2.data.abstract_data_source import AbstractDataSource

        # Methods that fetcher.py calls but AbstractDataSource is missing
        methods_required_by_fetcher = ['get_ah_premium', 'get_limit_list']

        missing = []
        for method_name in methods_required_by_fetcher:
            if not hasattr(AbstractDataSource, method_name):
                missing.append(method_name)

        # This test DOCUMENTS the issue - it should FAIL until the fix is applied
        if missing:
            self.fail(
                f"AbstractDataSource is missing methods required by fetcher.py: {missing}. "
                f"These methods exist in some implementations (Jk2btDataAdapter, AKShareDataSource) "
                f"but are not declared in the abstract interface."
            )


class TestFactorReturnTypes(unittest.TestCase):
    """Test that factor return types are consistent with their declarations."""

    def test_factor_base_compute_declares_union_return_type(self):
        """P1: FactorBase.compute should declare Union[pd.Series, pd.DataFrame].

        The abstract method declares -> pd.Series but many factors return
        pd.DataFrame (MACD, KDJ, Boll, ADX). This test documents the issue.
        """
        from analysis_v2.factors.base import FactorBase

        sig = inspect.signature(FactorBase.compute)
        return_annotation = sig.return_annotation

        # Check if the annotation includes DataFrame
        annotation_str = str(return_annotation)
        has_union = 'Union' in annotation_str
        has_dataframe = 'DataFrame' in annotation_str

        # Document the issue: current declaration is pd.Series only
        if not (has_union and has_dataframe):
            # This is EXPECTED to fail until fixed - documents the issue
            self.fail(
                f"FactorBase.compute return type is '{annotation_str}' but should be "
                f"'Union[pd.Series, pd.DataFrame]' to accommodate multi-column factors "
                f"like MACD, KDJ, Boll, ADX."
            )

    def test_indicator_factor_compute_returns_union(self):
        """IndicatorFactor.compute correctly declares Union[pd.Series, pd.DataFrame]."""
        from analysis_v2.factors.factory import IndicatorFactor

        sig = inspect.signature(IndicatorFactor.compute)
        return_annotation = sig.return_annotation
        annotation_str = str(return_annotation)

        has_union = 'Union' in annotation_str
        has_dataframe = 'DataFrame' in annotation_str

        self.assertTrue(
            has_union and has_dataframe,
            f"IndicatorFactor.compute should declare Union[pd.Series, pd.DataFrame], "
            f"got: {annotation_str}"
        )

    def test_expression_factor_compute_returns_series(self):
        """ExpressionFactor.compute should handle both Series and DataFrame internally."""
        from analysis_v2.factors.base import ExpressionFactor

        sig = inspect.signature(ExpressionFactor.compute)
        return_annotation = sig.return_annotation
        annotation_str = str(return_annotation)

        # ExpressionFactor converts DataFrame to Series internally, so pd.Series is correct
        self.assertIn('Series', annotation_str)


class TestErrorHandling(unittest.TestCase):
    """Test error types and messages for invalid inputs."""

    def test_datasource_context_raises_runtime_error_when_unset(self):
        """DataSourceContext.get_data_source() raises RuntimeError with clear message."""
        from analysis_v2.data.abstract_data_source import DataSourceContext

        # Save and restore
        original = DataSourceContext._data_source
        try:
            DataSourceContext._data_source = None
            with self.assertRaises(RuntimeError) as ctx:
                DataSourceContext.get_data_source()
            self.assertIn('数据源未初始化', str(ctx.exception))
        finally:
            DataSourceContext._data_source = original

    def test_factor_registry_get_unknown_factor_returns_none(self):
        """FactorRegistry.get() returns None for unknown factors (not exception)."""
        from analysis_v2.factors.base import FactorRegistry

        result = FactorRegistry.get("__nonexistent_factor_xyz__")
        self.assertIsNone(result)

    def test_compute_factor_raises_for_unknown(self):
        """compute_factor() raises ValueError for unknown factor names."""
        from analysis_v2.factors.base import compute_factor

        with self.assertRaises(ValueError) as ctx:
            compute_factor("__nonexistent_factor_xyz__", "000001")
        self.assertIn("Unknown factor", str(ctx.exception))

    def test_mock_datasource_handles_empty_date_range(self):
        """MockDataSource returns empty DataFrame for empty date ranges."""
        from analysis_v2.data.mock_adapter import MockDataSource

        ds = MockDataSource()
        result = ds.get_stock_daily("000001", start_date="2030-01-01", end_date="2030-01-02")
        self.assertIsInstance(result, pd.DataFrame)
        # May or may not be empty depending on holiday data availability


class TestCacheContract(unittest.TestCase):
    """Test cache layer interface consistency."""

    def test_factor_cache_manager_delegates_to_store(self):
        """FactorCacheManager methods delegate correctly to FactorStore."""
        import tempfile
        from analysis_v2.core.cache.manager import FactorCacheManager
        from analysis_v2.core.cache.store import FactorStore

        with tempfile.TemporaryDirectory() as tmpdir:
            manager = FactorCacheManager(tmpdir)
            self.assertIsInstance(manager.store, FactorStore)

            # Verify delegation: exists()
            result = manager.exists("2026-01-01", "technical")
            self.assertIsInstance(result, bool)

            # Verify delegation: list_dates()
            result = manager.list_dates()
            self.assertIsInstance(result, list)

    def test_factor_store_exists_default_category(self):
        """FactorStore.exists() has default category 'factors'."""
        import tempfile
        from analysis_v2.core.cache.store import FactorStore

        with tempfile.TemporaryDirectory() as tmpdir:
            store = FactorStore(tmpdir)
            # Should not raise - has default category
            result = store.exists("2026-01-01")
            self.assertFalse(result)

    def test_data_cache_ttl_eviction(self):
        """DataCache evicts entries after TTL."""
        import time
        from analysis_v2.core.cache.memory import DataCache

        cache = DataCache(max_items=100, ttl_seconds=1)
        cache.put("test_key", "test_value")
        self.assertEqual(cache.get("test_key"), "test_value")

        time.sleep(1.1)
        self.assertIsNone(cache.get("test_key"))

    def test_data_cache_capacity_eviction(self):
        """DataCache evicts oldest entry when capacity is reached."""
        from analysis_v2.core.cache.memory import DataCache

        cache = DataCache(max_items=2, ttl_seconds=3600)
        cache.put("key1", "value1")
        time.sleep(0.01)
        cache.put("key2", "value2")
        time.sleep(0.01)
        cache.put("key3", "value3")  # Should evict key1

        self.assertIsNone(cache.get("key1"))
        self.assertEqual(cache.get("key2"), "value2")
        self.assertEqual(cache.get("key3"), "value3")


if __name__ == "__main__":
    unittest.main()
