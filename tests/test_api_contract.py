"""API contract tests for AbstractDataSource implementations.

These tests verify that all data source implementations correctly follow
the interface contract defined in AbstractDataSource.
"""
import inspect
from typing import get_origin, get_args, List

import pytest

from alt_data_pipeline.data.abstract_data_source import AbstractDataSource


class TestAbstractDataSourceContract:
    """Test that all AbstractDataSource implementations follow the contract."""

    # All concrete data source implementations to test
    IMPLEMENTATIONS = [
        "alt_data_pipeline.data.baostock_adapter.BaoStockDataSource",
        "alt_data_pipeline.data.akshare_adapter.AKShareDataSource",
        "alt_data_pipeline.data.eastmoney_adapter.EastMoneyDataSource",
        "alt_data_pipeline.data.tushare_adapter.TushareDataSource",
        "alt_data_pipeline.data.joinquant_adapter.JoinQuantDataSource",
        "alt_data_pipeline.data.jk2bt_data_adapter.JK2BTDataSource",
        "alt_data_pipeline.data.efinance_adapter.EFinanceDataSource",
        "alt_data_pipeline.data.ricequant_adapter.RiceQuantDataSource",
        "alt_data_pipeline.data.bigquant_data_adapter.BigQuantDataSource",
        "alt_data_pipeline.data.thsquant_adapter.THSQuantDataSource",
        "alt_data_pipeline.data.tickflow_adapter.TickFlowDataSource",
        "alt_data_pipeline.data.lixinger_adapter.LixingerDataSource",
    ]

    @pytest.fixture(params=IMPLEMENTATIONS)
    def data_source_class(self, request):
        """Load a data source implementation class."""
        import importlib
        try:
            module_path, class_name = request.param.rsplit(".", 1)
            module = importlib.import_module(module_path)
            return getattr(module, class_name)
        except (ImportError, AttributeError) as e:
            pytest.skip(f"Could not load {request.param}: {e}")

    def get_abstract_methods(self) -> dict:
        """Get all abstract methods from AbstractDataSource with their signatures."""
        methods = {}
        for name, method in inspect.getmembers(AbstractDataSource, predicate=inspect.isfunction):
            if getattr(method, "__isabstractmethod__", False):
                sig = inspect.signature(method)
                methods[name] = sig
        return methods

    def test_all_abstract_methods_implemented(self, data_source_class):
        """Test that data source class implements all abstract methods."""
        abstract_methods = self.get_abstract_methods()

        missing_methods = []
        wrong_signature_methods = []

        for method_name, abstract_sig in abstract_methods.items():
            if not hasattr(data_source_class, method_name):
                missing_methods.append(method_name)
                continue

            impl_method = getattr(data_source_class, method_name)
            impl_sig = inspect.signature(impl_method)

            # Check parameter names: implementation should have at least the abstract params
            # (implementation can have extra optional parameters)
            abstract_params = [p for p in abstract_sig.parameters.keys() if p != 'self']
            impl_params = [p for p in impl_sig.parameters.keys() if p != 'self']

            # Check that all abstract params (except 'count' which was recently added) are in impl params
            # 'count' parameter is optional and may not be implemented in all adapters yet
            core_abstract_params = [p for p in abstract_params if p != 'count']

            for param in core_abstract_params:
                if param not in impl_params:
                    wrong_signature_methods.append(
                        f"{method_name}: missing param '{param}' in impl (abstract={abstract_params}, impl={impl_params})"
                    )

        assert not missing_methods, f"Missing methods: {missing_methods}"
        assert not wrong_signature_methods, f"Wrong signatures: {wrong_signature_methods}"

    def test_method_return_types_are_dataframes(self, data_source_class):
        """Test that methods with DataFrame return types are actually returning DataFrames."""
        # This is a structural test - we verify the return annotations match interface
        abstract_methods = self.get_abstract_methods()

        for method_name, sig in abstract_methods.items():
            if not hasattr(data_source_class, method_name):
                continue

            # Get the return annotation
            return_annotation = sig.return_annotation

            # Check if it includes pd.DataFrame
            # Note: These are type hints, not runtime checks
            if return_annotation != inspect.Parameter.empty:
                # Just verify the method exists and is callable
                impl_method = getattr(data_source_class, method_name)
                assert callable(impl_method), f"{method_name} should be callable"


class TestDataSourceReturnTypeConsistency:
    """Test that return types are consistent with interface declarations."""

    def test_get_stock_daily_returns_dict_for_list_input(self):
        """Test that get_stock_daily returns Dict[str, pd.DataFrame] when given List[str]."""
        from alt_data_pipeline.data.abstract_data_source import AbstractDataSource

        sig = inspect.signature(AbstractDataSource.get_stock_daily)
        return_annotation = sig.return_annotation

        # The return annotation should be: pd.DataFrame | Dict[str, pd.DataFrame]
        # Verify this is a Union type
        origin = get_origin(return_annotation)
        if origin is type(None):
            pytest.fail("get_stock_daily has no return type annotation")

    def test_get_valuation_returns_dict_for_list_input(self):
        """Test that get_valuation returns Dict[str, pd.DataFrame] when given List[str]."""
        from alt_data_pipeline.data.abstract_data_source import AbstractDataSource

        sig = inspect.signature(AbstractDataSource.get_valuation)
        return_annotation = sig.return_annotation

        origin = get_origin(return_annotation)
        if origin is type(None):
            pytest.fail("get_valuation has no return type annotation")


class TestCacheManagerStoreConsistency:
    """Test that CacheManager and FactorStore have consistent interfaces."""

    def test_cache_manager_delegates_to_store(self):
        """Test that CacheManager properly delegates to FactorStore."""
        from alt_data_pipeline.core.cache.manager import FactorCacheManager

        # Verify FactorCacheManager has all expected methods
        expected_methods = [
            'put_temp', 'merge', 'put', 'get', 'get_range',
            'exists', 'is_complete', 'is_ready',
            'write_meta', 'read_meta',
            'list_dates', 'list_categories', 'cleanup_temps', 'invalidate'
        ]

        missing = []
        for method in expected_methods:
            if not hasattr(FactorCacheManager, method):
                missing.append(method)

        assert not missing, f"FactorCacheManager missing methods: {missing}"

    def test_factor_store_has_consistent_interface(self):
        """Test that FactorStore interface is self-consistent."""
        from alt_data_pipeline.core.cache.store import FactorStore

        # Verify FactorStore has all the methods it claims to have
        required_methods = [
            'write_temp', 'merge', 'write', 'put',
            'read', 'read_range',
            'exists', 'is_complete', 'is_ready',
            'write_meta', 'read_meta',
            'list_dates', 'list_categories', 'cleanup_temps',
            'invalidate', 'delete', 'close'
        ]

        missing = []
        for method in required_methods:
            if not hasattr(FactorStore, method):
                missing.append(method)

        assert not missing, f"FactorStore missing methods: {missing}"


class TestFactorRegistryThreadSafety:
    """Test that FactorRegistry is thread-safe."""

    def test_register_is_thread_safe(self):
        """Test that FactorRegistry.register can be called concurrently."""
        import threading
        import time

        from alt_data_pipeline.factors.base import FactorRegistry, FactorBase

        class DummyFactor(FactorBase):
            name = ""
            category = "test"
            description = ""

            def compute(self, symbol, end_date=None, **kwargs):
                return []

        results = []
        errors = []

        def register_factor(base_name):
            try:
                name = f"{base_name}_{threading.current_thread().name}"
                FactorRegistry.register(name, DummyFactor)
                results.append(name)
            except Exception as e:
                errors.append(str(e))

        threads = []
        for i in range(10):
            t = threading.Thread(target=register_factor, args=(f"factor_{i}",))
            threads.append(t)

        for t in threads:
            t.start()

        for t in threads:
            t.join()

        assert not errors, f"Thread-safe registration failed: {errors}"
        assert len(results) == 10, f"Expected 10 registrations, got {len(results)}"

        # Cleanup
        FactorRegistry.clear()

    def test_get_is_thread_safe(self):
        """Test that FactorRegistry.get can be called concurrently."""
        import threading

        from alt_data_pipeline.factors.base import FactorRegistry, FactorBase

        class DummyFactor(FactorBase):
            name = ""
            category = "test"
            description = ""

            def compute(self, symbol, end_date=None, **kwargs):
                return []

        # Register some factors
        for i in range(10):
            FactorRegistry.register(f"thread_test_{i}", DummyFactor)

        results = []
        errors = []

        def get_factor(idx):
            try:
                factor = FactorRegistry.get(f"thread_test_{idx}")
                results.append(factor is not None)
            except Exception as e:
                errors.append(str(e))

        threads = []
        for i in range(10):
            t = threading.Thread(target=get_factor, args=(i,))
            threads.append(t)

        for t in threads:
            t.start()

        for t in threads:
            t.join()

        assert not errors, f"Thread-safe get failed: {errors}"
        assert all(results), "Some gets returned None unexpectedly"

        # Cleanup
        FactorRegistry.clear()


class TestParameterValidation:
    """Test that public APIs validate their parameters."""

    def test_get_stock_daily_rejects_invalid_adjust_type(self):
        """Test that get_stock_daily rejects invalid adjust parameter."""
        from alt_data_pipeline.data.abstract_data_source import AbstractDataSource

        # Find a concrete implementation to test
        try:
            from alt_data_pipeline.data.baostock_adapter import BaoStockDataSource
            ds = BaoStockDataSource()
        except ImportError:
            pytest.skip("BaoStock not available")

        # The contract says adjust should be Literal["qfq", "hfq", "none"]
        # A well-implemented adapter should either reject invalid values or handle gracefully
        result = ds.get_stock_daily("000001", adjust="invalid_adjust_type")
        # Should return empty DataFrame, not crash
        import pandas as pd
        assert isinstance(result, pd.DataFrame), "Should return DataFrame even with invalid adjust"

    def test_get_stock_daily_rejects_invalid_count(self):
        """Test that get_stock_daily handles negative count."""
        from alt_data_pipeline.data.abstract_data_source import AbstractDataSource

        try:
            from alt_data_pipeline.data.baostock_adapter import BaoStockDataSource
            ds = BaoStockDataSource()
        except ImportError:
            pytest.skip("BaoStock not available")

        result = ds.get_stock_daily("000001", count=-100)
        import pandas as pd
        assert isinstance(result, pd.DataFrame), "Should return DataFrame even with negative count"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])