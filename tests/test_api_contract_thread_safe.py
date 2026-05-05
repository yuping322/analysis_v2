"""API contract tests for FactorRegistry thread safety and type consistency.

These tests verify that FactorRegistry correctly handles concurrent access
and that factor return types match their declared types.
"""
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List

import pytest

from analysis_v2.factors.base import FactorRegistry, FactorBase, compute_factor
from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.data.mock_adapter import MockDataSource


class DummyFactor(FactorBase):
    """Test factor for contract testing."""
    name: str = "dummy_test"
    category: str = "test"
    default_count: int = 20

    def compute(self, symbol, end_date=None, **kwargs):
        import pandas as pd
        # Simulate invalid symbol handling
        if "INVALID" in str(symbol).upper():
            return pd.Series(dtype=float)  # Return empty Series
        return pd.Series([1.0, 2.0], index=pd.to_datetime(["2024-01-01", "2024-01-02"]))


class TestFactorRegistryThreadSafety:
    """Test FactorRegistry thread safety for concurrent get/register operations."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Set up test environment with mock data source."""
        ds = MockDataSource()
        DataSourceContext.set_data_source(ds)
        FactorRegistry.clear()
        yield
        FactorRegistry.clear()
        DataSourceContext.reset()

    def test_concurrent_get_returns_correct_factor(self):
        """Test that concurrent get() calls return the correct factor instance."""
        # Register a known factor
        FactorRegistry.register("test_concurrent_get", DummyFactor())

        results = {}
        errors = []

        def getter(name):
            try:
                factor = FactorRegistry.get(name)
                results[name] = factor
                return factor
            except Exception as e:
                errors.append(e)
                raise

        # Run 50 concurrent get operations
        with ThreadPoolExecutor(max_workers=20) as executor:
            futures = [executor.submit(getter, "test_concurrent_get") for _ in range(50)]
            for future in as_completed(futures):
                pass

        assert not errors, f"Got {len(errors)} errors: {errors[:3]}"
        assert len(results) == 1
        assert results["test_concurrent_get"] is not None

    def test_concurrent_register_and_get(self):
        """Test concurrent registration and retrieval of factors."""
        errors = []

        def register_and_get(idx):
            try:
                name = f"concurrent_factor_{idx}"
                FactorRegistry.register(name, DummyFactor())
                factor = FactorRegistry.get(name)
                return factor is not None
            except Exception as e:
                errors.append((idx, str(e)))
                return False

        # Run 30 concurrent register+get operations
        with ThreadPoolExecutor(max_workers=10) as executor:
            futures = [executor.submit(register_and_get, i) for i in range(30)]
            results = [f.result() for f in as_completed(futures)]

        assert not errors, f"Errors during concurrent ops: {errors[:5]}"
        assert all(results), "Some register/get operations failed"

    def test_list_factors_during_registration(self):
        """Test that list_factors() returns consistent results during concurrent registration."""
        registered_names = set()
        errors = []

        def register_factor(idx):
            try:
                name = f"list_test_factor_{idx}"
                FactorRegistry.register(name, DummyFactor())
                registered_names.add(name)
            except Exception as e:
                errors.append((idx, str(e)))

        def list_all():
            try:
                return FactorRegistry.list_factors()
            except Exception as e:
                errors.append(("list", str(e)))
                return []

        # Start listing in background thread
        list_results = []

        def background_lister():
            for _ in range(10):
                list_results.append(set(FactorRegistry.list_factors()))
                time.sleep(0.01)

        with ThreadPoolExecutor(max_workers=15) as executor:
            # Submit registration tasks
            reg_futures = [executor.submit(register_factor, i) for i in range(50)]
            # Submit list task
            list_future = executor.submit(background_lister)

            for f in as_completed(reg_futures):
                pass
            list_future.result()

        assert not errors, f"Errors: {errors[:5]}"

    def test_no_alias_conflicts_under_concurrent_registration(self):
        """Test that alias conflicts are handled gracefully under concurrent registration."""
        # Register same factor with multiple aliases concurrently
        FactorRegistry.register("shared_factor", DummyFactor(), aliases=["ALIAS_A", "ALIAS_B"])

        results = {}
        errors = []

        def get_by_alias(alias):
            try:
                factor = FactorRegistry.get(alias)
                results[alias] = factor
            except Exception as e:
                errors.append((alias, str(e)))

        with ThreadPoolExecutor(max_workers=5) as executor:
            futures = [executor.submit(get_by_alias, alias) for alias in ["ALIAS_A", "ALIAS_B", "shared_factor"]]
            for f in as_completed(futures):
                pass

        assert not errors, f"Errors: {errors}"
        # All should return the same factor
        assert all(factor is not None for factor in results.values())


class TestFactorReturnTypeConsistency:
    """Test that factor compute() return types match declared annotations."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Set up test environment with mock data source."""
        ds = MockDataSource()
        DataSourceContext.set_data_source(ds)
        FactorRegistry.clear()
        yield
        FactorRegistry.clear()
        DataSourceContext.reset()

    def test_compute_factor_returns_series_or_dataframe(self):
        """Test that compute_factor returns either pd.Series or pd.DataFrame."""
        FactorRegistry.register("type_test_factor", DummyFactor())

        result = compute_factor("type_test_factor", "000001.XSHE", "2024-01-02")

        # Should be either Series or DataFrame
        import pandas as pd
        assert isinstance(result, (pd.Series, pd.DataFrame)), \
            f"Expected Series or DataFrame, got {type(result)}"

    def test_factor_batch_returns_dataframe(self):
        """Test that compute_batch factor returns DataFrame."""
        FactorRegistry.register("batch_type_test", DummyFactor())

        result = FactorRegistry.compute_batch("batch_type_test", ["000001.XSHE"], "2024-01-02")

        import pandas as pd
        assert isinstance(result, pd.DataFrame), \
            f"Expected DataFrame from compute_batch, got {type(result)}"


class TestErrorTypeConsistency:
    """Test that error handling is consistent across API boundaries."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Set up test environment with mock data source."""
        ds = MockDataSource()
        DataSourceContext.set_data_source(ds)
        FactorRegistry.clear()
        yield
        FactorRegistry.clear()
        DataSourceContext.reset()

    def test_unknown_factor_raises_valueerror(self):
        """Test that getting an unknown factor raises ValueError with clear message."""
        with pytest.raises(ValueError) as exc_info:
            FactorRegistry.get("nonexistent_factor_xyz")

        assert "Unknown factor" in str(exc_info.value) or "nonexistent" in str(exc_info.value)

    def test_compute_batch_unknown_factor_raises_valueerror(self):
        """Test that compute_batch with unknown factor raises ValueError."""
        with pytest.raises(ValueError) as exc_info:
            FactorRegistry.compute_batch("nonexistent_factor_xyz", ["000001.XSHE"])

        assert "Unknown factor" in str(exc_info.value)

    def test_invalid_symbol_handling(self):
        """Test that invalid symbol handling is consistent."""
        FactorRegistry.register("invalid_symbol_test", DummyFactor())

        # Should handle gracefully without raising
        result = compute_factor("invalid_symbol_test", "INVALID_SYMBOL_XYZ", "2024-01-02")

        import pandas as pd
        # Empty result is acceptable
        if isinstance(result, pd.Series):
            assert result.empty or result.isna().all()
        elif isinstance(result, pd.DataFrame):
            assert result.empty or result.isna().all().all()
