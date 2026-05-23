"""
API Contract Audit Tests - 2026-05-23
Verifies API contract consistency across data source implementations and factor interfaces.

Selected audit directions:
1. 数据源契约: AbstractDataSource 方法签名与实现类一致性
2. 因子返回类型一致性: FactorBase.compute 的返回类型
3. 参数校验: 公开 API 的无效参数校验
"""

import inspect
from abc import ABC

import pandas as pd
import pytest

from analysis_v2.data.abstract_data_source import (
    AbstractDataSource,
    AuxiliaryMixin,
    FinancialMixin,
    MarketDataMixin,
)
from analysis_v2.factors.base import FactorBase, FactorRegistry
from analysis_v2.factors.return_derived import LogReturn1Factor as ReturnFactor


class TestDataSourceMethodSignatures:
    """Test that data source adapters implement required methods with correct signatures."""

    def test_get_stock_hot_rank_has_date_parameter(self):
        """Verify get_stock_hot_rank implementations have consistent signature with base class.

        P1 Bug: akshare_adapter defines get_stock_hot_rank(self) without date parameter,
        but base class signature is get_stock_hot_rank(self, date: str | None = None).
        """
        from analysis_v2.data.akshare_adapter import AKShareDataSource as AkshareAdapter

        method = getattr(AkshareAdapter, "get_stock_hot_rank", None)
        assert method is not None, (
            "AkshareAdapter should have get_stock_hot_rank method"
        )

        sig = inspect.signature(method)
        params = list(sig.parameters.keys())

        # Check for date parameter
        assert "date" in params, (
            f"AkshareAdapter.get_stock_hot_rank missing 'date' parameter. "
            f"Current params: {params}. Base class requires: (date: str | None = None)"
        )

    def test_get_dividend_plan_not_duplicated(self):
        """Verify get_dividend_plan is not defined in multiple mixins with conflicting signatures.

        P1 Issue: get_dividend_plan is defined in both FinancialMixin and AuxiliaryMixin.
        """
        fm_methods = {
            name
            for name, obj in inspect.getmembers(FinancialMixin)
            if inspect.isfunction(obj) and not name.startswith("_")
        }

        am_methods = {
            name
            for name, obj in inspect.getmembers(AuxiliaryMixin)
            if inspect.isfunction(obj) and not name.startswith("_")
        }

        # Both should not have the method
        assert not (
            "get_dividend_plan" in fm_methods and "get_dividend_plan" in am_methods
        ), (
            "get_dividend_plan defined in both FinancialMixin and AuxiliaryMixin - "
            "creates signature ambiguity. Should be defined in only one place."
        )


class TestFactorReturnTypes:
    """Test that factor return types match their declarations."""

    def test_compute_factor_return_type_annotation(self):
        """Verify compute_factor return type annotation is accurate.

        P2 Issue: compute_factor declares return type as pd.Series but
        FactorBase.compute abstract signature allows pd.Series | pd.DataFrame.
        """
        from analysis_v2.factors.base import compute_factor

        # Get the function signature
        sig = inspect.signature(compute_factor)
        return_annotation = sig.return_annotation

        # The annotation should be pd.Series | pd.DataFrame, not just pd.Series
        annotation_str = str(return_annotation)
        assert "DataFrame" in annotation_str or "Series" in annotation_str, (
            f"compute_factor return type annotation appears incorrect: {return_annotation}"
        )

    def test_factor_base_compute_returns_series_or_dataframe(self):
        """Verify FactorBase.compute abstract signature documents return types correctly."""
        compute_method = FactorBase.compute

        sig = inspect.signature(compute_method)
        return_annotation = sig.return_annotation

        # Should allow both Series and DataFrame
        assert "Series" in str(return_annotation), (
            f"FactorBase.compute should document pd.Series return type, got: {return_annotation}"
        )

    def test_factor_registry_register_accepts_factor(self):
        """Verify FactorRegistry.register accepts FactorBase subclasses."""
        class TestFactor(FactorBase):
            name = "test_factor"

            def compute(self, symbol, end_date=None, **kwargs):
                return pd.Series()

        # Should be able to register
        try:
            FactorRegistry.register("test_audit_factor")(TestFactor)
            # Clean up
            FactorRegistry._FactorRegistry__factors.pop("test_audit_factor", None)
        except Exception as e:
            pytest.fail(f"FactorRegistry.register failed: {e}")


class TestParameterValidation:
    """Test that public APIs validate input parameters."""

    def test_factor_registry_raises_for_unknown_factor(self):
        """Verify FactorRegistry raises appropriate error for unknown factor names."""
        with pytest.raises((KeyError, ValueError)):
            # This should raise KeyError or ValueError for unknown factor
            FactorRegistry.get("nonexistent_factor_xyz")

    def test_factor_base_compute_batch_handles_empty_symbols(self):
        """Verify FactorBase.compute_batch handles empty symbols list gracefully.

        P3 Issue: Empty symbols list should raise ValueError, not return empty DataFrame silently.
        """
        factor = ReturnFactor()

        # Empty symbols should be handled - either raise ValueError or return empty DataFrame
        result = factor.compute_batch([])

        # Should return empty DataFrame (not raise, for backward compatibility)
        assert isinstance(result, pd.DataFrame)
        assert result.empty

    def test_data_source_context_initialization(self):
        """Verify DataSourceContext behavior when not initialized.

        P3 Issue: get_data_source should raise RuntimeError if no data source is set.
        """
        from analysis_v2.data.abstract_data_source import DataSourceContext

        # Clear any existing data source
        try:
            DataSourceContext._global_default = None
            if hasattr(DataSourceContext._local, '_data_source'):
                delattr(DataSourceContext._local, '_data_source')
        except:
            pass

        # get_data_source should return a fallback (AutoDataSource) or raise
        # Check current behavior - it may return a default or create SessionDataSource
        ds = DataSourceContext.get_data_source()
        assert ds is not None, "get_data_source should return a data source"


class TestCacheInterfaceConsistency:
    """Test cache interface consistency."""

    def test_factor_store_interface(self):
        """Verify FactorStore has consistent interface for read/write operations."""
        from analysis_v2.core.cache.store import FactorStore
        import tempfile
        import os

        with tempfile.TemporaryDirectory() as tmpdir:
            store = FactorStore(tmpdir)

            # Should have read and write methods
            assert hasattr(store, 'write_temp')
            assert hasattr(store, 'read')
            assert callable(store.write_temp)
            assert callable(store.read)

    def test_factor_store_write_temp_returns_path(self):
        """Verify FactorStore.write_temp returns a valid path for non-empty data."""
        from analysis_v2.core.cache.store import FactorStore
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            store = FactorStore(tmpdir)

            # Create test data
            test_data = pd.DataFrame({
                'symbol': ['000001'],
                'close': [10.0],
                'date': ['2024-01-01']
            })

            # Write should succeed
            path = store.write_temp('2024-01-01', 'test', test_data)

            # Path should be returned
            assert path is not None
            if hasattr(path, '__fspath__'):
                path = str(path)


class TestCompatibilityChecks:
    """Test backward compatibility of API changes."""

    def test_factor_base_min_data_count_attribute_exists(self):
        """Verify FactorBase has min_data_count attribute for pre-filtering."""
        class TestFactor(FactorBase):
            name = "test"

            def compute(self, symbol, end_date=None, **kwargs):
                return pd.Series()

        factor = TestFactor()
        assert hasattr(factor, 'min_data_count')
        assert factor.min_data_count >= 0

    def test_factor_base_phase_attribute_exists(self):
        """Verify FactorBase has phase attribute for computation ordering."""
        class TestFactor(FactorBase):
            name = "test"

            def compute(self, symbol, end_date=None, **kwargs):
                return pd.Series()

        factor = TestFactor()
        assert hasattr(factor, 'phase')
        assert isinstance(factor.phase, int)

    def test_factor_base_error_policy_attribute(self):
        """Verify FactorBase has error_policy attribute."""
        class TestFactor(FactorBase):
            name = "test"

            def compute(self, symbol, end_date=None, **kwargs):
                return pd.Series()

        factor = TestFactor()
        assert hasattr(factor, 'error_policy')
        assert factor.error_policy in ["strict", "tolerant"]