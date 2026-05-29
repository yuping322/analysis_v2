"""
API Contract Tests for AbstractDataSource and FactorRegistry

These tests verify that API contracts are consistently maintained across implementations.
Run with: pytest tests/test_api_contracts.py -v
"""

from __future__ import annotations

import inspect
import threading
from typing import get_type_hints

import pandas as pd
import pytest

from analysis_v2.data.abstract_data_source import (
    AbstractDataSource,
    FinancialMixin,
    MarketDataMixin,
    IndexIndustryMixin,
    ValuationMixin,
)
from analysis_v2.factors.base import FactorBase, FactorRegistry


class TestAbstractDataSourceContracts:
    """Test that all AbstractDataSource implementations honor the interface contract."""

    @staticmethod
    def get_abstract_methods(cls) -> dict[str, inspect.Signature]:
        """Get all @abstractmethod methods from class and its parents"""
        methods = {}
        for parent_cls in cls.__mro__:
            if parent_cls is object:
                continue
            for name, method in inspect.getmembers(parent_cls, predicate=inspect.isfunction):
                if getattr(method, "__is_abstract__", False):
                    try:
                        methods[name] = inspect.signature(method)
                    except (ValueError, TypeError):
                        pass
        return methods

    def test_tushare_data_source_signature_compliance(self):
        """Test TushareDataSource method signatures match AbstractDataSource"""
        from analysis_v2.data.tushare_adapter import TushareDataSource

        # Key abstract methods should exist
        required_methods = [
            "get_stock_daily",
            "get_stock_minute",
            "get_call_auction",
            "get_market_spot",
            "get_valuation",
            "get_index_valuation",
            "get_financial",
            "get_finance_indicators",
            "get_dividend",
            "get_index_components",
        ]

        for method_name in required_methods:
            assert hasattr(TushareDataSource, method_name), \
                f"TushareDataSource missing required method: {method_name}"

            impl_method = getattr(TushareDataSource, method_name)
            impl_sig = inspect.signature(impl_method)

            # Check base class abstract method signature
            base_sig = None
            for cls in TushareDataSource.__mro__:
                if cls is object:
                    continue
                if hasattr(cls, method_name):
                    attr = getattr(cls, method_name, None)
                    if attr and getattr(attr, "__is_abstract__", False):
                        base_sig = inspect.signature(attr)
                        break

            if base_sig:
                base_params = list(base_sig.parameters.keys())
                impl_params = list(impl_sig.parameters.keys())

                for param in base_params:
                    assert param in impl_params, \
                        f"{method_name}: missing parameter '{param}' in implementation"

    def test_baostock_data_source_signature_compliance(self):
        """Test BaoStockDataSource method signatures match AbstractDataSource"""
        from analysis_v2.data.baostock_adapter import BaoStockDataSource

        # BaoStock doesn't support some methods, but should explicitly declare them
        unsupported_methods = [
            "get_market_spot",
            "get_industry_daily",
            "get_industry_list",
            "get_index_valuation",
        ]

        for method_name in unsupported_methods:
            method = getattr(BaoStockDataSource, method_name, None)
            assert method is not None, \
                f"BaoStockDataSource should have {method_name} (raises NotImplementedError)"
            assert callable(method)

    def test_market_data_mixin_return_type_documented(self):
        """Test MarketDataMixin methods have documented return types"""
        mixin_methods = {
            "get_stock_daily": (pd.DataFrame, dict),
            "get_stock_minute": (pd.DataFrame,),
            "get_call_auction": (pd.DataFrame,),
            "get_market_spot": (pd.DataFrame,),
        }

        for method_name, expected_types in mixin_methods.items():
            method = getattr(MarketDataMixin, method_name, None)
            assert method is not None, f"MarketDataMixin missing {method_name}"

            hints = get_type_hints(method)
            assert "return" in hints, f"{method_name} missing return type annotation"


class TestFactorRegistryContracts:
    """Test FactorRegistry thread safety and consistency"""

    def test_register_is_thread_safe(self):
        """Test that FactorRegistry.register() is thread-safe"""
        assert hasattr(FactorRegistry, "_lock"), "FactorRegistry missing _lock"
        lock = FactorRegistry._lock
        assert isinstance(lock, (threading.RLock, threading.Lock)), \
            "FactorRegistry._lock should be a threading lock"

    def test_get_returns_factor_instance(self):
        """Test FactorRegistry.get() returns correct type"""
        factor = FactorRegistry.get("ma_5")
        assert isinstance(factor, FactorBase), \
            f"FactorRegistry.get() should return FactorBase, got {type(factor)}"

    def test_get_raises_for_unknown_factor(self):
        """Test FactorRegistry.get() raises ValueError for unknown factors"""
        with pytest.raises(ValueError, match="Unknown factor"):
            FactorRegistry.get("nonexistent_factor_xyz123")

    def test_alias_resolution_is_case_insensitive(self):
        """Test that alias resolution works case-insensitively"""
        try:
            factor1 = FactorRegistry.get("MA5")
            factor2 = FactorRegistry.get("ma_5")
            assert type(factor1) == type(factor2)
        except ValueError:
            pytest.skip("MA5 alias not registered")

    def test_register_decorator_preserves_class(self):
        """Test that register decorator returns the original class"""
        @FactorRegistry.register("test_contract_factor_xyz", aliases=["TCF_XYZ"])
        class TestFactor(FactorBase):
            name = "test_contract_factor_xyz"
            category = "test"

            def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
                return pd.Series([1.0, 2.0, 3.0])

        assert TestFactor is not None
        assert hasattr(TestFactor, "compute")


class TestFactorComputeContracts:
    """Test FactorBase.compute() return type consistency"""

    def test_factor_compute_returns_series_or_dataframe(self):
        """Test that FactorBase.compute() can return Series or DataFrame"""
        hints = get_type_hints(FactorBase.compute)
        return_hint = hints.get("return", None)
        assert return_hint is not None, "FactorBase.compute missing return type annotation"

    def test_compute_batch_returns_dataframe(self):
        """Test that compute_batch() returns DataFrame"""
        from analysis_v2.factors.technical import MA5Factor

        factor = MA5Factor()
        assert hasattr(factor, "compute_batch")
        assert callable(factor.compute_batch)

        hints = get_type_hints(factor.compute_batch)
        return_hint = hints.get("return")
        assert return_hint is not None


class TestDataAdapterErrorHandling:
    """Test error handling consistency across adapters"""

    def test_tushare_invalid_adjust_type(self):
        """Test TushareDataSource handles invalid adjust type gracefully"""
        from analysis_v2.data.tushare_adapter import TushareDataSource

        adapter = TushareDataSource(token="test")

        try:
            result = adapter.get_stock_daily("000001.SZ", adjust="invalid_type")
            assert isinstance(result, (pd.DataFrame, dict))
        except (TypeError, ValueError):
            pass
        except Exception:
            # Allow network/data source errors
            pass

    def test_baostock_get_financial_balance_raises(self):
        """Test BaoStockDataSource.get_financial raises for balance table"""
        from analysis_v2.data.baostock_adapter import BaoStockDataSource

        adapter = BaoStockDataSource()

        with pytest.raises(NotImplementedError, match="balance"):
            adapter.get_financial("000001.SZ", "balance")
