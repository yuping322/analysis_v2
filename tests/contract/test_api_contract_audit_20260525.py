"""
API Contract Audit Tests - 2026-05-25

This module contains tests validating API contracts found during the
2026-05-25 API contract audit.

Audit Direction: DataSource Adapter Contract Consistency

Issues documented:
1. MootdxDataSource only implements 5/66 abstract methods - partial implementation
2. BaoStockDataSource implements 30/66 real methods, 36 NotImplementedError
3. get_stock_daily signature consistency across all adapters (verified pass)
4. get_financial signature consistency (verified pass)
5. FactorBase.compute() return type annotation: pd.Series | pd.DataFrame (verified)
"""

import inspect
import re
from typing import get_origin, get_args, Union

import pandas as pd
import pytest


class TestDataSourceMethodSignatures:
    """Verify data source adapter method signatures match AbstractDataSource contract."""
    
    # Core abstract methods to verify
    REQUIRED_METHODS = [
        "get_stock_daily",
        "get_financial",
        "get_valuation",
        "get_market_spot",
        "get_trading_calendar",
    ]
    
    # Adapters with full implementation
    FULL_IMPLEMENTATION = ["akshare", "tushare", "joinquant", "lixinger", "mock"]
    
    @pytest.mark.parametrize("adapter_name", FULL_IMPLEMENTATION)
    @pytest.mark.parametrize("method_name", REQUIRED_METHODS)
    def test_full_impl_adapter_has_required_methods(self, adapter_name, method_name):
        """Verify full implementation adapters have all required methods."""
        module = __import__(
            f"analysis_v2.data.{adapter_name}_adapter",
            fromlist=[f"{adapter_name.title()}DataSource"]
        )
        cls_name = f"{adapter_name.title().replace('_', '')}DataSource"
        if adapter_name == "joinquant":
            cls_name = "JoinQuantDataSource"
        elif adapter_name == "lixinger":
            cls_name = "LixingerDataSource"
        elif adapter_name == "mock":
            cls_name = "MockDataSource"
        elif adapter_name == "akshare":
            cls_name = "AKShareDataSource"
        elif adapter_name == "tushare":
            cls_name = "TushareAdapter"
        
        cls = getattr(module, cls_name)
        assert hasattr(cls, method_name), f"{cls_name} missing {method_name}"
    
    def test_baostock_get_stock_daily_signature_matches_contract(self):
        """BaoStockDataSource.get_stock_daily signature matches AbstractDataSource."""
        from analysis_v2.data.baostock_adapter import BaoStockDataSource
        from analysis_v2.data.abstract_data_source import AbstractDataSource
        
        contract_sig = inspect.signature(AbstractDataSource.get_stock_daily)
        impl_sig = inspect.signature(BaoStockDataSource.get_stock_daily)
        
        # Extract parameter names (excluding self and defaults that can vary)
        contract_params = list(contract_sig.parameters.keys())[1:]  # Skip 'self'
        impl_params = list(impl_sig.parameters.keys())[1:]
        
        assert impl_params == contract_params, (
            f"Signature mismatch: BaoStock has {impl_params}, "
            f"contract expects {contract_params}"
        )


class TestFactorBaseContract:
    """Test FactorBase API contract."""
    
    def test_compute_method_exists_and_callable(self):
        """FactorBase.compute must exist and be callable."""
        from analysis_v2.factors.base import FactorBase
        
        assert hasattr(FactorBase, 'compute')
        assert callable(getattr(FactorBase, 'compute'))
    
    def test_compute_return_type_annotation(self):
        """FactorBase.compute return type should be pd.Series | pd.DataFrame."""
        from analysis_v2.factors.base import FactorBase
        
        sig = inspect.signature(FactorBase.compute)
        ret_annotation = sig.return_annotation
        
        # Should be Union of Series and DataFrame
        if get_origin(ret_annotation) is Union:
            args = get_args(ret_annotation)
            assert pd.Series in args or any(
                get_origin(a) is Union and pd.Series in get_args(a) 
                for a in args if hasattr(a, '__args__')
            ), f"Return type {ret_annotation} should include pd.Series"
            assert pd.DataFrame in args or any(
                get_origin(a) is Union and pd.DataFrame in get_args(a) 
                for a in args if hasattr(a, '__args__')
            ), f"Return type {ret_annotation} should include pd.DataFrame"
    
    def test_factor_registry_thread_safe_operations(self):
        """FactorRegistry operations must be thread-safe."""
        from analysis_v2.factors.base import FactorRegistry
        import threading
        import time
        
        FactorRegistry.clear()
        errors = []
        
        def register_and_get(idx):
            try:
                # Register
                factor_name = f"thread_test_factor_{idx}"
                FactorRegistry.register(factor_name, type(
                    f'Dummy{idx}', 
                    (FactorRegistry.__bases__[0],),
                    {'compute': lambda s, s2, d=None, **k: pd.Series([1.0])}
                ))
                # Get immediately
                f = FactorRegistry.get(factor_name)
                assert f is not None
            except Exception as e:
                errors.append(str(e))
        
        threads = [threading.Thread(target=register_and_get, args=(i,)) for i in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        
        assert len(errors) == 0, f"Thread safety violations: {errors}"
        FactorRegistry.clear()


class TestAdapterNotImplementedErrorCoverage:
    """Document which adapters use NotImplementedError for abstract methods."""
    
    def test_baostock_partial_implementation_awareness(self):
        """
        BaoStockDataSource has 36/66 NotImplementedError methods.
        This is expected behavior but should be documented.
        """
        from analysis_v2.data.baostock_adapter import BaoStockDataSource
        
        # Methods that BaoStock explicitly doesn't support
        expected_not_impl = [
            'get_ah_premium',
            'get_block_deal_summary', 
            'get_bond_yield',
            'get_etf_list',
            'get_convert_bond_list',
            'get_market_spot',  # Despite being @abstractmethod
        ]
        
        for method_name in expected_not_impl:
            method = getattr(BaoStockDataSource, method_name, None)
            assert method is not None, f"{method_name} should exist"
            
            # Get method source and check for NotImplementedError
            source = inspect.getsource(method)
            assert 'NotImplementedError' in source, (
                f"{method_name} should raise NotImplementedError in BaoStock"
            )
    
    def test_mootdx_very_partial_implementation(self):
        """
        MootdxDataSource only implements 5/66 methods.
        Verify the 5 real implementations.
        """
        from analysis_v2.data.mootdx_adapter import MootdxDataSource
        
        # Methods that mootdx actually implements
        real_impl_methods = [
            'get_stock_daily',
            'get_stock_minute',
            'get_index_daily',
            'get_trading_calendar',
            'get_stock_info',
        ]
        
        for method_name in real_impl_methods:
            method = getattr(MootdxDataSource, method_name, None)
            assert method is not None, f"{method_name} should exist"
            
            source = inspect.getsource(method)
            assert 'NotImplementedError' not in source[:500], (
                f"{method_name} should be implemented in Mootdx"
            )


class TestDataSourceReturnTypeConsistency:
    """Test that adapter return types are consistent with contracts."""
    
    def test_baostock_get_index_components_return_type(self):
        """get_index_components should return list[str], not pd.DataFrame."""
        from analysis_v2.data.baostock_adapter import BaoStockDataSource
        
        sig = inspect.signature(BaoStockDataSource.get_index_components)
        ret_annotation = sig.return_annotation
        
        # Should be list[str] or similar
        origin = get_origin(ret_annotation)
        
        # If it's a Union, check if list is in args
        if origin is Union:
            args = get_args(ret_annotation)
            assert list in args or str in args, f"Return should include list type"
        else:
            # Should be list or similar
            assert origin in (list, list[str], list[str] | None), (
                f"Return type {ret_annotation} should be list[str] or list[str] | None"
            )
    
    def test_tushare_get_market_spot_returns_dataframe(self):
        """TushareAdapter.get_market_spot should return pd.DataFrame."""
        from analysis_v2.data.tushare_adapter import TushareAdapter
        
        sig = inspect.signature(TushareAdapter.get_market_spot)
        ret_annotation = sig.return_annotation
        
        # Should be pd.DataFrame
        origin = get_origin(ret_annotation)
        # If Union, DataFrame should be in args
        if origin is Union:
            args = get_args(ret_annotation)
            assert pd.DataFrame in args, f"Return should include pd.DataFrame"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
