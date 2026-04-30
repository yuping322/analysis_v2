"""
API Contract Verification Tests
Generated: 2026-04-30
Audit focus: AbstractDataSource contract, factor return types, error handling consistency
"""

import ast
import inspect
import pytest
import pandas as pd
from typing import get_type_hints, get_origin, get_args

# Test 1: AbstractDataSource method signature compliance
class TestDataSourceContract:
    """Verify all AbstractDataSource abstract methods are implemented correctly."""

    REQUIRED_ABSTRACT_METHODS = {
        "get_stock_daily": {"params": ["symbol", "start_date", "end_date", "count", "adjust"], "has_default": [False, True, True, True, True]},
        "get_stock_minute": {"params": ["symbol", "date", "freq"], "has_default": [False, False, True]},
        "get_valuation": {"params": ["symbol", "start_date", "end_date"], "has_default": [False, True, True]},
        "get_financial": {"params": ["symbol", "table", "period"], "has_default": [False, False, True]},
        "get_dividend": {"params": ["symbol"], "has_default": [False]},
        "get_trading_calendar": {"params": ["start_date", "end_date"], "has_default": [True, True]},
        "get_index_daily": {"params": ["symbol", "start_date", "end_date", "count"], "has_default": [False, True, True, True]},
        "get_industry_classification": {"params": ["symbols", "level"], "has_default": [False, True]},
        "get_market_spot": {"params": ["date"], "has_default": [False]},
        "get_limit_list": {"params": ["symbol", "start_date", "end_date"], "has_default": [False, True, True]},
        "get_call_auction": {"params": ["symbol", "date"], "has_default": [False, False]},
        "get_index_valuation": {"params": ["index_symbol", "start_date", "end_date"], "has_default": [False, True, True]},
    }

    ADAPTERS = [
        "akshare_adapter.AKShareDataSource",
        "baostock_adapter.BaoStockDataSource",
        "tushare_adapter.TushareDataSource",
        "eastmoney_adapter.EastMoneyDataSource",
        "efinance_adapter.EFinanceDataSource",
        "joinquant_adapter.JoinQuantDataSource",
        "lixinger_adapter.LixingerDataSource",
        "tickflow_adapter.TickFlowDataSource",
        "mock_adapter.MockDataSource",
    ]

    @pytest.mark.parametrize("adapter_path", ADAPTERS)
    def test_adapter_has_all_abstract_methods(self, adapter_path):
        """Test that each adapter has all required abstract methods."""
        module_path, class_name = adapter_path.split(".")
        module = __import__(f"analysis_v2.data.{module_path}", fromlist=[class_name])
        cls = getattr(module, class_name)
        
        # Get all public methods
        public_methods = {name for name in dir(cls) if not name.startswith("_")}
        
        missing = []
        for method_name, spec in self.REQUIRED_ABSTRACT_METHODS.items():
            if method_name not in public_methods:
                missing.append(method_name)
        
        assert len(missing) == 0, f"{adapter_path} missing methods: {missing}"

    @pytest.mark.parametrize("adapter_path", ADAPTERS)
    def test_adapter_method_signatures_compatible(self, adapter_path):
        """Test that adapter signatures are compatible with abstract base."""
        module_path, class_name = adapter_path.split(".")
        module = __import__(f"analysis_v2.data.{module_path}", fromlist=[class_name])
        cls = getattr(module, class_name)
        
        signature_issues = []
        for method_name, spec in self.REQUIRED_ABSTRACT_METHODS.items():
            if hasattr(cls, method_name):
                method = getattr(cls, method_name)
                sig = inspect.signature(method)
                params = list(sig.parameters.keys())
                
                # First param should be 'self'
                if params[0] != 'self':
                    signature_issues.append(f"{method_name}: first param is '{params[0]}', expected 'self'")
                
                # Required params (no defaults) must match abstract
                required_params = [p for p in spec["params"] if not spec["has_default"][spec["params"].index(p)]]
                for rp in required_params:
                    if rp not in params:
                        signature_issues.append(f"{method_name}: missing required param '{rp}'")
        
        assert len(signature_issues) == 0, f"{adapter_path} signature issues: {signature_issues[:5]}"


# Test 2: Factor return type annotation compliance
class TestFactorReturnTypes:
    """Verify factor compute() methods have correct return type annotations."""

    FACTOR_FILES = [
        "analysis_v2.factors.technical",
        "analysis_v2.factors.momentum",
        "analysis_v2.factors.volume",
        "analysis_v2.factors.financials",
        "analysis_v2.factors.sentiment",
    ]

    def test_factor_compute_returns_series_or_dataframe(self):
        """Test that factor compute() returns pd.Series or pd.DataFrame annotation."""
        violations = []
        
        for module_name in self.FACTOR_FILES:
            try:
                module = __import__(module_name, fromlist=[])
                for name in dir(module):
                    obj = getattr(module, name)
                    if inspect.isclass(obj) and hasattr(obj, "compute"):
                        compute_method = getattr(obj, "compute")
                        if hasattr(compute_method, "__annotations__"):
                            hints = compute_method.__annotations__
                            if "return" in hints:
                                ret_type = hints["return"]
                                # Check if Union includes pd.Series or pd.DataFrame
                                origin = get_origin(ret_type)
                                if origin is not None:
                                    args = get_args(ret_type)
                                    has_series = any("Series" in str(a) for a in args)
                                    has_df = any("DataFrame" in str(a) for a in args)
                                    if not (has_series or has_df):
                                        violations.append(f"{module_name}.{name}: return annotation {ret_type} doesn't include Series or DataFrame")
                                else:
                                    ret_str = str(ret_type)
                                    if not ("Series" in ret_str or "DataFrame" in ret_str):
                                        violations.append(f"{module_name}.{name}: return annotation {ret_type} is not Series/DataFrame")
                        else:
                            violations.append(f"{module_name}.{name}: compute() has no return annotation")
            except ImportError:
                pass
        
        assert len(violations) == 0, f"Return type violations: {violations[:5]}"


# Test 3: Error type and message consistency
class TestErrorHandling:
    """Verify consistent error handling across data adapters."""

    def test_invalid_symbol_raises_consistent_error(self):
        """Test that invalid symbol input raises consistent error type."""
        from analysis_v2.data.mock_adapter import MockDataSource
        
        ds = MockDataSource()
        ds.init()
        
        # Test with None symbol
        with pytest.raises((ValueError, TypeError, RuntimeError)):
            ds.get_stock_daily(None)
        
        # Test with empty string
        with pytest.raises((ValueError, TypeError, RuntimeError)):
            ds.get_stock_daily("")
        
        # Test with invalid symbol format
        with pytest.raises((ValueError, TypeError, RuntimeError)):
            ds.get_stock_daily("INVALID_SYMBOL_12345")

    def test_invalid_table_raises_value_error(self):
        """Test that invalid table parameter raises ValueError."""
        from analysis_v2.data.mock_adapter import MockDataSource
        
        ds = MockDataSource()
        ds.init()
        
        with pytest.raises((ValueError, NotImplementedError)):
            ds.get_financial("000001.XSHE", table="invalid_table")

    def test_invalid_period_raises_value_error(self):
        """Test that invalid period parameter raises ValueError."""
        from analysis_v2.data.mock_adapter import MockDataSource
        
        ds = MockDataSource()
        ds.init()
        
        with pytest.raises((ValueError, NotImplementedError)):
            ds.get_financial("000001.XSHE", table="income", period="invalid_period")

    def test_not_initialized_raises_runtime_error(self):
        """Test that calling method on uninitialized adapter raises RuntimeError."""
        from analysis_v2.data.mock_adapter import MockDataSource
        
        ds = MockDataSource()
        
        # Should raise RuntimeError when not initialized
        with pytest.raises(RuntimeError):
            ds.get_stock_daily("000001.XSHE")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
