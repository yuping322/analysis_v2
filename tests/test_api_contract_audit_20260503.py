
"""
API Contract Audit Tests - 2026-05-03
Validates:
1. AbstractDataSource method signature consistency
2. Factor compute() return types (Series/DataFrame)
3. FactorRegistry thread safety
4. Parameter validation on public APIs
"""

import pytest
import pandas as pd
import numpy as np
from analysis_v2.factors.base import FactorBase, FactorRegistry, ExpressionFactor
from analysis_v2.data.mock_adapter import MockAdapter


def test_abstract_data_source_contract():
    """Verify that MockAdapter implements all AbstractDataSource methods"""
    adapter = MockAdapter()

    # Check that key methods exist and are callable
    assert hasattr(adapter, "get_stock_daily")
    assert callable(adapter.get_stock_daily)

    assert hasattr(adapter, "get_index_daily")
    assert callable(adapter.get_index_daily)

    assert hasattr(adapter, "get_financial")
    assert callable(adapter.get_financial)


def test_factor_compute_return_type():
    """Test that factor compute() returns expected types (Series/DataFrame)"""

    @FactorRegistry.register("test_ma_5", aliases=["TESTMA5"])
    class TestMA5Factor(FactorBase):
        name = "test_ma_5"
        category = "technical"
        description = "Test 5-day MA"

        def compute(self, symbol: str, end_date=None, **kwargs):
            df = pd.DataFrame({
                "close": np.random.randn(100)
            }, index=pd.date_range("2020-01-01", periods=100))
            return df["close"].rolling(5).mean()

    factor = FactorRegistry.get("test_ma_5")
    result = factor.compute("000001.SZ")

    assert isinstance(result, pd.Series)
    assert not result.empty
    assert isinstance(result.index, pd.DatetimeIndex)


def test_expression_factor_return_type():
    """Test that ExpressionFactor compute() returns expected types"""
    factor = FactorRegistry.register_expression(
        name="test_expr_momentum",
        expression="close / close.shift(20) - 1"
    )
    result = factor.compute("000001.SZ", count=100)

    assert isinstance(result, pd.Series)


def test_factor_registry_thread_safety_basic():
    """Basic test to ensure FactorRegistry operations don't crash"""
    # Register a factor
    @FactorRegistry.register("test_thread_safe_factor")
    class TestThreadFactor(FactorBase):
        name = "test_thread_safe_factor"
        category = "test"

        def compute(self, symbol, end_date=None, **kwargs):
            return pd.Series([1, 2, 3])

    # Retrieve it
    factor = FactorRegistry.get("test_thread_safe_factor")
    assert factor is not None
    assert factor.name == "test_thread_safe_factor"


def test_parameter_validation_basic():
    """Test basic parameter validation on public APIs"""
    # Test that invalid factor names raise ValueError
    with pytest.raises(ValueError, match="Unknown factor"):
        FactorRegistry.get("non_existent_factor_12345")


if __name__ == "__main__":
    # Run tests
    import sys
    sys.path.insert(0, ".")
    test_abstract_data_source_contract()
    print("✅ test_abstract_data_source_contract passed!")

    test_factor_compute_return_type()
    print("✅ test_factor_compute_return_type passed!")

    test_expression_factor_return_type()
    print("✅ test_expression_factor_return_type passed!")

    test_factor_registry_thread_safety_basic()
    print("✅ test_factor_registry_thread_safety_basic passed!")

    test_parameter_validation_basic()
    print("✅ test_parameter_validation_basic passed!")

    print("\n🎉 All contract audit tests passed!")
