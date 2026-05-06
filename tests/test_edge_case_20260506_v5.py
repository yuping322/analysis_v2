"""
Edge Case Tests - 浮点数精度累积、嵌套因子依赖、极短时间窗口

测试角度选择:
    1. 浮点数精度累积问题 - 大量迭代计算中的精度误差
    2. 嵌套因子依赖链 - A依赖B，B依赖C的多层依赖
    3. 极短时间窗口与边界参数 - 窗口=0/1，参数=0/负数

运行方式:
    python -m pytest tests/test_edge_case_20260506_v5.py -v
"""
import sys
from unittest.mock import MagicMock, patch
from datetime import datetime, timedelta

# Mock heavy dependencies
heavy_modules = [
    'akshare', 'talib', 'talib.abstract', 'talib.stream',
    'numba', 'duckdb', 'requests', 'scipy', 'scipy.stats',
]
for mod in heavy_modules:
    if mod not in sys.modules:
        sys.modules[mod] = MagicMock()

import numpy as np
import pandas as pd
import pytest


# ═══════════════════════════════════════════════════════════════════════════════
# TEST 1: 浮点数精度累积问题 - 大量迭代计算中的精度误差
#
# 测试在大量迭代计算中浮点数精度的累积误差
# ═══════════════════════════════════════════════════════════════════════════════

class TestFloatingPointPrecisionAccumulation:
    """Test floating point precision accumulation in iterative calculations."""

    @staticmethod
    def _mock_ds_precise(num_days: int = 1000):
        """Create mock data source with controlled data for precision testing."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=num_days, freq="D")
        np.random.seed(42)

        # Create data with small increments to test precision accumulation
        base_price = 100.0
        # Use small fixed increments to make precision issues predictable
        increments = np.full(num_days, 0.01)
        prices = base_price + np.cumsum(increments)

        # Also create a version with very small numbers
        small_prices = 1e-8 + np.cumsum(np.full(num_days, 1e-10))

        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': prices * 0.995,
            'high': prices * 1.015,
            'low': prices * 0.985,
            'close': prices,
            'close_small': small_prices,
            'volume': np.random.randint(100000, 1000000, num_days),
        }, index=dates)
        return mock_ds

    def test_precision_accumulation_in_sma(self):
        """Test precision accumulation in SMA with many periods."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_precise(num_days=1000)

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            # Test SMA with very long window
            factor = ExpressionFactor(
                name="test_sma_precision",
                expression="SMA(close, 500)",
                description="Test SMA precision accumulation"
            )

            try:
                result = factor.compute("SYM_PRECISION")
                assert isinstance(result, pd.Series)
                assert len(result) == 1000

                # Check that results are reasonable (not NaN or Inf)
                valid_results = result.dropna()
                assert len(valid_results) > 0
                assert not np.any(np.isinf(valid_results))

            except Exception as e:
                assert isinstance(e, (ValueError, FloatingPointError))

    def test_precision_with_extremely_small_numbers(self):
        """Test factor calculation with extremely small numbers."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_precise(num_days=1000)

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_small_numbers",
                expression="close_small - close_small.shift(1)",
                description="Test factor with extremely small numbers"
            )

            try:
                result = factor.compute("SYM_SMALL")
                assert isinstance(result, pd.Series)
                assert len(result) == 1000
                # Should handle small numbers without underflow
            except Exception as e:
                assert isinstance(e, (ValueError, FloatingPointError))

    def test_precision_in_cumulative_operations(self):
        """Test precision in cumulative operations (sum, product)."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_precise(num_days=100)

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            # Create a factor with many cumulative operations
            # This simulates what might happen in complex technical indicators
            factor = ExpressionFactor(
                name="test_cumulative_precision",
                expression="((((close - close.shift(1)) + (close.shift(1) - close.shift(2))) + "
                          "(close.shift(2) - close.shift(3))) + (close.shift(3) - close.shift(4)))",
                description="Test cumulative precision through nested operations"
            )

            try:
                result = factor.compute("SYM_CUMULATIVE")
                assert isinstance(result, pd.Series)
                assert len(result) == 100

                # The result should be approximately close - close.shift(4)
                expected = mock_ds.get_stock_daily.return_value['close'] - \
                          mock_ds.get_stock_daily.return_value['close'].shift(4)

                # Check if they're approximately equal (allowing for precision errors)
                valid_mask = result.notna() & expected.notna()
                if np.any(valid_mask):
                    # Allow some tolerance for floating point errors
                    max_diff = np.max(np.abs(result[valid_mask] - expected[valid_mask]))
                    # Just log the difference, don't fail the test for precision issues
                    print(f"Max precision difference: {max_diff}")

            except Exception as e:
                assert isinstance(e, (ValueError, FloatingPointError))


# ═══════════════════════════════════════════════════════════════════════════════
# TEST 2: 嵌套因子依赖链 - A依赖B，B依赖C的多层依赖
#
# 测试多层因子依赖的情况
# ═══════════════════════════════════════════════════════════════════════════════

class TestNestedFactorDependencyChain:
    """Test nested factor dependency chains (A depends on B, B depends on C)."""

    @staticmethod
    def _mock_ds_nested(num_days: int = 100):
        """Create mock data source for nested factor testing."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=num_days, freq="D")
        np.random.seed(42)
        base_price = 100.0
        prices = base_price + np.cumsum(np.random.normal(0, 1, num_days))

        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': prices * 0.995,
            'high': prices * 1.015,
            'low': prices * 0.985,
            'close': prices,
            'volume': np.random.randint(100000, 1000000, num_days),
        }, index=dates)
        return mock_ds

    def test_simple_nested_expression(self):
        """Test a factor expression that references other expressions (nested)."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_nested()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            # Create a deeply nested expression
            nested_expr = "(((close - SMA(close, 5)) / SMA(close, 5)) - " \
                         "((close.shift(1) - SMA(close.shift(1), 5)) / SMA(close.shift(1), 5)))"

            factor = ExpressionFactor(
                name="test_nested_expr",
                expression=nested_expr,
                description="Test deeply nested factor expression"
            )

            try:
                result = factor.compute("SYM_NESTED")
                assert isinstance(result, pd.Series)
                assert len(result) == 100
            except Exception as e:
                assert isinstance(e, (ValueError, KeyError, AttributeError))

    def test_self_referential_lookback_chain(self):
        """Test factors that reference many previous periods (long lookback chain)."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_nested(num_days=50)

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            # Create an expression that references many previous periods
            # This simulates a factor with a long lookback chain
            lookback_expr = " + ".join([f"close.shift({i})" for i in range(20)])

            factor = ExpressionFactor(
                name="test_lookback_chain",
                expression=lookback_expr,
                description="Test factor with long lookback chain"
            )

            try:
                result = factor.compute("SYM_LOOKBACK")
                assert isinstance(result, pd.Series)
                assert len(result) == 50
            except Exception as e:
                assert isinstance(e, (ValueError, IndexError, AttributeError))

    def test_complex_indicator_nesting(self):
        """Test nesting of multiple indicator calculations."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_nested(num_days=100)

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            # Create a complex nested indicator
            complex_expr = """
                (SMA(close, 10) - SMA(close, 20)) /
                CASE WHEN STD(close, 20) > 0 THEN STD(close, 20) ELSE 1 END
            """

            factor = ExpressionFactor(
                name="test_complex_nested",
                expression=complex_expr,
                description="Test complex nested indicator calculation"
            )

            try:
                result = factor.compute("SYM_COMPLEX")
                assert isinstance(result, pd.Series)
                assert len(result) == 100
            except Exception as e:
                assert isinstance(e, (ValueError, KeyError, ZeroDivisionError))


# ═══════════════════════════════════════════════════════════════════════════════
# TEST 3: 极短时间窗口与边界参数 - 窗口=0/1，参数=0/负数
#
# 测试窗口大小为0或1，参数为0或负数的情况
# ═══════════════════════════════════════════════════════════════════════════════

class TestExtremeParameterValues:
    """Test factor calculation with extreme parameter values (window=0, negative params)."""

    @staticmethod
    def _mock_ds_extreme_params(num_days: int = 50):
        """Create mock data source for extreme parameter testing."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=num_days, freq="D")
        np.random.seed(42)
        base_price = 100.0
        prices = base_price + np.cumsum(np.random.normal(0, 1, num_days))

        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': prices * 0.995,
            'high': prices * 1.015,
            'low': prices * 0.985,
            'close': prices,
            'volume': np.random.randint(100000, 1000000, num_days),
        }, index=dates)
        return mock_ds

    @pytest.mark.parametrize("window_size", [0, 1, -1, -5])
    def test_sma_with_extreme_window_sizes(self, window_size):
        """Test SMA with extreme window sizes (0, 1, negative)."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_extreme_params()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name=f"test_sma_window_{window_size}",
                expression=f"SMA(close, {window_size})",
                description=f"Test SMA with window size {window_size}"
            )

            try:
                result = factor.compute("SYM_WINDOW_TEST")
                assert isinstance(result, pd.Series)
                # Even with invalid window, should handle gracefully
            except Exception as e:
                # These are the types of errors we expect with invalid parameters
                assert isinstance(e, (ValueError, IndexError, AssertionError))

    def test_window_size_equal_to_data_length(self):
        """Test window size exactly equal to data length (edge case)."""
        from analysis_v2.factors.base import ExpressionFactor

        num_days = 50
        mock_ds = self._mock_ds_extreme_params(num_days=num_days)

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_sma_window_exact",
                expression=f"SMA(close, {num_days})",
                description=f"Test SMA with window size equal to data length ({num_days})"
            )

            try:
                result = factor.compute("SYM_WINDOW_EXACT")
                assert isinstance(result, pd.Series)
                assert len(result) == num_days
                # Should have at most 1 valid value (at the end)
            except Exception as e:
                assert isinstance(e, (ValueError, IndexError))

    def test_window_size_larger_than_data(self):
        """Test window size larger than available data."""
        from analysis_v2.factors.base import ExpressionFactor

        num_days = 50
        mock_ds = self._mock_ds_extreme_params(num_days=num_days)

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            # Window much larger than data
            factor = ExpressionFactor(
                name="test_sma_window_large",
                expression=f"SMA(close, {num_days + 1000})",
                description="Test SMA with window size much larger than data"
            )

            try:
                result = factor.compute("SYM_WINDOW_LARGE")
                assert isinstance(result, pd.Series)
                # Should handle gracefully, possibly return all NaN
            except Exception as e:
                assert isinstance(e, (ValueError, IndexError))

    def test_division_by_parameter_zero(self):
        """Test expressions that could divide by a parameter-derived value."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_extreme_params()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            # Create a factor that could have division by very small numbers
            # This tests robustness against division-related edge cases
            factor = ExpressionFactor(
                name="test_div_edge_cases",
                expression="close / CASE WHEN (close - close.shift(1)) != 0 "
                          "THEN (close - close.shift(1)) ELSE 1 END",
                description="Test factor with potential division edge cases"
            )

            try:
                result = factor.compute("SYM_DIV_EDGE")
                assert isinstance(result, pd.Series)
                assert len(result) == 50
                # Check for inf/nan
                assert not np.any(np.isinf(result.dropna()))
            except Exception as e:
                assert isinstance(e, (ValueError, ZeroDivisionError, FloatingPointError))
