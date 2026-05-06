"""
Edge Case Tests - 类型污染、极端数值、除零场景

测试角度选择:
    1. 类型污染 - 传入字符串而非数字列、混入boolean类型
    2. 极端数值 - 全NaN、全0、全无穷大、极大值(1e308)、极小值(1e-308)
    3. 除零场景 - 成交量为0、市值为0、分母为0的情况

运行方式:
    python -m pytest tests/test_edge_case_20260506.py -v
"""
import sys
from unittest.mock import MagicMock, patch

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
# TEST 1: 类型污染 - 传入字符串而非数字列、混入boolean类型
#
# 测试因子在数据类型异常情况下的处理
# ═══════════════════════════════════════════════════════════════════════════════

class TestTypeContamination:
    """Test factor calculation with type-contaminated data."""

    @staticmethod
    def _mock_ds_with_string_columns(num_days: int = 100):
        """Create mock data source with string columns instead of numbers."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=num_days, freq="D")
        np.random.seed(42)
        base_price = 100.0
        prices = base_price + np.cumsum(np.random.normal(0, 1, num_days))

        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': [f"{p:.2f}" for p in prices * 0.995],  # String instead of float
            'high': [f"{p:.2f}" for p in prices * 1.015],
            'low': [f"{p:.2f}" for p in prices * 0.985],
            'close': [f"{p:.2f}" for p in prices],
            'volume': [str(int(v)) for v in np.random.randint(100000, 1000000, num_days)],
        }, index=dates)
        return mock_ds

    @staticmethod
    def _mock_ds_with_boolean_mixed(num_days: int = 100):
        """Create mock data source with boolean values mixed in."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=num_days, freq="D")
        np.random.seed(42)
        base_price = 100.0
        prices = base_price + np.cumsum(np.random.normal(0, 1, num_days))

        # Create data with booleans in some positions
        close_values = []
        for i, p in enumerate(prices):
            if i % 10 == 0:
                close_values.append(True)  # Boolean instead of float
            elif i % 10 == 5:
                close_values.append(False)
            else:
                close_values.append(p)

        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': prices * 0.995,
            'high': prices * 1.015,
            'low': prices * 0.985,
            'close': close_values,  # Mix of floats and booleans
            'volume': np.random.randint(100000, 1000000, num_days),
        }, index=dates)
        return mock_ds

    @staticmethod
    def _mock_ds_with_mixed_object_type(num_days: int = 100):
        """Create mock data source with object dtype columns containing mixed types."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=num_days, freq="D")
        np.random.seed(42)
        base_price = 100.0
        prices = base_price + np.cumsum(np.random.normal(0, 1, num_days))

        # Create completely mixed types
        mixed_values = []
        for i, p in enumerate(prices):
            if i % 7 == 0:
                mixed_values.append(f"price_{i}")  # String
            elif i % 7 == 1:
                mixed_values.append(i % 2 == 0)  # Boolean
            elif i % 7 == 2:
                mixed_values.append(None)  # None
            elif i % 7 == 3:
                mixed_values.append(pd.Timestamp.now())  # Timestamp
            elif i % 7 == 4:
                mixed_values.append([p])  # List
            elif i % 7 == 5:
                mixed_values.append({'price': p})  # Dict
            else:
                mixed_values.append(p)  # Normal float

        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': prices * 0.995,
            'high': prices * 1.015,
            'low': prices * 0.985,
            'close': mixed_values,  # Object dtype with all kinds of types
            'volume': np.random.randint(100000, 1000000, num_days),
        }, index=dates)
        return mock_ds

    def test_expression_factor_string_columns(self):
        """Test ExpressionFactor with string columns instead of numbers."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_with_string_columns()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_string_cols",
                expression="(close - open) / close",
                description="Test factor with string columns"
            )

            # Should handle gracefully - either convert or raise reasonable error
            try:
                result = factor.compute("SYM_STRING_COLS")
                assert isinstance(result, pd.Series)
                assert len(result) == 100
            except Exception as e:
                # If it raises, make sure it's a reasonable error
                assert isinstance(e, (TypeError, ValueError, AttributeError))

    def test_expression_factor_boolean_mixed(self):
        """Test ExpressionFactor with boolean values mixed in."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_with_boolean_mixed()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_boolean_mixed",
                expression="close - close.shift(1)",
                description="Test factor with boolean mixed"
            )

            try:
                result = factor.compute("SYM_BOOLEAN_MIXED")
                assert isinstance(result, pd.Series)
                assert len(result) == 100
            except Exception as e:
                assert isinstance(e, (TypeError, ValueError))

    def test_expression_factor_mixed_object_type(self):
        """Test ExpressionFactor with completely mixed object types."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_with_mixed_object_type()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_mixed_object",
                expression="SMA(close, 5)",
                description="Test factor with mixed object types"
            )

            try:
                result = factor.compute("SYM_MIXED_OBJECT")
                assert isinstance(result, pd.Series)
                assert len(result) == 100
            except Exception as e:
                assert isinstance(e, (TypeError, ValueError, AttributeError))


# ═══════════════════════════════════════════════════════════════════════════════
# TEST 2: 极端数值 - 全NaN、全0、全无穷大、极大值(1e308)、极小值(1e-308)
#
# 测试因子在极端数值情况下的处理
# ═══════════════════════════════════════════════════════════════════════════════

class TestExtremeValues:
    """Test factor calculation with extreme values."""

    @staticmethod
    def _mock_ds_all_nan(num_days: int = 100):
        """Create mock data source with all NaN values."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=num_days, freq="D")

        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': [np.nan] * num_days,
            'high': [np.nan] * num_days,
            'low': [np.nan] * num_days,
            'close': [np.nan] * num_days,
            'volume': [np.nan] * num_days,
        }, index=dates)
        return mock_ds

    @staticmethod
    def _mock_ds_all_zero(num_days: int = 100):
        """Create mock data source with all zero values."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=num_days, freq="D")

        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': [0.0] * num_days,
            'high': [0.0] * num_days,
            'low': [0.0] * num_days,
            'close': [0.0] * num_days,
            'volume': [0.0] * num_days,
        }, index=dates)
        return mock_ds

    @staticmethod
    def _mock_ds_all_infinite(num_days: int = 100):
        """Create mock data source with all infinite values."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=num_days, freq="D")

        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': [np.inf] * num_days,
            'high': [np.inf] * num_days,
            'low': [-np.inf] * num_days,
            'close': [np.inf] * num_days,
            'volume': [np.inf] * num_days,
        }, index=dates)
        return mock_ds

    @staticmethod
    def _mock_ds_extreme_large_values(num_days: int = 100):
        """Create mock data source with extremely large values (near float max)."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=num_days, freq="D")
        np.random.seed(42)

        # Values near float64 max (~1.797e308)
        base = 1e300
        values = base * (1 + np.random.normal(0, 0.1, num_days).cumsum())

        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': values * 0.995,
            'high': values * 1.015,
            'low': values * 0.985,
            'close': values,
            'volume': 1e308 * np.ones(num_days),
        }, index=dates)
        return mock_ds

    @staticmethod
    def _mock_ds_extreme_small_values(num_days: int = 100):
        """Create mock data source with extremely small values (near float min)."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=num_days, freq="D")
        np.random.seed(42)

        # Values near float64 min positive (~2.225e-308)
        values = np.full(num_days, 1e-300)
        for i in range(1, num_days):
            values[i] = values[i-1] * (1 + np.random.normal(0, 0.01))

        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': values * 0.995,
            'high': values * 1.015,
            'low': values * 0.985,
            'close': values,
            'volume': 1e-308 * np.ones(num_days),
        }, index=dates)
        return mock_ds

    @staticmethod
    def _mock_ds_mixed_extreme_values(num_days: int = 100):
        """Create mock data source with mixture of extreme values."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=num_days, freq="D")
        np.random.seed(42)

        close_values = []
        for i in range(num_days):
            if i % 8 == 0:
                close_values.append(np.nan)
            elif i % 8 == 1:
                close_values.append(np.inf)
            elif i % 8 == 2:
                close_values.append(-np.inf)
            elif i % 8 == 3:
                close_values.append(0.0)
            elif i % 8 == 4:
                close_values.append(1e308)
            elif i % 8 == 5:
                close_values.append(1e-308)
            else:
                close_values.append(100.0 + np.random.normal(0, 1))

        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': [100.0 + np.random.normal(0, 1) for _ in range(num_days)],
            'high': [102.0 + np.random.normal(0, 1) for _ in range(num_days)],
            'low': [98.0 + np.random.normal(0, 1) for _ in range(num_days)],
            'close': close_values,
            'volume': [1000000 for _ in range(num_days)],
        }, index=dates)
        return mock_ds

    def test_expression_factor_all_nan(self):
        """Test ExpressionFactor with all NaN values."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_all_nan()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_all_nan",
                expression="(close - open) / close",
                description="Test factor with all NaN"
            )

            result = factor.compute("SYM_ALL_NAN")
            assert isinstance(result, pd.Series)
            assert len(result) == 100
            assert result.isna().all()  # All should be NaN

    def test_expression_factor_all_zero(self):
        """Test ExpressionFactor with all zero values."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_all_zero()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_all_zero",
                expression="close / (high - low + 1)",
                description="Test factor with all zero"
            )

            try:
                result = factor.compute("SYM_ALL_ZERO")
                assert isinstance(result, pd.Series)
                assert len(result) == 100
            except Exception as e:
                assert isinstance(e, (ZeroDivisionError, FloatingPointError))

    def test_expression_factor_all_infinite(self):
        """Test ExpressionFactor with all infinite values."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_all_infinite()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_all_infinite",
                expression="close - open",
                description="Test factor with all infinite"
            )

            try:
                result = factor.compute("SYM_ALL_INFINITE")
                assert isinstance(result, pd.Series)
                assert len(result) == 100
            except Exception as e:
                assert isinstance(e, (FloatingPointError, ValueError))

    def test_expression_factor_extreme_large_values(self):
        """Test ExpressionFactor with extremely large values."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_extreme_large_values()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_extreme_large",
                expression="(close - open) / close",
                description="Test factor with extreme large values"
            )

            try:
                result = factor.compute("SYM_EXTREME_LARGE")
                assert isinstance(result, pd.Series)
                assert len(result) == 100
            except Exception as e:
                assert isinstance(e, (FloatingPointError, OverflowError))

    def test_expression_factor_extreme_small_values(self):
        """Test ExpressionFactor with extremely small values."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_extreme_small_values()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_extreme_small",
                expression="close / volume",
                description="Test factor with extreme small values"
            )

            try:
                result = factor.compute("SYM_EXTREME_SMALL")
                assert isinstance(result, pd.Series)
                assert len(result) == 100
            except Exception as e:
                assert isinstance(e, (FloatingPointError, UnderflowError))

    def test_expression_factor_mixed_extreme_values(self):
        """Test ExpressionFactor with mixture of extreme values."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_mixed_extreme_values()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_mixed_extreme",
                expression="SMA(close, 10)",
                description="Test factor with mixed extreme values"
            )

            try:
                result = factor.compute("SYM_MIXED_EXTREME")
                assert isinstance(result, pd.Series)
                assert len(result) == 100
            except Exception as e:
                assert isinstance(e, (FloatingPointError, ValueError))


# ═══════════════════════════════════════════════════════════════════════════════
# TEST 3: 除零场景 - 成交量为0、市值为0、分母为0的情况
#
# 测试因子在分母可能为0的情况下的处理
# ═══════════════════════════════════════════════════════════════════════════════

class TestZeroDivisionScenarios:
    """Test factor calculation with potential zero division."""

    @staticmethod
    def _mock_ds_volume_zero(num_days: int = 100):
        """Create mock data source with volume=0 for some days."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=num_days, freq="D")
        np.random.seed(42)
        base_price = 100.0
        prices = base_price + np.cumsum(np.random.normal(0, 1, num_days))

        volume = np.random.randint(100000, 1000000, num_days)
        # Set volume=0 every 5th day
        volume[::5] = 0

        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': prices * 0.995,
            'high': prices * 1.015,
            'low': prices * 0.985,
            'close': prices,
            'volume': volume,
        }, index=dates)
        return mock_ds

    @staticmethod
    def _mock_ds_high_low_zero_range(num_days: int = 100):
        """Create mock data source with high == low (zero range)."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=num_days, freq="D")
        np.random.seed(42)
        base_price = 100.0
        prices = base_price + np.cumsum(np.random.normal(0, 1, num_days))

        # Set high == low for some days
        high = prices * 1.015
        low = prices * 0.985
        high[::7] = prices[::7]  # Same as close
        low[::7] = prices[::7]   # Same as close

        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': prices * 0.995,
            'high': high,
            'low': low,
            'close': prices,
            'volume': np.random.randint(100000, 1000000, num_days),
        }, index=dates)
        return mock_ds

    @staticmethod
    def _mock_ds_close_open_zero_diff(num_days: int = 100):
        """Create mock data source with close == open (zero diff)."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=num_days, freq="D")
        np.random.seed(42)
        base_price = 100.0
        prices = base_price + np.cumsum(np.random.normal(0, 1, num_days))

        # Set open == close for some days
        open_prices = prices * 0.995
        open_prices[::6] = prices[::6]  # Same as close

        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': open_prices,
            'high': prices * 1.015,
            'low': prices * 0.985,
            'close': prices,
            'volume': np.random.randint(100000, 1000000, num_days),
        }, index=dates)
        return mock_ds

    @staticmethod
    def _mock_ds_sma_period_vs_data_length(num_days: int = 20):
        """Create mock data source with short data for long SMA periods."""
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

    @staticmethod
    def _mock_ds_std_dev_zero(num_days: int = 100):
        """Create mock data source with zero standard deviation (flat line)."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=num_days, freq="D")

        # Flat line - all prices the same
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': [100.0] * num_days,
            'high': [100.0] * num_days,
            'low': [100.0] * num_days,
            'close': [100.0] * num_days,
            'volume': [1000000] * num_days,
        }, index=dates)
        return mock_ds

    def test_expression_factor_volume_zero(self):
        """Test ExpressionFactor with volume=0 (potential division by volume)."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_volume_zero()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_volume_zero",
                expression="close / (volume + 1e-6)",  # Add epsilon, but test without first
                description="Test factor with volume=0"
            )

            try:
                result = factor.compute("SYM_VOLUME_ZERO")
                assert isinstance(result, pd.Series)
                assert len(result) == 100
            except Exception as e:
                assert isinstance(e, (ZeroDivisionError, FloatingPointError))

    def test_expression_factor_high_low_zero_range(self):
        """Test ExpressionFactor with high == low (zero range)."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_high_low_zero_range()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_zero_range",
                expression="(close - open) / (high - low)",
                description="Test factor with zero high-low range"
            )

            try:
                result = factor.compute("SYM_ZERO_RANGE")
                assert isinstance(result, pd.Series)
                assert len(result) == 100
            except Exception as e:
                assert isinstance(e, (ZeroDivisionError, FloatingPointError))

    def test_expression_factor_close_open_zero_diff(self):
        """Test ExpressionFactor with close == open in denominator."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_close_open_zero_diff()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_zero_diff",
                expression="(high - low) / (close - open)",
                description="Test factor with zero close-open diff"
            )

            try:
                result = factor.compute("SYM_ZERO_DIFF")
                assert isinstance(result, pd.Series)
                assert len(result) == 100
            except Exception as e:
                assert isinstance(e, (ZeroDivisionError, FloatingPointError))

    def test_expression_factor_std_dev_zero(self):
        """Test ExpressionFactor with zero standard deviation."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_std_dev_zero()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            # Factor that might compute std dev and divide by it
            factor = ExpressionFactor(
                name="test_zero_std",
                expression="(close - SMA(close, 20)) / (STD(close, 20) + 1e-6)",
                description="Test factor with zero std dev"
            )

            try:
                result = factor.compute("SYM_ZERO_STD")
                assert isinstance(result, pd.Series)
                assert len(result) == 100
            except Exception as e:
                assert isinstance(e, (ZeroDivisionError, FloatingPointError, ValueError))

    def test_expression_factor_multiple_zero_conditions(self):
        """Test ExpressionFactor with multiple potential zero divisions."""
        from analysis_v2.factors.base import ExpressionFactor

        # Combine multiple zero scenarios
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=100, freq="D")
        np.random.seed(42)
        base_price = 100.0
        prices = base_price + np.cumsum(np.random.normal(0, 1, 100))

        volume = np.random.randint(100000, 1000000, 100)
        high = prices * 1.015
        low = prices * 0.985
        open_prices = prices * 0.995

        # Set multiple zero conditions
        volume[::5] = 0
        high[::7] = prices[::7]
        low[::7] = prices[::7]
        open_prices[::6] = prices[::6]

        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': open_prices,
            'high': high,
            'low': low,
            'close': prices,
            'volume': volume,
        }, index=dates)

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_multiple_zeros",
                expression="((close - open) / (high - low + 1e-6)) / (volume + 1e-6)",
                description="Test factor with multiple zero conditions"
            )

            try:
                result = factor.compute("SYM_MULTIPLE_ZEROS")
                assert isinstance(result, pd.Series)
                assert len(result) == 100
            except Exception as e:
                assert isinstance(e, (ZeroDivisionError, FloatingPointError))
