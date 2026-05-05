"""
Edge Case Tests - 极端数值、类型污染、除零场景

测试角度选择:
    1. 极端数值 - 全 NaN、全 0、全无穷大
    2. 类型污染 - 传入字符串而非数字列
    3. 除零场景 - 成交量为 0、分母为 0

运行方式:
    python -m pytest tests/test_edge_case_20260502.py -v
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
# TEST 1: 极端数值 - 全 NaN、全 0、全无穷大
#
# 测试因子在极端数值输入下的稳定性
# ═══════════════════════════════════════════════════════════════════════════════

class TestExtremeValues:
    """Test factor calculation with extreme values."""

    @staticmethod
    def _mock_ds_with_all_nan(num_days: int = 100):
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
    def _mock_ds_with_all_zero(num_days: int = 100):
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
    def _mock_ds_with_all_inf(num_days: int = 100):
        """Create mock data source with all infinity values."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=num_days, freq="D")
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': [np.inf] * num_days,
            'high': [np.inf] * num_days,
            'low': [np.inf] * num_days,
            'close': [np.inf] * num_days,
            'volume': [np.inf] * num_days,
        }, index=dates)
        return mock_ds

    @staticmethod
    def _mock_ds_with_mixed_extremes(num_days: int = 100):
        """Create mock data source with mixed extreme values."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=num_days, freq="D")
        values = []
        for i in range(num_days):
            if i % 3 == 0:
                values.append(np.nan)
            elif i % 3 == 1:
                values.append(np.inf)
            else:
                values.append(-np.inf)
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': values,
            'high': values,
            'low': values,
            'close': values,
            'volume': [100000] * num_days,
        }, index=dates)
        return mock_ds

    def test_expression_factor_all_nan(self):
        """Test ExpressionFactor with all NaN input."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_with_all_nan()

        # Patch data source
        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_nan",
                expression="close / close.shift(1) - 1",
                description="Test factor"
            )

            result = factor.compute("SYM_NAN")

            # Should not raise, should return empty or NaN Series
            assert isinstance(result, pd.Series)
            # Should have same index as input
            assert len(result) == 100

    def test_expression_factor_all_zero(self):
        """Test ExpressionFactor with all zero input."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_with_all_zero()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_zero",
                expression="(close - open) / (high - low + 1e-6)",
                description="Test factor"
            )

            result = factor.compute("SYM_ZERO")

            assert isinstance(result, pd.Series)
            assert len(result) == 100

    def test_expression_factor_all_inf(self):
        """Test ExpressionFactor with all infinity input."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_with_all_inf()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_inf",
                expression="close / volume",
                description="Test factor"
            )

            result = factor.compute("SYM_INF")

            assert isinstance(result, pd.Series)
            assert len(result) == 100
            # Should replace inf with NaN
            assert not np.any(np.isinf(result.dropna()))

    def test_expression_factor_mixed_extremes(self):
        """Test ExpressionFactor with mixed extreme values."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_with_mixed_extremes()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_mixed",
                expression="RSI(close, 14)",
                description="Test factor"
            )

            result = factor.compute("SYM_MIXED")

            assert isinstance(result, pd.Series)
            assert len(result) == 100


# ═══════════════════════════════════════════════════════════════════════════════
# TEST 2: 类型污染 - 传入字符串而非数字列
#
# 测试因子在数据类型错误情况下的处理
# ═══════════════════════════════════════════════════════════════════════════════

class TestTypeContamination:
    """Test factor calculation with type-contaminated data."""

    @staticmethod
    def _mock_ds_with_string_columns(num_days: int = 100):
        """Create mock data source with string values in numeric columns."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=num_days, freq="D")

        # Mix of numbers and strings
        close_values = []
        for i in range(num_days):
            if i % 5 == 0:
                close_values.append("N/A")
            elif i % 5 == 1:
                close_values.append("missing")
            elif i % 5 == 2:
                close_values.append("--")
            elif i % 5 == 3:
                close_values.append(str(100 + i))
            else:
                close_values.append(100 + i)

        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': [100.0 + i for i in range(num_days)],
            'high': [102.0 + i for i in range(num_days)],
            'low': [98.0 + i for i in range(num_days)],
            'close': close_values,
            'volume': [100000] * num_days,
        }, index=dates)
        return mock_ds

    @staticmethod
    def _mock_ds_with_all_string(num_days: int = 100):
        """Create mock data source with all string values."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=num_days, freq="D")
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': ["price"] * num_days,
            'high': ["high"] * num_days,
            'low': ["low"] * num_days,
            'close': ["close"] * num_days,
            'volume': ["volume"] * num_days,
        }, index=dates)
        return mock_ds

    @staticmethod
    def _mock_ds_with_boolean_columns(num_days: int = 100):
        """Create mock data source with boolean values."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=num_days, freq="D")
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': [True] * num_days,
            'high': [False] * num_days,
            'low': [True] * num_days,
            'close': [i % 2 == 0 for i in range(num_days)],
            'volume': [True] * num_days,
        }, index=dates)
        return mock_ds

    def test_expression_factor_with_string_mix(self):
        """Test ExpressionFactor with mixed string and numeric data."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_with_string_columns()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_string_mix",
                expression="close - open",
                description="Test factor"
            )

            # Should either handle gracefully or raise appropriate error
            try:
                result = factor.compute("SYM_STRING")
                assert isinstance(result, pd.Series)
            except Exception as e:
                # If it raises, make sure it's a reasonable error
                assert isinstance(e, (TypeError, ValueError))

    def test_expression_factor_with_all_string(self):
        """Test ExpressionFactor with all string data."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_with_all_string()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_all_string",
                expression="SMA(close, 10)",
                description="Test factor"
            )

            try:
                result = factor.compute("SYM_ALL_STRING")
                assert isinstance(result, pd.Series)
            except Exception as e:
                assert isinstance(e, (TypeError, ValueError))

    def test_expression_factor_with_boolean(self):
        """Test ExpressionFactor with boolean data."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_with_boolean_columns()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_boolean",
                expression="close.astype(int)",
                description="Test factor"
            )

            # Boolean can be coerced to int, so this should work
            result = factor.compute("SYM_BOOL")
            assert isinstance(result, pd.Series)


# ═══════════════════════════════════════════════════════════════════════════════
# TEST 3: 除零场景 - 成交量为 0、分母为 0
#
# 测试因子在除零情况下的稳定性
# ═══════════════════════════════════════════════════════════════════════════════

class TestDivisionByZero:
    """Test factor calculation with division-by-zero scenarios."""

    @staticmethod
    def _mock_ds_with_zero_volume(num_days: int = 100):
        """Create mock data source with zero volume."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=num_days, freq="D")
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': np.random.normal(100, 1, num_days),
            'high': np.random.normal(102, 1, num_days),
            'low': np.random.normal(98, 1, num_days),
            'close': np.random.normal(100, 1, num_days),
            'volume': [0.0] * num_days,
        }, index=dates)
        return mock_ds

    @staticmethod
    def _mock_ds_with_zero_high_low_spread(num_days: int = 100):
        """Create mock data source with zero high-low spread (flat price)."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=num_days, freq="D")
        prices = np.random.normal(100, 1, num_days)
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': prices,
            'high': prices,
            'low': prices,
            'close': prices,
            'volume': np.random.randint(100000, 1000000, num_days),
        }, index=dates)
        return mock_ds

    @staticmethod
    def _mock_ds_with_zero_return(num_days: int = 100):
        """Create mock data source with zero daily returns."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=num_days, freq="D")
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': [100.0] * num_days,
            'high': [100.0] * num_days,
            'low': [100.0] * num_days,
            'close': [100.0] * num_days,
            'volume': np.random.randint(100000, 1000000, num_days),
        }, index=dates)
        return mock_ds

    def test_expression_factor_zero_volume(self):
        """Test ExpressionFactor with zero volume."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_with_zero_volume()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_zero_volume",
                expression="close / volume",
                description="Test factor"
            )

            result = factor.compute("SYM_ZERO_VOLUME")

            assert isinstance(result, pd.Series)
            # Should have replaced inf with NaN
            assert not np.any(np.isinf(result.dropna()))

    def test_expression_factor_zero_spread(self):
        """Test ExpressionFactor with zero high-low spread."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_with_zero_high_low_spread()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_zero_spread",
                expression="(close - open) / (high - low)",
                description="Test factor"
            )

            result = factor.compute("SYM_ZERO_SPREAD")

            assert isinstance(result, pd.Series)
            assert not np.any(np.isinf(result.dropna()))

    def test_expression_factor_rsi_zero_change(self):
        """Test RSI with zero price changes (all ups/downs zero)."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_with_zero_return()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_rsi_zero",
                expression="RSI(close, 14)",
                description="Test RSI with zero changes"
            )

            result = factor.compute("SYM_RSI_ZERO")

            assert isinstance(result, pd.Series)
            # RSI with zero changes should be around 50 or NaN, not inf
            assert not np.any(np.isinf(result.dropna()))

    def test_expression_factor_complex_zero_division(self):
        """Test complex expression with multiple potential zero divisions."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_with_zero_return()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_complex_zero",
                expression="(close - REF(close, 1)) / (STD(close, 20) + 1e-6)",
                description="Test factor with STD denominator"
            )

            result = factor.compute("SYM_COMPLEX_ZERO")

            assert isinstance(result, pd.Series)
            assert not np.any(np.isinf(result.dropna()))
