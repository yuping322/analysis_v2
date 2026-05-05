"""
Edge Case Tests - 空数据/极小数据

测试角度选择:
    1. 0 行数据输入
    2. 1 行数据输入
    3. 2 行数据输入

运行方式:
    python -m pytest tests/test_edge_case_20260502_minimal.py -v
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
# TEST 1: 0 行数据输入
#
# 测试因子在完全没有数据时的稳定性
# ═══════════════════════════════════════════════════════════════════════════════

class TestEmptyData:
    """Test factor calculation with empty (0-row) input."""

    @staticmethod
    def _mock_ds_with_empty_data():
        """Create mock data source with empty DataFrame."""
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = pd.DataFrame(
            columns=['open', 'high', 'low', 'close', 'volume']
        )
        return mock_ds

    @staticmethod
    def _mock_ds_with_none_return():
        """Create mock data source that returns None."""
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = None
        return mock_ds

    def test_expression_factor_empty_dataframe(self):
        """Test ExpressionFactor with empty DataFrame input."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_with_empty_data()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_empty",
                expression="close / close.shift(1) - 1",
                description="Test factor with empty data"
            )

            result = factor.compute("SYM_EMPTY")

            assert isinstance(result, pd.Series)
            assert result.empty
            mock_ds.get_stock_daily.assert_called_once()

    def test_expression_factor_none_return(self):
        """Test ExpressionFactor when data source returns None."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_with_none_return()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_none",
                expression="SMA(close, 10)",
                description="Test factor with None data"
            )

            result = factor.compute("SYM_NONE")

            # Should return empty Series
            assert isinstance(result, pd.Series)
            assert result.empty

    def test_expression_factor_empty_with_indicators(self):
        """Test ExpressionFactor with technical indicators on empty data."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_with_empty_data()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_empty_indicators",
                expression="RSI(close, 14) + MACD(close, 12, 26, 9)",
                description="Test complex expression with empty data"
            )

            result = factor.compute("SYM_EMPTY_INDICATORS")

            # Should not crash, should return empty Series
            assert isinstance(result, pd.Series)
            assert result.empty


# ═══════════════════════════════════════════════════════════════════════════════
# TEST 2: 1 行数据输入
#
# 测试因子在只有 1 行数据时的稳定性
# ═══════════════════════════════════════════════════════════════════════════════

class TestSingleRowData:
    """Test factor calculation with 1-row input."""

    @staticmethod
    def _mock_ds_with_single_row():
        """Create mock data source with single row of data."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=1, freq="D")
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': [100.0],
            'high': [102.0],
            'low': [98.0],
            'close': [101.0],
            'volume': [100000.0],
        }, index=dates)
        return mock_ds

    def test_expression_factor_single_row_simple(self):
        """Test simple ExpressionFactor with single row."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_with_single_row()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_single_simple",
                expression="close - open",
                description="Test simple factor with single row"
            )

            result = factor.compute("SYM_SINGLE")

            assert isinstance(result, pd.Series)
            assert len(result) == 1
            assert not result.empty
            mock_ds.get_stock_daily.assert_called_once()
            assert result.iloc[0] == 1.0

    def test_expression_factor_single_row_with_shift(self):
        """Test ExpressionFactor with shift() on single row."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_with_single_row()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_single_shift",
                expression="close / close.shift(1) - 1",
                description="Test factor with shift on single row"
            )

            result = factor.compute("SYM_SINGLE_SHIFT")

            assert isinstance(result, pd.Series)
            assert len(result) == 1
            # Shifted value should be NaN, so result should be NaN
            assert pd.isna(result.iloc[0])

    def test_expression_factor_single_row_with_rolling_indicators(self):
        """Test ExpressionFactor with rolling indicators on single row."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_with_single_row()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_single_rolling",
                expression="SMA(close, 5)",
                description="Test SMA with single row"
            )

            result = factor.compute("SYM_SINGLE_ROLLING")

            assert isinstance(result, pd.Series)
            assert len(result) == 1
            # Not enough data for SMA(5), should be NaN
            assert pd.isna(result.iloc[0])


# ═══════════════════════════════════════════════════════════════════════════════
# TEST 3: 2 行数据输入
#
# 测试因子在只有 2 行数据时的稳定性
# ═══════════════════════════════════════════════════════════════════════════════

class TestTwoRowsData:
    """Test factor calculation with 2-row input."""

    @staticmethod
    def _mock_ds_with_two_rows():
        """Create mock data source with two rows of data."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=2, freq="D")
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': [100.0, 101.0],
            'high': [102.0, 103.0],
            'low': [98.0, 99.0],
            'close': [101.0, 102.0],
            'volume': [100000.0, 110000.0],
        }, index=dates)
        return mock_ds

    def test_expression_factor_two_rows_simple(self):
        """Test simple ExpressionFactor with two rows."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_with_two_rows()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_two_simple",
                expression="(high - low) / close",
                description="Test simple factor with two rows"
            )

            result = factor.compute("SYM_TWO")

            assert isinstance(result, pd.Series)
            assert len(result) == 2
            # First row: (102-98)/101 = 4/101 ≈ 0.0396
            assert np.isclose(result.iloc[0], 4 / 101)
            # Second row: (103-99)/102 = 4/102 ≈ 0.0392
            assert np.isclose(result.iloc[1], 4 / 102)

    def test_expression_factor_two_rows_with_shift(self):
        """Test ExpressionFactor with shift() on two rows."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_with_two_rows()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_two_shift",
                expression="close / close.shift(1) - 1",
                description="Test factor with shift on two rows"
            )

            result = factor.compute("SYM_TWO_SHIFT")

            assert isinstance(result, pd.Series)
            assert len(result) == 2
            # First row: NaN
            assert pd.isna(result.iloc[0])
            # Second row: (102/101) - 1 ≈ 0.0099
            assert np.isclose(result.iloc[1], (102 / 101) - 1)

    def test_expression_factor_two_rows_with_rolling(self):
        """Test ExpressionFactor with rolling indicators on two rows."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_with_two_rows()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_two_rolling",
                expression="SMA(close, 2)",
                description="Test SMA(2) with two rows"
            )

            result = factor.compute("SYM_TWO_ROLLING")

            assert isinstance(result, pd.Series)
            assert len(result) == 2
            # First row: NaN (needs 2 data points)
            assert pd.isna(result.iloc[0])
            # Second row: (101 + 102)/2 = 101.5
            assert np.isclose(result.iloc[1], 101.5)
