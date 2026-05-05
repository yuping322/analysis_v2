"""
Edge Case Tests - 空数据/极小数据、索引异常、数据缺失

测试角度选择:
    1. 空数据/极小数据 - 0 行、1 行、2 行数据输入
    2. 索引异常 - 重复索引、乱序索引、非日期索引
    3. 数据缺失 - 部分列缺失（如只有 OHLC 没有 volume）

运行方式:
    python -m pytest tests/test_edge_case_20260502_new.py -v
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
# TEST 1: 空数据/极小数据 - 0 行、1 行、2 行数据输入
#
# 测试因子在极小数据量下的稳定性
# ═══════════════════════════════════════════════════════════════════════════════

class TestMinimalData:
    """Test factor calculation with minimal data (0, 1, 2 rows)."""

    @staticmethod
    def _mock_ds_with_zero_rows():
        """Create mock data source with zero rows of data."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=0, freq="D")
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': [],
            'high': [],
            'low': [],
            'close': [],
            'volume': [],
        }, index=dates)
        return mock_ds

    @staticmethod
    def _mock_ds_with_one_row():
        """Create mock data source with one row of data."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=1, freq="D")
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': [100.0],
            'high': [105.0],
            'low': [95.0],
            'close': [102.0],
            'volume': [100000],
        }, index=dates)
        return mock_ds

    @staticmethod
    def _mock_ds_with_two_rows():
        """Create mock data source with two rows of data."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=2, freq="D")
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': [100.0, 102.0],
            'high': [105.0, 107.0],
            'low': [95.0, 97.0],
            'close': [102.0, 105.0],
            'volume': [100000, 120000],
        }, index=dates)
        return mock_ds

    def test_expression_factor_zero_rows(self):
        """Test ExpressionFactor with zero rows of data."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_with_zero_rows()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_zero_rows",
                expression="close / close.shift(1) - 1",
                description="Test factor with zero rows"
            )

            result = factor.compute("SYM_ZERO_ROWS")

            # Should return empty Series without raising
            assert isinstance(result, pd.Series)
            assert len(result) == 0

    def test_expression_factor_one_row(self):
        """Test ExpressionFactor with one row of data."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_with_one_row()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_one_row",
                expression="close / close.shift(1) - 1",
                description="Test factor with one row"
            )

            result = factor.compute("SYM_ONE_ROW")

            assert isinstance(result, pd.Series)
            # Should have one row, but shift(1) would produce NaN
            assert len(result) == 1

    def test_expression_factor_two_rows(self):
        """Test ExpressionFactor with two rows of data."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_with_two_rows()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_two_rows",
                expression="close / close.shift(1) - 1",
                description="Test factor with two rows"
            )

            result = factor.compute("SYM_TWO_ROWS")

            assert isinstance(result, pd.Series)
            assert len(result) == 2


# ═══════════════════════════════════════════════════════════════════════════════
# TEST 2: 索引异常 - 重复索引、乱序索引、非日期索引
#
# 测试因子在索引异常情况下的处理
# ═══════════════════════════════════════════════════════════════════════════════

class TestIndexAnomalies:
    """Test factor calculation with index anomalies."""

    @staticmethod
    def _mock_ds_with_duplicate_index():
        """Create mock data source with duplicate date index."""
        mock_ds = MagicMock()
        # Two entries for 2024-01-02
        dates = pd.to_datetime([
            "2024-01-01", "2024-01-02", "2024-01-02", "2024-01-03"
        ])
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': [100.0, 102.0, 103.0, 105.0],
            'high': [105.0, 107.0, 108.0, 110.0],
            'low': [95.0, 97.0, 98.0, 100.0],
            'close': [102.0, 105.0, 106.0, 108.0],
            'volume': [100000, 120000, 130000, 140000],
        }, index=dates)
        return mock_ds

    @staticmethod
    def _mock_ds_with_out_of_order_index():
        """Create mock data source with out-of-order date index."""
        mock_ds = MagicMock()
        dates = pd.to_datetime([
            "2024-01-03", "2024-01-01", "2024-01-02"
        ])
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': [105.0, 100.0, 102.0],
            'high': [110.0, 105.0, 107.0],
            'low': [100.0, 95.0, 97.0],
            'close': [108.0, 102.0, 105.0],
            'volume': [140000, 100000, 120000],
        }, index=dates)
        return mock_ds

    @staticmethod
    def _mock_ds_with_non_date_index():
        """Create mock data source with non-date index (integers)."""
        mock_ds = MagicMock()
        # Integer index instead of datetime
        dates = [1, 2, 3, 4, 5]
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': [100.0, 102.0, 103.0, 105.0, 107.0],
            'high': [105.0, 107.0, 108.0, 110.0, 112.0],
            'low': [95.0, 97.0, 98.0, 100.0, 102.0],
            'close': [102.0, 105.0, 106.0, 108.0, 110.0],
            'volume': [100000, 120000, 130000, 140000, 150000],
        }, index=dates)
        return mock_ds

    def test_expression_factor_duplicate_index(self):
        """Test ExpressionFactor with duplicate index."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_with_duplicate_index()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_duplicate_index",
                expression="close / close.shift(1) - 1",
                description="Test factor with duplicate index"
            )

            result = factor.compute("SYM_DUPLICATE_INDEX")

            assert isinstance(result, pd.Series)
            assert len(result) == 4  # Should handle duplicates gracefully

    def test_expression_factor_out_of_order_index(self):
        """Test ExpressionFactor with out-of-order index."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_with_out_of_order_index()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_out_of_order",
                expression="close / close.shift(1) - 1",
                description="Test factor with out-of-order index"
            )

            result = factor.compute("SYM_OUT_OF_ORDER")

            assert isinstance(result, pd.Series)
            assert len(result) == 3  # Should handle out-of-order gracefully

    def test_expression_factor_non_date_index(self):
        """Test ExpressionFactor with non-date index."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_with_non_date_index()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_non_date_index",
                expression="close - open",
                description="Test factor with non-date index"
            )

            result = factor.compute("SYM_NON_DATE_INDEX")

            assert isinstance(result, pd.Series)
            assert len(result) == 5


# ═══════════════════════════════════════════════════════════════════════════════
# TEST 3: 数据缺失 - 部分列缺失（如只有 OHLC 没有 volume）
#
# 测试因子在部分数据列缺失情况下的稳定性
# ═══════════════════════════════════════════════════════════════════════════════

class TestMissingColumns:
    """Test factor calculation with missing columns."""

    @staticmethod
    def _mock_ds_without_volume():
        """Create mock data source without volume column."""
        rng = np.random.RandomState(42)
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=100, freq="D")
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': rng.normal(100, 1, 100),
            'high': rng.normal(102, 1, 100),
            'low': rng.normal(98, 1, 100),
            'close': rng.normal(100, 1, 100),
        }, index=dates)
        return mock_ds

    @staticmethod
    def _mock_ds_with_only_close():
        """Create mock data source with only close column."""
        rng = np.random.RandomState(42)
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=100, freq="D")
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'close': rng.normal(100, 1, 100),
        }, index=dates)
        return mock_ds

    @staticmethod
    def _mock_ds_with_ohlc_only():
        """Create mock data source with only open and close (no high/low/volume)."""
        rng = np.random.RandomState(42)
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=100, freq="D")
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': rng.normal(100, 1, 100),
            'close': rng.normal(100, 1, 100),
        }, index=dates)
        return mock_ds

    def test_expression_factor_without_volume(self):
        """Test ExpressionFactor without volume column."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_without_volume()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_no_volume",
                expression="close / close.shift(1) - 1",
                description="Test factor without volume"
            )

            # Should work since factor doesn't use volume
            result = factor.compute("SYM_NO_VOLUME")

            assert isinstance(result, pd.Series)
            assert len(result) == 100

    def test_expression_factor_with_only_close(self):
        """Test ExpressionFactor with only close column."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_with_only_close()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_only_close",
                expression="close / close.shift(1) - 1",
                description="Test factor with only close"
            )

            result = factor.compute("SYM_ONLY_CLOSE")

            assert isinstance(result, pd.Series)
            assert len(result) == 100

    def test_expression_factor_missing_columns_but_not_used(self):
        """Test ExpressionFactor when missing columns aren't used."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_with_ohlc_only()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_missing_cols_ok",
                expression="close - open",
                description="Test factor with missing cols not used"
            )

            result = factor.compute("SYM_MISSING_OK")

            assert isinstance(result, pd.Series)
            assert len(result) == 100

    def test_expression_factor_missing_columns_used(self):
        """Test ExpressionFactor when missing columns are used (should fail gracefully)."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_with_only_close()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_missing_cols_used",
                expression="high - low",  # Uses missing columns
                description="Test factor with missing cols used"
            )

            with pytest.raises((KeyError, ValueError)):
                factor.compute("SYM_MISSING_USED")
