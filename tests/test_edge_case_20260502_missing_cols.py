"""
Edge Case Tests - 数据缺失：部分列缺失

测试角度选择:
    数据缺失 - 部分列缺失（如只有 OHLC 没有 volume，只有 close 和 volume 等）

运行方式:
    python -m pytest tests/test_edge_case_20260502_missing_cols.py -v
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
# TEST 1: 数据缺失 - 部分列缺失
#
# 测试因子在部分列缺失情况下的处理
# ═══════════════════════════════════════════════════════════════════════════════

class TestPartialColumnsMissing:
    """Test factor calculation with partial columns missing."""

    @staticmethod
    def _mock_ds_only_ohlc(num_days: int = 100):
        """Create mock data source with only OHLC (no volume)."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=num_days, freq="D")
        np.random.seed(42)
        base_price = 100.0
        prices = []
        current = base_price
        for _ in range(num_days):
            current *= 1 + np.random.normal(0, 0.02)
            prices.append(current)
        prices = np.array(prices)
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': prices * 0.995,
            'high': prices * 1.015,
            'low': prices * 0.985,
            'close': prices,
            # NO VOLUME COLUMN
        }, index=dates)
        return mock_ds

    @staticmethod
    def _mock_ds_only_close_volume(num_days: int = 100):
        """Create mock data source with only close and volume."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=num_days, freq="D")
        np.random.seed(42)
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'close': 100.0 + np.cumsum(np.random.normal(0, 1, num_days)),
            'volume': np.random.randint(100000, 1000000, num_days),
            # NO open, high, low
        }, index=dates)
        return mock_ds

    @staticmethod
    def _mock_ds_only_one_column(num_days: int = 100):
        """Create mock data source with only one column (close)."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=num_days, freq="D")
        np.random.seed(42)
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'close': 100.0 + np.cumsum(np.random.normal(0, 1, num_days)),
            # ONLY close column
        }, index=dates)
        return mock_ds

    @staticmethod
    def _mock_ds_with_some_missing_columns_mixed(num_days: int = 100):
        """Create mock data source with some columns missing in some days."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=num_days, freq="D")
        np.random.seed(42)
        base_price = 100.0
        prices = []
        current = base_price
        for _ in range(num_days):
            current *= 1 + np.random.normal(0, 0.02)
            prices.append(current)
        prices = np.array(prices)
        df = pd.DataFrame({
            'open': prices * 0.995,
            'high': prices * 1.015,
            'low': prices * 0.985,
            'close': prices,
            'volume': np.random.randint(100000, 1000000, num_days),
        }, index=dates)
        # Remove some values on specific days
        df.loc[dates[10:20], 'volume'] = np.nan
        df.loc[dates[30:40], ['open', 'high', 'low']] = np.nan
        mock_ds.get_stock_daily.return_value = df
        return mock_ds

    def test_expression_factor_only_ohlc(self):
        """Test ExpressionFactor with only OHLC data (no volume)."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_only_ohlc()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            # Factor that doesn't require volume
            factor = ExpressionFactor(
                name="test_ohlc_only",
                expression="(close - open) / close",
                description="Test factor with only OHLC"
            )

            result = factor.compute("SYM_OHLC_ONLY")

            assert isinstance(result, pd.Series)
            assert len(result) == 100

    def test_expression_factor_only_close_volume(self):
        """Test ExpressionFactor with only close and volume."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_only_close_volume()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            # Factor that only uses close and volume
            factor = ExpressionFactor(
                name="test_close_volume_only",
                expression="close / volume",
                description="Test factor with only close and volume"
            )

            result = factor.compute("SYM_CLOSE_VOLUME_ONLY")

            assert isinstance(result, pd.Series)
            assert len(result) == 100

    def test_expression_factor_only_one_column(self):
        """Test ExpressionFactor with only one column (close)."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_only_one_column()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            # Factor that only uses close (and its lags)
            factor = ExpressionFactor(
                name="test_one_col_only",
                expression="close / close.shift(1) - 1",
                description="Test factor with only close column"
            )

            result = factor.compute("SYM_ONE_COL_ONLY")

            assert isinstance(result, pd.Series)
            assert len(result) == 100

    def test_expression_factor_mixed_missing(self):
        """Test ExpressionFactor with mixed missing columns/values."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_with_some_missing_columns_mixed()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_mixed_missing",
                expression="(close - open) / (high - low + 1e-6)",
                description="Test factor with mixed missing"
            )

            result = factor.compute("SYM_MIXED_MISSING")

            assert isinstance(result, pd.Series)
            assert len(result) == 100
