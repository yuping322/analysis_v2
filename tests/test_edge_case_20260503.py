"""
Edge Case Tests - 时间边界、跨市场、数值溢出

测试角度选择:
    1. 时间边界 - 节假日、停牌日、上市首日、退市前一日
    2. 跨市场 - 不同价格区间的股票（1 元股 vs 1000 元股）
    3. 数值溢出 - 连续涨停/跌停 20 天后的因子计算

运行方式:
    python -m pytest tests/test_edge_case_20260503.py -v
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
# TEST 1: 时间边界 - 节假日、停牌日、上市首日、退市前一日
#
# 测试因子在特殊时间点的稳定性
# ═══════════════════════════════════════════════════════════════════════════════

class TestTimeBoundaries:
    """Test factor calculation at time boundaries (holidays, IPO day, delisting day)."""

    @staticmethod
    def _mock_ds_with_holidays():
        """Create mock data source with holidays (gaps in dates)."""
        mock_ds = MagicMock()
        # Skip 2024-01-04 and 2024-01-05 (weekend/holiday)
        dates = pd.to_datetime([
            "2024-01-01", "2024-01-02", "2024-01-03", "2024-01-06", "2024-01-07"
        ])
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': [100.0, 102.0, 103.0, 105.0, 106.0],
            'high': [105.0, 107.0, 108.0, 110.0, 111.0],
            'low': [95.0, 97.0, 98.0, 100.0, 101.0],
            'close': [102.0, 105.0, 106.0, 108.0, 109.0],
            'volume': [100000, 120000, 130000, 140000, 150000],
        }, index=dates)
        return mock_ds

    @staticmethod
    def _mock_ds_with_suspended_days():
        """Create mock data source with suspended trading days (same price)."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=10, freq="D")
        # Days 3-5 are suspended (same OHLC as day 2)
        close_prices = [100, 102, 103, 103, 103, 103, 105, 106, 107, 108]
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': close_prices,
            'high': [p + 2 for p in close_prices],
            'low': [p - 2 for p in close_prices],
            'close': close_prices,
            'volume': [100000, 120000, 130000, 0, 0, 0, 140000, 150000, 160000, 170000],
        }, index=dates)
        return mock_ds

    @staticmethod
    def _mock_ds_ipo_day():
        """Create mock data source starting from IPO day (only 1 day initially)."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-15", periods=1, freq="D")  # IPO day
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': [25.0],
            'high': [30.0],
            'low': [24.0],
            'close': [28.5],
            'volume': [1000000],
        }, index=dates)
        return mock_ds

    @staticmethod
    def _mock_ds_delisting_day():
        """Create mock data source ending at delisting day."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=5, freq="D")
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': [100.0, 99.0, 98.0, 97.0, 96.0],
            'high': [101.0, 100.0, 99.0, 98.0, 97.0],
            'low': [99.0, 98.0, 97.0, 96.0, 95.0],
            'close': [100.0, 99.0, 98.0, 97.0, 96.0],
            'volume': [100000, 90000, 80000, 70000, 60000],
        }, index=dates)
        return mock_ds

    def test_expression_factor_with_holidays(self):
        """Test ExpressionFactor with holiday gaps."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_with_holidays()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_holidays",
                expression="close / close.shift(1) - 1",
                description="Test factor with holidays"
            )

            result = factor.compute("SYM_HOLIDAYS")

            assert isinstance(result, pd.Series)
            assert len(result) == 5
            # Should handle the gap between 2024-01-03 and 2024-01-06
            assert not np.any(np.isinf(result.dropna()))

    def test_expression_factor_with_suspended_days(self):
        """Test ExpressionFactor with suspended trading days."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_with_suspended_days()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_suspended",
                expression="(close - close.shift(1)) / close.shift(1)",
                description="Test factor with suspended days"
            )

            result = factor.compute("SYM_SUSPENDED")

            assert isinstance(result, pd.Series)
            assert len(result) == 10
            # On suspended days, return should be 0
            assert result.iloc[3] == 0.0
            assert result.iloc[4] == 0.0
            assert result.iloc[5] == 0.0

    def test_expression_factor_ipo_day(self):
        """Test ExpressionFactor on IPO day (only 1 day of data)."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_ipo_day()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_ipo",
                expression="close - open",
                description="Test factor on IPO day"
            )

            result = factor.compute("SYM_IPO")

            assert isinstance(result, pd.Series)
            assert len(result) == 1
            assert result.iloc[0] == 3.5  # 28.5 - 25.0

    def test_expression_factor_delisting_day(self):
        """Test ExpressionFactor on delisting day."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_delisting_day()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_delisting",
                expression="close - close.shift(1)",
                description="Test factor on delisting day"
            )

            result = factor.compute("SYM_DELISTING")

            assert isinstance(result, pd.Series)
            assert len(result) == 5


# ═══════════════════════════════════════════════════════════════════════════════
# TEST 2: 跨市场 - 不同价格区间的股票（1 元股 vs 1000 元股）
#
# 测试因子在不同价格尺度下的数值稳定性
# ═══════════════════════════════════════════════════════════════════════════════

class TestCrossMarketPriceScales:
    """Test factor calculation across different price scales (1-yuan vs 1000-yuan stocks)."""

    @staticmethod
    def _mock_ds_low_price_stock():
        """Create mock data source for a low-price stock (~1 yuan)."""
        mock_ds = MagicMock()
        rng = np.random.RandomState(42)
        dates = pd.date_range("2024-01-01", periods=100, freq="D")
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': 1.0 + rng.normal(0, 0.05, 100),
            'high': 1.05 + rng.normal(0, 0.05, 100),
            'low': 0.95 + rng.normal(0, 0.05, 100),
            'close': 1.0 + rng.normal(0, 0.05, 100),
            'volume': rng.randint(100000, 1000000, 100),
        }, index=dates)
        return mock_ds

    @staticmethod
    def _mock_ds_high_price_stock():
        """Create mock data source for a high-price stock (~1000 yuan)."""
        mock_ds = MagicMock()
        rng = np.random.RandomState(42)
        dates = pd.date_range("2024-01-01", periods=100, freq="D")
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': 1000.0 + rng.normal(0, 50, 100),
            'high': 1050.0 + rng.normal(0, 50, 100),
            'low': 950.0 + rng.normal(0, 50, 100),
            'close': 1000.0 + rng.normal(0, 50, 100),
            'volume': rng.randint(100000, 1000000, 100),
        }, index=dates)
        return mock_ds

    def test_expression_factor_low_price_stock(self):
        """Test ExpressionFactor on low-price stock (~1 yuan)."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_low_price_stock()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_low_price",
                expression="(close - open) / open",
                description="Test factor on low-price stock"
            )

            result = factor.compute("SYM_LOW_PRICE")

            assert isinstance(result, pd.Series)
            assert len(result) == 100
            # Returns should be in reasonable range (-0.1 to 0.1)
            assert all((result.dropna() >= -0.1) & (result.dropna() <= 0.1))

    def test_expression_factor_high_price_stock(self):
        """Test ExpressionFactor on high-price stock (~1000 yuan)."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_high_price_stock()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_high_price",
                expression="(close - open) / open",
                description="Test factor on high-price stock"
            )

            result = factor.compute("SYM_HIGH_PRICE")

            assert isinstance(result, pd.Series)
            assert len(result) == 100
            # Returns should be similar scale to low-price stock
            assert all((result.dropna() >= -0.1) & (result.dropna() <= 0.1))


# ═══════════════════════════════════════════════════════════════════════════════
# TEST 3: 数值溢出 - 连续涨停/跌停 20 天后的因子计算
#
# 测试因子在极端价格变动后的数值稳定性
# ═══════════════════════════════════════════════════════════════════════════════

class TestNumericalOverflow:
    """Test factor calculation after extreme price movements (limit up/down for 20 days)."""

    @staticmethod
    def _mock_ds_consecutive_limit_up():
        """Create mock data source with 20 consecutive limit up days (10% daily increase)."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=20, freq="D")
        # 10% daily increase, starting from 100
        prices = [100.0 * (1.1 ** i) for i in range(20)]
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': prices,
            'high': [p * 1.01 for p in prices],
            'low': [p * 0.99 for p in prices],
            'close': prices,
            'volume': [100000] * 20,
        }, index=dates)
        return mock_ds

    @staticmethod
    def _mock_ds_consecutive_limit_down():
        """Create mock data source with 20 consecutive limit down days (10% daily decrease)."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=20, freq="D")
        # 10% daily decrease, starting from 100
        prices = [100.0 * (0.9 ** i) for i in range(20)]
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': prices,
            'high': [p * 1.01 for p in prices],
            'low': [p * 0.99 for p in prices],
            'close': prices,
            'volume': [100000] * 20,
        }, index=dates)
        return mock_ds

    def test_expression_factor_consecutive_limit_up(self):
        """Test ExpressionFactor after 20 consecutive limit up days."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_consecutive_limit_up()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_limit_up",
                expression="close / close.shift(1) - 1",
                description="Test factor after limit up"
            )

            result = factor.compute("SYM_LIMIT_UP")

            assert isinstance(result, pd.Series)
            assert len(result) == 20
            # All non-NaN returns should be 0.1 (10%)
            assert all(result.dropna() == pytest.approx(0.1))
            # Check for numerical overflow (no inf or NaN beyond first day)
            assert not np.any(np.isinf(result.dropna()))

    def test_expression_factor_consecutive_limit_down(self):
        """Test ExpressionFactor after 20 consecutive limit down days."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_consecutive_limit_down()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_limit_down",
                expression="close / close.shift(1) - 1",
                description="Test factor after limit down"
            )

            result = factor.compute("SYM_LIMIT_DOWN")

            assert isinstance(result, pd.Series)
            assert len(result) == 20
            # All non-NaN returns should be -0.1 (-10%)
            assert all(result.dropna() == pytest.approx(-0.1))
            # Check for numerical underflow (no inf or NaN beyond first day)
            assert not np.any(np.isinf(result.dropna()))
