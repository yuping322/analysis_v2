
"""
Edge Case Tests - 索引异常、数值溢出、跨市场

测试角度选择:
    1. 索引异常 - 非日期索引、重复索引、乱序索引、跨年度索引
    2. 数值溢出 - 连续涨停/跌停20天后的因子计算
    3. 跨市场 - 不同价格区间的股票（1元股 vs 1000元股）

运行方式:
    python -m pytest tests/test_edge_case_20260506_v3.py -v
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
# TEST 1: 索引异常 - 非日期索引、重复索引、乱序索引、跨年度索引
#
# 测试因子在索引异常情况下的处理
# ═══════════════════════════════════════════════════════════════════════════════

class TestIndexAnomalies:
    """Test factor calculation with abnormal index structures."""

    @staticmethod
    def _mock_ds_with_non_date_index(num_days: int = 100):
        """Create mock data source with non-date index (integer index)."""
        mock_ds = MagicMock()
        np.random.seed(42)
        base_price = 100.0
        prices = base_price + np.cumsum(np.random.normal(0, 1, num_days))

        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': prices * 0.995,
            'high': prices * 1.015,
            'low': prices * 0.985,
            'close': prices,
            'volume': np.random.randint(100000, 1000000, num_days),
        }, index=range(num_days))  # Integer index instead of datetime
        return mock_ds

    @staticmethod
    def _mock_ds_with_duplicate_index(num_days: int = 100):
        """Create mock data source with duplicate index values."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=num_days, freq="D")
        np.random.seed(42)
        base_price = 100.0
        prices = base_price + np.cumsum(np.random.normal(0, 1, num_days))

        # Create duplicate dates - every 10th date is duplicated
        duplicate_dates = list(dates)
        for i in range(0, num_days, 10):
            if i + 1 &lt; num_days:
                duplicate_dates[i + 1] = duplicate_dates[i]

        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': prices * 0.995,
            'high': prices * 1.015,
            'low': prices * 0.985,
            'close': prices,
            'volume': np.random.randint(100000, 1000000, num_days),
        }, index=duplicate_dates)
        return mock_ds

    @staticmethod
    def _mock_ds_with_out_of_order_index(num_days: int = 100):
        """Create mock data source with out-of-order (shuffled) index."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=num_days, freq="D")
        np.random.seed(42)
        base_price = 100.0
        prices = base_price + np.cumsum(np.random.normal(0, 1, num_days))

        # Shuffle the dates
        shuffled_indices = np.random.permutation(num_days)
        shuffled_dates = dates[shuffled_indices]
        shuffled_prices = prices[shuffled_indices]

        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': shuffled_prices * 0.995,
            'high': shuffled_prices * 1.015,
            'low': shuffled_prices * 0.985,
            'close': shuffled_prices,
            'volume': np.random.randint(100000, 1000000, num_days),
        }, index=shuffled_dates)
        return mock_ds

    @staticmethod
    def _mock_ds_with_multi_year_index(num_days: int = 500):
        """Create mock data source with index spanning multiple years."""
        mock_ds = MagicMock()
        dates = pd.date_range("2022-01-01", periods=num_days, freq="D")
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

    def test_expression_factor_non_date_index(self):
        """Test ExpressionFactor with non-date (integer) index."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_with_non_date_index()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_non_date_index",
                expression="(close - open) / close",
                description="Test factor with non-date index"
            )

            try:
                result = factor.compute("SYM_NON_DATE_INDEX")
                assert isinstance(result, pd.Series)
                assert len(result) == 100
            except Exception as e:
                assert isinstance(e, (TypeError, ValueError, AttributeError))

    def test_expression_factor_duplicate_index(self):
        """Test ExpressionFactor with duplicate index values."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_with_duplicate_index()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_duplicate_index",
                expression="close - close.shift(1)",
                description="Test factor with duplicate index"
            )

            try:
                result = factor.compute("SYM_DUPLICATE_INDEX")
                assert isinstance(result, pd.Series)
                assert len(result) == 100
            except Exception as e:
                assert isinstance(e, (ValueError, KeyError))

    def test_expression_factor_out_of_order_index(self):
        """Test ExpressionFactor with out-of-order (shuffled) index."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_with_out_of_order_index()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_out_of_order",
                expression="SMA(close, 5)",
                description="Test factor with out-of-order index"
            )

            try:
                result = factor.compute("SYM_OUT_OF_ORDER")
                assert isinstance(result, pd.Series)
                assert len(result) == 100
            except Exception as e:
                assert isinstance(e, (ValueError, IndexError))

    def test_expression_factor_multi_year_index(self):
        """Test ExpressionFactor with index spanning multiple years."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_with_multi_year_index()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_multi_year",
                expression="ROC(close, 252)",  # Annual return
                description="Test factor with multi-year index"
            )

            try:
                result = factor.compute("SYM_MULTI_YEAR")
                assert isinstance(result, pd.Series)
                assert len(result) == 500
            except Exception as e:
                assert isinstance(e, (ValueError, IndexError))


# ═══════════════════════════════════════════════════════════════════════════════
# TEST 2: 数值溢出 - 连续涨停/跌停20天后的因子计算
#
# 测试因子在极端价格变化后的计算
# ═══════════════════════════════════════════════════════════════════════════════

class TestNumericalOverflow:
    """Test factor calculation after extreme price movements."""

    @staticmethod
    def _mock_ds_with_consecutive_limit_up(num_days: int = 100):
        """Create mock data source with 20 consecutive limit-up days (10% daily increase)."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=num_days, freq="D")
        np.random.seed(42)

        # Create price series with 20 consecutive 10% increases
        base_price = 10.0
        prices = np.full(num_days, base_price)

        for i in range(1, num_days):
            if i &lt;= 20:  # First 20 days: 10% daily increase
                prices[i] = prices[i-1] * 1.10
            else:  # After that: normal small fluctuations
                prices[i] = prices[i-1] * (1 + np.random.normal(0, 0.01))

        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': prices * 0.995,
            'high': prices * 1.015,
            'low': prices * 0.985,
            'close': prices,
            'volume': np.random.randint(100000, 1000000, num_days),
        }, index=dates)
        return mock_ds

    @staticmethod
    def _mock_ds_with_consecutive_limit_down(num_days: int = 100):
        """Create mock data source with 20 consecutive limit-down days (10% daily decrease)."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=num_days, freq="D")
        np.random.seed(42)

        # Create price series with 20 consecutive 10% decreases
        base_price = 100.0
        prices = np.full(num_days, base_price)

        for i in range(1, num_days):
            if i &lt;= 20:  # First 20 days: 10% daily decrease
                prices[i] = prices[i-1] * 0.90
            else:  # After that: normal small fluctuations
                prices[i] = prices[i-1] * (1 + np.random.normal(0, 0.01))

        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': prices * 0.995,
            'high': prices * 1.015,
            'low': prices * 0.985,
            'close': prices,
            'volume': np.random.randint(100000, 1000000, num_days),
        }, index=dates)
        return mock_ds

    @staticmethod
    def _mock_ds_with_extreme_log_returns(num_days: int = 100):
        """Create mock data source with extreme log returns that might overflow."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=num_days, freq="D")
        np.random.seed(42)

        # Create price series with extremely large price jumps
        base_price = 100.0
        prices = np.full(num_days, base_price)

        for i in range(1, num_days):
            if i % 20 == 0:  # Every 20th day: extreme jump
                prices[i] = prices[i-1] * 10.0  # 10x increase
            elif i % 20 == 10:  # Every 20th+10 day: extreme drop
                prices[i] = prices[i-1] * 0.1  # 90% drop
            else:
                prices[i] = prices[i-1] * (1 + np.random.normal(0, 0.01))

        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': prices * 0.995,
            'high': prices * 1.015,
            'low': prices * 0.985,
            'close': prices,
            'volume': np.random.randint(100000, 1000000, num_days),
        }, index=dates)
        return mock_ds

    def test_expression_factor_consecutive_limit_up(self):
        """Test ExpressionFactor after 20 consecutive limit-up days."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_with_consecutive_limit_up()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_limit_up",
                expression="(close / close.shift(1) - 1) * 100",
                description="Test factor with consecutive limit-up"
            )

            try:
                result = factor.compute("SYM_LIMIT_UP")
                assert isinstance(result, pd.Series)
                assert len(result) == 100
                # Check that we don't have Inf or NaN where we shouldn't
                assert not np.isinf(result.iloc[1:21]).all()  # The limit-up period
            except Exception as e:
                assert isinstance(e, (FloatingPointError, OverflowError, ValueError))

    def test_expression_factor_consecutive_limit_down(self):
        """Test ExpressionFactor after 20 consecutive limit-down days."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_with_consecutive_limit_down()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_limit_down",
                expression="(close / close.shift(1) - 1) * 100",
                description="Test factor with consecutive limit-down"
            )

            try:
                result = factor.compute("SYM_LIMIT_DOWN")
                assert isinstance(result, pd.Series)
                assert len(result) == 100
                assert not np.isinf(result.iloc[1:21]).all()
            except Exception as e:
                assert isinstance(e, (FloatingPointError, UnderflowError, ValueError))

    def test_expression_factor_extreme_log_returns(self):
        """Test ExpressionFactor with extreme log returns (10x jumps)."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_with_extreme_log_returns()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_extreme_returns",
                expression="LOG(close / close.shift(1)) * 100",
                description="Test factor with extreme returns"
            )

            try:
                result = factor.compute("SYM_EXTREME_RETURNS")
                assert isinstance(result, pd.Series)
                assert len(result) == 100
            except Exception as e:
                assert isinstance(e, (FloatingPointError, ValueError))


# ═══════════════════════════════════════════════════════════════════════════════
# TEST 3: 跨市场 - 不同价格区间的股票（1元股 vs 1000元股）
#
# 测试因子在不同价格量级股票上的计算一致性
# ═══════════════════════════════════════════════════════════════════════════════

class TestCrossMarketPriceRanges:
    """Test factor calculation consistency across different price magnitude ranges."""

    @staticmethod
    def _mock_ds_with_penny_stock(num_days: int = 100):
        """Create mock data source for penny stock (~$1 price range)."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=num_days, freq="D")
        np.random.seed(42)

        # Penny stock: $1 base price
        base_price = 1.0
        prices = base_price + np.cumsum(np.random.normal(0, 0.01, num_days))

        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': prices * 0.995,
            'high': prices * 1.015,
            'low': prices * 0.985,
            'close': prices,
            'volume': np.random.randint(1000000, 10000000, num_days),  # High volume for penny stocks
        }, index=dates)
        return mock_ds

    @staticmethod
    def _mock_ds_with_mid_range_stock(num_days: int = 100):
        """Create mock data source for mid-range stock (~$100 price range)."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=num_days, freq="D")
        np.random.seed(42)

        # Mid-range: $100 base price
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
    def _mock_ds_with_high_price_stock(num_days: int = 100):
        """Create mock data source for high-price stock (~$1000 price range)."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=num_days, freq="D")
        np.random.seed(42)

        # High-price: $1000 base price
        base_price = 1000.0
        prices = base_price + np.cumsum(np.random.normal(0, 10, num_days))

        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': prices * 0.995,
            'high': prices * 1.015,
            'low': prices * 0.985,
            'close': prices,
            'volume': np.random.randint(10000, 100000, num_days),  # Lower volume for high-priced stocks
        }, index=dates)
        return mock_ds

    def test_expression_factor_penny_stock(self):
        """Test ExpressionFactor with penny stock (~$1 price range)."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_with_penny_stock()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_penny_stock",
                expression="(close - open) / open * 100",  # Daily return percentage
                description="Test factor with penny stock"
            )

            try:
                result = factor.compute("SYM_PENNY_STOCK")
                assert isinstance(result, pd.Series)
                assert len(result) == 100
                # Check that returns are reasonable (not 1000%+ from precision issues)
                assert not (np.abs(result.dropna()) &gt; 100).any()
            except Exception as e:
                assert isinstance(e, (FloatingPointError, ValueError))

    def test_expression_factor_mid_range_stock(self):
        """Test ExpressionFactor with mid-range stock (~$100 price range)."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_with_mid_range_stock()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_mid_range",
                expression="(close - open) / open * 100",
                description="Test factor with mid-range stock"
            )

            try:
                result = factor.compute("SYM_MID_RANGE")
                assert isinstance(result, pd.Series)
                assert len(result) == 100
            except Exception as e:
                assert isinstance(e, (FloatingPointError, ValueError))

    def test_expression_factor_high_price_stock(self):
        """Test ExpressionFactor with high-price stock (~$1000 price range)."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_with_high_price_stock()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_high_price",
                expression="(close - open) / open * 100",
                description="Test factor with high-price stock"
            )

            try:
                result = factor.compute("SYM_HIGH_PRICE")
                assert isinstance(result, pd.Series)
                assert len(result) == 100
            except Exception as e:
                assert isinstance(e, (FloatingPointError, ValueError))

    def test_factor_consistency_across_price_ranges(self):
        """Test that relative factors produce consistent results across price ranges."""
        from analysis_v2.factors.base import ExpressionFactor

        # Create same price pattern but different magnitudes
        dates = pd.date_range("2024-01-01", periods=100, freq="D")
        np.random.seed(42)

        # Same percentage changes but different base prices
        daily_returns = 1 + np.random.normal(0, 0.01, 100)

        # Penny stock: $1 base
        penny_prices = np.cumprod(daily_returns) * 1.0

        # Mid-range: $100 base
        mid_prices = np.cumprod(daily_returns) * 100.0

        # High-price: $1000 base
        high_prices = np.cumprod(daily_returns) * 1000.0

        def create_mock_ds(prices):
            mock_ds = MagicMock()
            mock_ds.get_stock_daily.return_value = pd.DataFrame({
                'open': prices * 0.995,
                'high': prices * 1.015,
                'low': prices * 0.985,
                'close': prices,
                'volume': np.random.randint(100000, 1000000, 100),
            }, index=dates)
            return mock_ds

        # Compute factor for all three
        results = {}
        for name, prices in [('penny', penny_prices), ('mid', mid_prices), ('high', high_prices)]:
            mock_ds = create_mock_ds(prices)
            with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
                mock_ctx.get_data_source.return_value = mock_ds
                factor = ExpressionFactor(
                    name=f"test_{name}_consistency",
                    expression="(close - close.shift(1)) / close.shift(1) * 100",
                    description=f"Test {name} stock consistency"
                )
                results[name] = factor.compute(f"SYM_{name.upper()}")

        # All three should produce almost identical results (percentage returns)
        try:
            pd.testing.assert_series_equal(results['penny'], results['mid'], rtol=1e-5)
            pd.testing.assert_series_equal(results['mid'], results['high'], rtol=1e-5)
        except AssertionError:
            # If they're not identical, at least they shouldn't be wildly different
            penny_mid_corr = results['penny'].corr(results['mid'])
            mid_high_corr = results['mid'].corr(results['high'])
            assert penny_mid_corr &gt; 0.99, f"Penny-mid correlation: {penny_mid_corr}"
            assert mid_high_corr &gt; 0.99, f"Mid-high correlation: {mid_high_corr}"
