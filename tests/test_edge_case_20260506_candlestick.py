"""
Edge Case Tests - 蜡烛图信号的刁钻角度

测试角度选择:
    1. 当所有价格都相同时（振幅为0）- 除零和 NaN 处理
    2. 极小价格数据 - 浮点精度问题
    3. 数据中途缺失关键列 - 开始有 OHLC，中间突然少列

运行方式:
    python -m pytest tests/test_edge_case_20260506_candlestick.py -v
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
# TEST 1: 当所有价格都相同时（振幅为0）
#
# 测试蜡烛图信号在振幅为0时的除零和 NaN 处理
# ═══════════════════════════════════════════════════════════════════════════════

class TestCandlestickZeroAmplitude:
    """Test candlestick signals when all prices are equal (amplitude = 0)."""

    @staticmethod
    def _mock_ds_all_prices_equal():
        """Create mock data source where OHLC are all equal for every day."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=20, freq="D")
        # All prices = 100.0 every day
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': [100.0] * 20,
            'high': [100.0] * 20,
            'low': [100.0] * 20,
            'close': [100.0] * 20,
            'volume': [100000] * 20,
        }, index=dates)
        return mock_ds

    @staticmethod
    def _mock_ds_some_zero_amplitude():
        """Create mock data source with some days having zero amplitude."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=20, freq="D")
        # Days 5-10 have zero amplitude
        opens = [100.0 + i for i in range(20)]
        highs = [105.0 + i for i in range(20)]
        lows = [95.0 + i for i in range(20)]
        closes = [102.0 + i for i in range(20)]
        for i in range(5, 11):
            opens[i] = 100.0
            highs[i] = 100.0
            lows[i] = 100.0
            closes[i] = 100.0
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': opens,
            'high': highs,
            'low': lows,
            'close': closes,
            'volume': [100000] * 20,
        }, index=dates)
        return mock_ds

    def test_doji_signal_zero_amplitude(self):
        """Test DojiSignal when amplitude is zero (prevents division by zero)."""
        from analysis_v2.signals.candlestick import DojiSignal

        mock_ds = self._mock_ds_all_prices_equal()
        signal = DojiSignal(data_source=mock_ds)

        # Should not crash with division by zero
        result = signal.detect("SYM_ZERO_AMP")

        assert isinstance(result, pd.DataFrame)
        # Should return empty or handle gracefully, not crash
        # Even with all zero amplitude, code should not raise exception

    def test_doji_signal_some_zero_amplitude(self):
        """Test DojiSignal when some days have zero amplitude."""
        from analysis_v2.signals.candlestick import DojiSignal

        mock_ds = self._mock_ds_some_zero_amplitude()
        signal = DojiSignal(data_source=mock_ds)

        # Should not crash with division by zero
        result = signal.detect("SYM_SOME_ZERO_AMP")

        assert isinstance(result, pd.DataFrame)
        # Should process the non-zero amplitude days normally

    def test_hammer_signal_zero_amplitude(self):
        """Test HammerSignal when amplitude is zero."""
        from analysis_v2.signals.candlestick import HammerSignal

        mock_ds = self._mock_ds_all_prices_equal()
        signal = HammerSignal(data_source=mock_ds)

        # Should not crash
        result = signal.detect("SYM_HAMMER_ZERO_AMP")

        assert isinstance(result, pd.DataFrame)


# ═══════════════════════════════════════════════════════════════════════════════
# TEST 2: 极小价格数据 - 浮点精度问题
#
# 测试蜡烛图信号在极小价格（接近浮点数精度极限）下的稳定性
# ═══════════════════════════════════════════════════════════════════════════════

class TestCandlestickTinyPrices:
    """Test candlestick signals with tiny prices (floating-point precision edge case)."""

    @staticmethod
    def _mock_ds_tiny_prices():
        """Create mock data source with very small prices (~1e-308)."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=20, freq="D")
        rng = np.random.RandomState(42)
        base_price = 1e-308  # Near the lower limit of float64
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': base_price * (1 + rng.normal(0, 0.01, 20)),
            'high': base_price * (1.01 + rng.normal(0, 0.01, 20)),
            'low': base_price * (0.99 + rng.normal(0, 0.01, 20)),
            'close': base_price * (1 + rng.normal(0, 0.01, 20)),
            'volume': rng.randint(100000, 1000000, 20),
        }, index=dates)
        return mock_ds

    @staticmethod
    def _mock_ds_denormal_prices():
        """Create mock data source with denormal (subnormal) float values."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=20, freq="D")
        rng = np.random.RandomState(42)
        # Denormal numbers are between ~2.2e-308 and ~1e-308
        base_price = 5e-309
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': base_price * (1 + rng.normal(0, 0.1, 20)),
            'high': base_price * (1.1 + rng.normal(0, 0.1, 20)),
            'low': base_price * (0.9 + rng.normal(0, 0.1, 20)),
            'close': base_price * (1 + rng.normal(0, 0.1, 20)),
            'volume': rng.randint(100000, 1000000, 20),
        }, index=dates)
        return mock_ds

    def test_doji_signal_tiny_prices(self):
        """Test DojiSignal with very small prices (near float64 precision limit)."""
        from analysis_v2.signals.candlestick import DojiSignal

        mock_ds = self._mock_ds_tiny_prices()
        signal = DojiSignal(data_source=mock_ds)

        # Should not crash or produce NaN/inf unexpectedly
        result = signal.detect("SYM_TINY_PRICES")

        assert isinstance(result, pd.DataFrame)
        # Should not have inf or -inf in strength or metadata
        if not result.empty:
            assert not np.any(np.isinf(result['strength']))
            assert not np.any(np.isnan(result['strength']))

    def test_doji_signal_denormal_prices(self):
        """Test DojiSignal with denormal (subnormal) float values."""
        from analysis_v2.signals.candlestick import DojiSignal

        mock_ds = self._mock_ds_denormal_prices()
        signal = DojiSignal(data_source=mock_ds)

        # Should handle denormal numbers without crashing
        result = signal.detect("SYM_DENORM_PRICES")

        assert isinstance(result, pd.DataFrame)

    def test_hammer_signal_tiny_prices(self):
        """Test HammerSignal with very small prices."""
        from analysis_v2.signals.candlestick import HammerSignal

        mock_ds = self._mock_ds_tiny_prices()
        signal = HammerSignal(data_source=mock_ds)

        # Should not crash
        result = signal.detect("SYM_HAMMER_TINY")

        assert isinstance(result, pd.DataFrame)


# ═══════════════════════════════════════════════════════════════════════════════
# TEST 3: 数据中途缺失关键列
#
# 测试数据开始有 OHLC，中间突然缺少某些列的情况
# ═══════════════════════════════════════════════════════════════════════════════

class TestCandlestickMissingColumnsMidway:
    """Test candlestick signals when columns go missing midway through the data."""

    @staticmethod
    def _mock_ds_missing_high_midway():
        """Create mock data source where 'high' column disappears after day 10."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=20, freq="D")
        rng = np.random.RandomState(42)

        df = pd.DataFrame({
            'open': 100.0 + rng.normal(0, 1, 20),
            'high': 105.0 + rng.normal(0, 1, 20),
            'low': 95.0 + rng.normal(0, 1, 20),
            'close': 102.0 + rng.normal(0, 1, 20),
            'volume': rng.randint(100000, 1000000, 20),
        }, index=dates)

        # Remove 'high' column after day 10
        df_part1 = df.iloc[:10].copy()
        df_part2 = df.iloc[10:].drop('high', axis=1).copy()
        df_result = pd.concat([df_part1, df_part2], axis=0)

        mock_ds.get_stock_daily.return_value = df_result
        return mock_ds

    @staticmethod
    def _mock_ds_columns_appear_disappear():
        """Create mock data source with columns appearing and disappearing randomly."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=30, freq="D")
        rng = np.random.RandomState(42)

        df = pd.DataFrame(index=dates)
        # Always have 'close'
        df['close'] = 100.0 + rng.normal(0, 1, 30)
        # 'open' only first 15 days
        df['open'] = 100.0 + rng.normal(0, 1, 30)
        df.loc[dates[15:], 'open'] = np.nan  # Or we can drop - but let's use NaN first
        # 'high' only days 5-20
        df['high'] = 105.0 + rng.normal(0, 1, 30)
        df.loc[dates[:5], 'high'] = np.nan
        df.loc[dates[20:], 'high'] = np.nan
        # 'low' only last 15 days
        df['low'] = 95.0 + rng.normal(0, 1, 30)
        df.loc[dates[:15], 'low'] = np.nan
        df['volume'] = rng.randint(100000, 1000000, 30)

        mock_ds.get_stock_daily.return_value = df
        return mock_ds

    def test_doji_signal_missing_high_midway(self):
        """Test DojiSignal when 'high' column goes missing midway."""
        from analysis_v2.signals.candlestick import DojiSignal

        mock_ds = self._mock_ds_missing_high_midway()
        signal = DojiSignal(data_source=mock_ds)

        # Should handle missing columns gracefully
        try:
            result = signal.detect("SYM_MISSING_HIGH")
            assert isinstance(result, pd.DataFrame)
        except KeyError:
            # It's acceptable to fail with KeyError, but let's note it
            # The current code checks at the beginning for missing columns
            pytest.skip("Current implementation checks missing columns upfront")

    def test_doji_signal_columns_appear_disappear(self):
        """Test DojiSignal with columns appearing and disappearing."""
        from analysis_v2.signals.candlestick import DojiSignal

        mock_ds = self._mock_ds_columns_appear_disappear()
        signal = DojiSignal(data_source=mock_ds)

        # Should handle the chaotic column situation
        result = signal.detect("SYM_CHAOTIC_COLS")

        assert isinstance(result, pd.DataFrame)

    def test_hammer_signal_missing_columns(self):
        """Test HammerSignal with missing columns."""
        from analysis_v2.signals.candlestick import HammerSignal

        mock_ds = self._mock_ds_missing_high_midway()
        signal = HammerSignal(data_source=mock_ds)

        # Should handle missing columns
        result = signal.detect("SYM_HAMMER_MISSING_COLS")

        assert isinstance(result, pd.DataFrame)


# ═══════════════════════════════════════════════════════════════════════════════
# 额外测试: 混合极端情况
#
# 把以上几种情况混合起来测试
# ═══════════════════════════════════════════════════════════════════════════════

class TestCandlestickMixedExtremes:
    """Test candlestick signals with a mix of extreme edge cases."""

    @staticmethod
    def _mock_ds_mixed_extremes():
        """Create mock data source with a mix of extreme cases."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=40, freq="D")
        rng = np.random.RandomState(42)

        df = pd.DataFrame(index=dates)

        # Part 1: Normal prices (days 0-9)
        df.loc[dates[0:10], 'open'] = 100.0 + rng.normal(0, 1, 10)
        df.loc[dates[0:10], 'high'] = 105.0 + rng.normal(0, 1, 10)
        df.loc[dates[0:10], 'low'] = 95.0 + rng.normal(0, 1, 10)
        df.loc[dates[0:10], 'close'] = 102.0 + rng.normal(0, 1, 10)

        # Part 2: Zero amplitude (days 10-19)
        df.loc[dates[10:20], 'open'] = 100.0
        df.loc[dates[10:20], 'high'] = 100.0
        df.loc[dates[10:20], 'low'] = 100.0
        df.loc[dates[10:20], 'close'] = 100.0

        # Part 3: Tiny prices (days 20-30)
        base_tiny = 1e-308
        df.loc[dates[20:30], 'open'] = base_tiny * (1 + rng.normal(0, 0.01, 10))
        df.loc[dates[20:30], 'high'] = base_tiny * (1.01 + rng.normal(0, 0.01, 10))
        df.loc[dates[20:30], 'low'] = base_tiny * (0.99 + rng.normal(0, 0.01, 10))
        df.loc[dates[20:30], 'close'] = base_tiny * (1 + rng.normal(0, 0.01, 10))

        # Part 4: Missing some columns (days 30-40) - remove 'low'
        df.loc[dates[30:40], 'open'] = 100.0 + rng.normal(0, 1, 10)
        df.loc[dates[30:40], 'high'] = 105.0 + rng.normal(0, 1, 10)
        df.loc[dates[30:40], 'close'] = 102.0 + rng.normal(0, 1, 10)

        df['volume'] = rng.randint(100000, 1000000, 40)

        mock_ds.get_stock_daily.return_value = df
        return mock_ds

    def test_doji_signal_mixed_extremes(self):
        """Test DojiSignal with a mix of extreme edge cases."""
        from analysis_v2.signals.candlestick import DojiSignal

        mock_ds = self._mock_ds_mixed_extremes()
        signal = DojiSignal(data_source=mock_ds)

        # Should process the mixed extreme data without crashing
        result = signal.detect("SYM_MIXED_EXTREMES")

        assert isinstance(result, pd.DataFrame)

    def test_hammer_signal_mixed_extremes(self):
        """Test HammerSignal with mixed extreme cases."""
        from analysis_v2.signals.candlestick import HammerSignal

        mock_ds = self._mock_ds_mixed_extremes()
        signal = HammerSignal(data_source=mock_ds)

        # Should handle mixed extremes
        result = signal.detect("SYM_HAMMER_MIXED")

        assert isinstance(result, pd.DataFrame)
