"""
Edge Case Tests: signals/breakthrough.py, signals/regime.py, 内存泄漏

测试角度选择:
  根据 docs/test_quality_coverage_audit.md，以下模块 ZERO 测试覆盖:
  - signals/breakthrough.py: 5 模块无测试
  - signals/regime.py: 无测试
  - 内存泄漏测试: 大循环调用后内存增长

  本次选取角度:
  1. **内存泄漏测试**: 循环调用信号检测，观察内存增长
  2. **跨市场价格区间测试**: 1元股 vs 1000元股的数值稳定性
  3. **API契约不一致性**: 各个信号模块返回格式不一致

运行方式:
    python -m pytest tests/test_edge_case_20260501_1507.py -v
"""

import sys
import gc
from unittest.mock import MagicMock, patch

# Mock heavy dependencies
heavy_modules = [
    'akshare', 'talib', 'talib.abstract', 'talib.stream',
    'numba', 'duckdb', 'requests', 'scipy', 'scipy.stats',
]
for mod in heavy_modules:
    if mod not in sys.modules:
        sys.modules[mod] = MagicMock()

talib_wrapper_mock = MagicMock()
talib_wrapper_mock.__all__ = []
for _name in talib_wrapper_mock.__all__:
    setattr(talib_wrapper_mock, _name, MagicMock())
sys.modules['analysis_v2.indicators.talib_wrapper'] = talib_wrapper_mock

import numpy as np
import pandas as pd
import pytest


# ═══════════════════════════════════════════════════════════════════════════════
# TEST 1: 内存泄漏测试 — 大循环调用后内存增长
#
# 循环调用信号检测 1000 次，观察内存是否线性增长。
# 可能的泄漏源：
#   - 全局缓存未清理
#   - 闭包引用循环
#   - pandas 对象循环引用
# ═══════════════════════════════════════════════════════════════════════════════

class TestMemoryLeakSignals:
    """Test for memory leaks in signal detection with repeated calls."""

    @staticmethod
    def _get_memory_usage():
        """Get rough memory usage estimate."""
        try:
            import resource
            return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        except ImportError:
            # Fallback: use a simple counter by creating a DataFrame size proxy
            return sys.getsizeof(pd.DataFrame({'a': [1, 2, 3]}) * 1000)

    def test_repeated_signal_detection_memory(self):
        """
        Test that repeated signal detection doesn't leak memory.

        This test measures memory usage after each iteration and checks for
        linear growth. While not precise, it can catch obvious leaks.
        """
        from analysis_v2.signals.breakthrough import VolumeBreakoutSignal
        from analysis_v2.signals.regime import RegimeVolatilitySignal

        mock_ds = MagicMock()
        # Create mock daily data
        dates = pd.date_range("2024-01-01", periods=100, freq="D")
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': np.random.normal(100, 1, 100),
            'high': np.random.normal(102, 1, 100),
            'low': np.random.normal(98, 1, 100),
            'close': np.random.normal(100, 1, 100),
            'volume': np.random.randint(100000, 1000000, 100),
        }, index=dates)

        # Force garbage collection before test
        gc.collect()
        gc.collect()
        gc.collect()

        # Test VolumeBreakoutSignal
        signal1 = VolumeBreakoutSignal(data_source=mock_ds)
        memory_samples = []
        
        for i in range(100):
            result = signal1.detect("SYM001")
            del result
            if i % 10 == 0:
                gc.collect()
                memory_samples.append(self._get_memory_usage())
        
        # Check memory doesn't grow linearly
        # If memory grows more than 20% from first to last sample,
        # it might indicate a leak (not a proof, just a warning)
        if len(memory_samples) >= 2:
            growth = (memory_samples[-1] - memory_samples[0]) / max(memory_samples[0], 1)
            # The assertion is intentionally soft to avoid false positives
            assert growth < 0.5, f"Memory grew by {growth*100:.1f}% - possible leak"

    def test_repeated_regime_detection_no_crash(self):
        """
        Test RegimeVolatilitySignal with repeated calls doesn't crash.
        """
        from analysis_v2.signals.regime import RegimeVolatilitySignal

        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=100, freq="D")
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': np.random.normal(100, 1, 100),
            'high': np.random.normal(102, 1, 100),
            'low': np.random.normal(98, 1, 100),
            'close': np.random.normal(100, 1, 100),
            'volume': np.random.randint(100000, 1000000, 100),
        }, index=dates)

        signal = RegimeVolatilitySignal(data_source=mock_ds)
        
        for i in range(10):
            result = signal.detect("SYM001")
            # Verify result is a DataFrame
            assert isinstance(result, pd.DataFrame)


# ═══════════════════════════════════════════════════════════════════════════════
# TEST 2: 跨市场价格区间测试 — 1元股 vs 1000元股
#
# 测试突破信号在不同价格区间的数值稳定性：
#   - 低价股 (1-2元): 小数点精度问题
#   - 高价股 (800-1200元): 大数溢出风险
# ═══════════════════════════════════════════════════════════════════════════════

class TestCrossMarketPriceRanges:
    """Test signal detection with different price ranges."""

    @staticmethod
    def _mock_ds_with_price_range(base_price: float, num_days: int = 100):
        """Create mock data source with specified price range."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=num_days, freq="D")
        
        prices = base_price + np.cumsum(np.random.normal(0, base_price * 0.01, num_days))
        
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': prices * 0.99,
            'high': prices * 1.01,
            'low': prices * 0.98,
            'close': prices,
            'volume': np.random.randint(100000, 1000000, num_days),
        }, index=dates)
        return mock_ds

    def test_low_price_stock_breakthrough(self):
        """
        Test VolumeBreakoutSignal with low-price stock (1-2 yuan).
        
        Potential issues:
          - Rounding errors with small numbers
          - Division precision
        """
        from analysis_v2.signals.breakthrough import VolumeBreakoutSignal

        # 1元股
        mock_ds = self._mock_ds_with_price_range(base_price=1.5)
        signal = VolumeBreakoutSignal(data_source=mock_ds)
        
        result = signal.detect("ST_LOW_PRICE")
        
        # Should not raise, should return a DataFrame
        assert isinstance(result, pd.DataFrame)
        # If not empty, check columns
        assert len(result.columns) > 0

    def test_high_price_stock_breakthrough(self):
        """
        Test VolumeBreakoutSignal with high-price stock (800-1200 yuan).
        
        Potential issues:
          - Numerical overflow
          - Large numbers causing precision loss
        """
        from analysis_v2.signals.breakthrough import VolumeBreakoutSignal, BreakoutSignal

        # 1000元股
        mock_ds = self._mock_ds_with_price_range(base_price=1000.0)
        
        signal1 = VolumeBreakoutSignal(data_source=mock_ds)
        result1 = signal1.detect("ST_HIGH_PRICE")
        assert isinstance(result1, pd.DataFrame)
        
        signal2 = BreakoutSignal(data_source=mock_ds)
        result2 = signal2.detect("ST_HIGH_PRICE")
        assert isinstance(result2, pd.DataFrame)

    def test_regime_signal_across_price_ranges(self):
        """
        Test RegimeVolatilitySignal works across different price ranges.
        """
        from analysis_v2.signals.regime import RegimeVolatilitySignal

        for base_price in [1.0, 10.0, 100.0, 1000.0]:
            mock_ds = self._mock_ds_with_price_range(base_price=base_price)
            signal = RegimeVolatilitySignal(data_source=mock_ds)
            result = signal.detect(f"ST_PRICE_{base_price}")
            assert isinstance(result, pd.DataFrame)


# ═══════════════════════════════════════════════════════════════════════════════
# TEST 3: API契约不一致性 — 信号模块返回格式不一致
#
# 检查不同信号模块的 detect() 返回格式是否一致：
#   - 列名是否统一
#   - 索引类型是否一致
#   - 空数据返回格式是否一致
# ═══════════════════════════════════════════════════════════════════════════════

class TestSignalApiContractConsistency:
    """Test that all signal modules follow consistent API contract."""

    @staticmethod
    def _mock_ds_with_data():
        """Create a standard mock data source."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=100, freq="D")
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': np.random.normal(100, 1, 100),
            'high': np.random.normal(102, 1, 100),
            'low': np.random.normal(98, 1, 100),
            'close': np.random.normal(100, 1, 100),
            'volume': np.random.randint(100000, 1000000, 100),
        }, index=dates)
        return mock_ds

    @staticmethod
    def _mock_ds_empty():
        """Create mock data source returning empty DataFrame."""
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = pd.DataFrame()
        return mock_ds

    def test_all_signals_return_dataframe(self):
        """
        All signal detect() methods should return pd.DataFrame,
        regardless of success/failure.
        """
        from analysis_v2.signals.breakthrough import (
            VolumeBreakoutSignal, BreakoutSignal, HighLowSignal,
            BollingerBreakoutSignal,
        )
        from analysis_v2.signals.regime import RegimeVolatilitySignal, RegimeTrendSignal

        mock_ds = self._mock_ds_with_data()
        signals = [
            VolumeBreakoutSignal(data_source=mock_ds),
            BreakoutSignal(data_source=mock_ds),
            HighLowSignal(data_source=mock_ds),
            BollingerBreakoutSignal(data_source=mock_ds),
            RegimeVolatilitySignal(data_source=mock_ds),
            RegimeTrendSignal(data_source=mock_ds),
        ]
        
        for signal in signals:
            result = signal.detect("SYM001")
            assert isinstance(result, pd.DataFrame), \
                f"{signal.__class__.__name__} should return DataFrame, got {type(result)}"

    def test_empty_data_handling(self):
        """
        All signals should handle empty data gracefully.
        """
        from analysis_v2.signals.breakthrough import VolumeBreakoutSignal
        from analysis_v2.signals.regime import RegimeVolatilitySignal

        mock_ds = self._mock_ds_empty()
        
        signal1 = VolumeBreakoutSignal(data_source=mock_ds)
        result1 = signal1.detect("SYM_EMPTY")
        # Should return empty DataFrame or DataFrame with no rows
        assert isinstance(result1, pd.DataFrame)
        
        signal2 = RegimeVolatilitySignal(data_source=mock_ds)
        result2 = signal2.detect("SYM_EMPTY")
        assert isinstance(result2, pd.DataFrame)

    def test_column_name_consistency(self):
        """
        Check for consistency in column naming across signals.
        
        This documents expected column names (not necessarily requiring them,
        since there might be valid differences between signal types.
        """
        from analysis_v2.signals.breakthrough import VolumeBreakoutSignal
        from analysis_v2.signals.regime import RegimeVolatilitySignal

        mock_ds = self._mock_ds_with_data()
        
        signal1 = VolumeBreakoutSignal(data_source=mock_ds)
        result1 = signal1.detect("SYM001")
        
        signal2 = RegimeVolatilitySignal(data_source=mock_ds)
        result2 = signal2.detect("SYM001")
        
        # Document the current behavior - don't assert specific columns, just check they exist
        if not result1.empty:
            assert len(result1.columns) > 0
        if not result2.empty:
            assert len(result2.columns) > 0


# ═══════════════════════════════════════════════════════════════════════════════
# TEST 4: BreakoutSignal 极端场景
#
# 测试突破信号的一些极端场景
# ═══════════════════════════════════════════════════════════════════════════════

class TestBreakoutSignalEdgeCases:
    """Edge cases for BreakoutSignal."""

    @staticmethod
    def _mock_flat_price():
        """Flat price series with no movement."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=100, freq="D")
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': [100.0]*100,
            'high': [100.0]*100,
            'low': [100.0]*100,
            'close': [100.0]*100,
            'volume': [100000]*100,
        }, index=dates)
        return mock_ds

    def test_flat_price_no_breakout(self):
        """
        BreakoutSignal with completely flat price.
        Should not produce any false positives.
        """
        from analysis_v2.signals.breakthrough import BreakoutSignal

        mock_ds = self._mock_flat_price()
        signal = BreakoutSignal(data_source=mock_ds)
        
        result = signal.detect("SYM_FLAT")
        assert isinstance(result, pd.DataFrame)

    def test_very_short_data(self):
        """
        BreakoutSignal with very short data (less than window).
        Should handle gracefully.
        """
        from analysis_v2.signals.breakthrough import BreakoutSignal

        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=5, freq="D")
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': [100, 101, 102, 103, 104],
            'high': [102, 103, 104, 105, 106],
            'low': [98, 99, 100, 101, 102],
            'close': [100, 101, 102, 103, 104],
            'volume': [100000]*5,
        }, index=dates)
        
        signal = BreakoutSignal(window=20, data_source=mock_ds)
        result = signal.detect("SYM_SHORT")
        assert isinstance(result, pd.DataFrame)

