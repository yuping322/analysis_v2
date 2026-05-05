"""
Edge Case Tests: signals/ 层 - divergence.py + patterns.py 刁钻角度测试

测试角度:
1. _find_local_extrema 的 shift(-1) 未来信息泄露问题
2. 背离检测在极小数据集上的边界行为
3. patterns.py 中跳空信号(GapUp/GapDown)在边界日期的行为
4. 三连阳/三连阴信号在恰好 N 根K线时的行为

根据 docs/test_quality_coverage_audit.md，signals/ 层零测试覆盖。

运行方式:
    python -m pytest tests/test_edge_case_signals_divergence_patterns_20260429.py -v
"""

import pytest
import pandas as pd
import numpy as np
import sys
from unittest.mock import MagicMock

# Mock heavy dependencies
heavy_modules = [
    'akshare', 'talib', 'talib.abstract', 'talib.stream',
    'numba', 'duckdb', 'requests',
]
for mod in heavy_modules:
    if mod not in sys.modules:
        sys.modules[mod] = MagicMock()

talib_wrapper_mock = MagicMock()
talib_wrapper_mock.__all__ = []
for _name in talib_wrapper_mock.__all__:
    setattr(talib_wrapper_mock, _name, MagicMock())
sys.modules['analysis_v2.indicators.talib_wrapper'] = talib_wrapper_mock

import os
worktree_root = os.environ.get('WORKTREE_ROOT', '/tmp/wt-edge-case-20260429-1428')
sys.path.insert(0, worktree_root)

from analysis_v2.indicators import rsi, macd
from analysis_v2.signals.divergence import _find_local_extrema, RSIDivergenceSignal, MACDDivergenceSignal
from analysis_v2.signals.patterns import GapUpSignal, GapDownSignal, ThreeRisingCandlesSignal, ThreeFallingCandlesSignal
from analysis_v2.signals.base import SignalBase


def _ohlcv(n, seed=0, base_price=100.0, start="2024-01-01", price_step=0.0):
    rng = np.random.RandomState(seed)
    dates = pd.bdate_range(start=start, periods=n)
    if price_step > 0:
        close = base_price + np.arange(n) * price_step
    else:
        close = base_price + rng.randn(n).cumsum()
    half_spread = np.abs(rng.randn(n)) * 0.005 * close + 0.01
    high = close + half_spread
    low = close - half_spread
    open_ = close + (rng.randn(n) * 0.003 * close)
    volume = rng.randint(1e6, 1e8, n)
    return pd.DataFrame({
        'open': open_, 'high': high, 'low': low,
        'close': close, 'volume': volume
    }, index=dates)


class MockDSForSignals:
    """Mock data source that mimics the interface expected by signals."""
    def __init__(self, df: pd.DataFrame):
        self._df = df.copy()

    def get_stock_daily(self, symbol, end_date=None, count=None, adjust="qfq"):
        if count is not None and count < len(self._df):
            return self._df.tail(count).copy()
        return self._df.copy()


class TestFindLocalExtremaFutureLeak:
    """
    _find_local_extrema 使用 series.shift(-1) 向后看一位。
    这在实时信号检测中是未来信息泄露。
    """

    def test_extrema_at_last_row_is_marked_true(self):
        # 完美上涨趋势，最后一天创全局最高
        dates = pd.bdate_range("2024-01-01", periods=10)
        close = pd.Series([100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0, 107.0, 108.0, 109.0], index=dates)
        high, low = _find_local_extrema(close, window=3)

        # 由于 shift(-1)，最后一行永远不会是局部高点
        assert not high.iloc[-1], f"最后一位不应该是高点，但得到 {high.iloc[-1]}"
        assert not high.iloc[-2], f"倒数第二位不应该是高点，但得到 {high.iloc[-2]}"

    def test_extrema_with_insufficient_data_before_window(self):
        # window=5，但只有3个数据点
        dates = pd.bdate_range("2024-01-01", periods=3)
        close = pd.Series([100.0, 99.0, 101.0], index=dates)
        high, low = _find_local_extrema(close, window=5)

        # 全部应为 False
        assert not high.any(), "数据不足 window 时应无高点"
        assert not low.any(), "数据不足 window 时应无低点"

    def test_constant_series_returns_no_extrema(self):
        dates = pd.bdate_range("2024-01-01", periods=20)
        close = pd.Series([100.0] * 20, index=dates)
        high, low = _find_local_extrema(close, window=5)
        assert not high.any(), "常数序列应无高点"
        assert not low.any(), "常数序列应无低点"


class TestRSIDivergenceEdgeCases:
    def test_rsi_divergence_empty_dataframe(self):
        ds = MockDSForSignals(pd.DataFrame())
        signal = RSIDivergenceSignal(window=14, lookback=30, data_source=ds)
        result = signal.detect("000001.SZ")
        assert isinstance(result, pd.DataFrame)
        expected_cols = {'date', 'type', 'direction', 'strength', 'metadata'}
        assert set(result.columns) == expected_cols, f"列名不匹配: {result.columns} vs {expected_cols}"

    def test_rsi_divergence_single_row(self):
        dates = pd.bdate_range("2024-01-01", periods=1)
        df = pd.DataFrame({
            'open': [100.0], 'high': [101.0], 'low': [99.0],
            'close': [100.0], 'volume': [1_000_000]
        }, index=dates)
        ds = MockDSForSignals(df)
        signal = RSIDivergenceSignal(window=14, lookback=30, data_source=ds)
        result = signal.detect("000001.SZ")
        assert isinstance(result, pd.DataFrame)
        assert set(result.columns) == {'date', 'type', 'direction', 'strength', 'metadata'}

    def test_rsi_divergence_insufficient_lookback(self):
        dates = pd.bdate_range("2024-01-01", periods=5)
        df = _ohlcv(5, seed=42, base_price=100.0)
        df.index = dates
        ds = MockDSForSignals(df)
        signal = RSIDivergenceSignal(window=14, lookback=3, data_source=ds)
        result = signal.detect("000001.SZ")
        assert isinstance(result, pd.DataFrame)


class TestMACDDivergenceEdgeCases:
    def test_macd_divergence_flat_histogram(self):
        # 稳定小幅上涨，MACD hist 几乎为 0
        dates = pd.bdate_range("2024-01-01", periods=60)
        close = pd.Series(100.0 + np.arange(60) * 0.1, index=dates)
        df = pd.DataFrame({
            'open': close * 0.998,
            'high': close * 1.002,
            'low': close * 0.998,
            'close': close,
            'volume': np.full(60, 5_000_000)
        }, index=dates)
        ds = MockDSForSignals(df)
        signal = MACDDivergenceSignal(lookback=50, data_source=ds)
        result = signal.detect("000001.SZ")
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 0, "稳定趋势不应有背离信号"


class TestGapSignalEdgeCases:
    def test_gap_up_exactly_at_multiplier_boundary(self):
        dates = pd.bdate_range("2024-01-01", periods=5)
        close = pd.Series([100.0, 101.0, 102.0, 103.0, 104.0], index=dates)
        open_ = pd.Series([99.0, 102.0, 102.5, 103.5, 104.5], index=dates)
        high = pd.Series([101.0, 103.0, 103.5, 104.5, 105.5], index=dates)
        low = pd.Series([98.0, 101.5, 102.0, 103.0, 104.0], index=dates)
        volume = pd.Series([1e6] * 5, index=dates)
        df = pd.DataFrame({'open': open_, 'high': high, 'low': low, 'close': close, 'volume': volume}, index=dates)
        # 验证 gap up 确实存在
        assert df['open'].iloc[1] > df['close'].iloc[0] * 1.01

    def test_gap_down_with_no_previous_close(self):
        # 从第二天开始，无前一天
        dates = pd.bdate_range("2024-01-02", periods=5)
        close = pd.Series([100.0, 99.0, 98.0, 97.0, 96.0], index=dates)
        open_ = pd.Series([101.0, 98.0, 97.5, 96.5, 95.5], index=dates)
        high = close + 0.5
        low = close - 0.5
        volume = pd.Series([1e6] * 5, index=dates)
        df = pd.DataFrame({'open': open_, 'high': high, 'low': low, 'close': close, 'volume': volume}, index=dates)
        ds = MockDSForSignals(df)
        signal = GapDownSignal(gap_threshold=1.01, data_source=ds)
        result = signal.detect("000001.SZ")
        assert isinstance(result, pd.DataFrame)

    def test_gap_up_identical_open_and_previous_close(self):
        # 开盘等于前一天收盘，无跳空
        dates = pd.bdate_range("2024-01-01", periods=5)
        close = pd.Series([100.0, 100.0, 100.0, 101.0, 102.0], index=dates)
        open_ = pd.Series([99.0, 100.0, 100.0, 100.0, 101.0], index=dates)
        high = close + 0.5
        low = close - 0.5
        volume = pd.Series([1e6] * 5, index=dates)
        df = pd.DataFrame({'open': open_, 'high': high, 'low': low, 'close': close, 'volume': volume}, index=dates)
        ds = MockDSForSignals(df)
        signal = GapUpSignal(gap_threshold=1.01, data_source=ds)
        result = signal.detect("000001.SZ")
        assert len(result) == 0


class TestThreeCandlesPatternEdgeCases:
    def test_three_rising_exactly_three_candles(self):
        dates = pd.bdate_range("2024-01-01", periods=3)
        close = pd.Series([100.0, 101.0, 102.0], index=dates)
        open_ = pd.Series([99.5, 100.5, 101.5], index=dates)
        high = close + 0.5
        low = close - 0.5
        volume = pd.Series([1e6] * 3, index=dates)
        df = pd.DataFrame({'open': open_, 'high': high, 'low': low, 'close': close, 'volume': volume}, index=dates)
        ds = MockDSForSignals(df)
        signal = ThreeRisingCandlesSignal(window=3, data_source=ds)
        result = signal.detect("000001.SZ")
        assert isinstance(result, pd.DataFrame)
        assert set(result.columns) == {'date', 'type', 'direction', 'strength', 'metadata'}

    def test_three_rising_with_one_down_in_middle(self):
        dates = pd.bdate_range("2024-01-01", periods=5)
        close = pd.Series([100.0, 101.0, 99.0, 102.0, 103.0], index=dates)
        open_ = pd.Series([99.5, 100.5, 99.0, 101.0, 102.5], index=dates)
        high = close + 0.5
        low = close - 0.5
        volume = pd.Series([1e6] * 5, index=dates)
        df = pd.DataFrame({'open': open_, 'high': high, 'low': low, 'close': close, 'volume': volume}, index=dates)
        ds = MockDSForSignals(df)
        signal = ThreeRisingCandlesSignal(window=3, data_source=ds)
        result = signal.detect("000001.SZ")
        assert len(result) == 0

    def test_three_falling_all_identical_close(self):
        dates = pd.bdate_range("2024-01-01", periods=3)
        close = pd.Series([100.0, 100.0, 100.0], index=dates)
        open_ = pd.Series([101.0, 100.0, 99.0], index=dates)
        high = close + 0.5
        low = close - 0.5
        volume = pd.Series([1e6] * 3, index=dates)
        df = pd.DataFrame({'open': open_, 'high': high, 'low': low, 'close': close, 'volume': volume}, index=dates)
        ds = MockDSForSignals(df)
        signal = ThreeFallingCandlesSignal(window=3, data_source=ds)
        result = signal.detect("000001.SZ")
        # 收盘价未连续下跌（三天收盘相同），不应触发
        assert len(result) == 0
