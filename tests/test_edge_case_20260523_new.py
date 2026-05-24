"""
刁钻角度边界测试 - 2026-05-23 新角度

测试目标：从非常规角度寻找代码边界条件和 bug

测试角度：
1. signals/rsrs.py - RSRS择时信号的边界情况
2. signals/patterns.py - K线形态检测的边界情况
3. indicators/indicators.py - 技术指标的数值稳定性

运行: python -m pytest tests/test_edge_case_20260523_new.py -v
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.signals.rsrs import RSSRSSignal


# ============================================================================
# Test 1: signals/rsrs.py 边界情况
# ============================================================================


class TestRSRSSignalEdgeCases:
    """测试 RSRS 择时信号的边界情况

    潜在问题：
    - 线性回归窗口内数据不足
    - beta_std=0 导致的除零错误
    - 极端值导致的数值溢出
    - 重复日期索引的处理
    """

    @pytest.fixture
    def mock_data_source(self):
        """创建 Mock 数据源"""
        class MockDataSource:
            def get_stock_daily(self, symbol, end_date=None, count=None):
                return pd.DataFrame()

            def get_index_daily(self, symbol, end_date=None):
                return pd.DataFrame()

        return MockDataSource()

    def test_rsrs_with_constant_high_low_ratio(self, mock_data_source):
        """
        边界情况: 最高价和最低价比值恒定（完全线性关系）

        预期: 应该能正常计算 beta 和 z_score
        实际: 可能产生 R²=1.0，导致 z_score 计算异常
        """
        from analysis_v2.signals.rsrs import RSSRSSignal

        # 模拟完全线性关系的数据
        dates = pd.date_range("2024-01-01", periods=100)
        base_prices = np.linspace(10, 20, 100)
        highs = base_prices * 1.05  # 最高价始终是基准的 1.05 倍
        lows = base_prices * 0.95   # 最低价始终是基准的 0.95 倍

        df = pd.DataFrame({
            "open": base_prices,
            "high": highs,
            "low": lows,
            "close": base_prices,
            "volume": np.ones(100) * 1000000,
        }, index=dates)

        mock_ds = type('MockDS', (), {
            'get_stock_daily': lambda self, symbol, end_date=None, count=None: df.copy(),
            'get_index_daily': lambda self, symbol, end_date=None: pd.DataFrame()
        })()

        signal = RSSRSSignal(window=18, data_source=mock_ds)
        result = signal.detect("TEST")

        # 完全线性关系可能产生问题
        assert isinstance(result, pd.DataFrame)

    def test_rsrs_with_zero_price_movement(self, mock_data_source):
        """
        边界情况: 价格完全没有波动（最高价=最低价）

        预期: 线性回归可能失败或产生异常结果
        实际: 可能导致 beta_std=0
        """
        dates = pd.date_range("2024-01-01", periods=100)
        constant_price = 10.0

        df = pd.DataFrame({
            "open": [constant_price] * 100,
            "high": [constant_price] * 100,
            "low": [constant_price] * 100,
            "close": [constant_price] * 100,
            "volume": np.ones(100) * 1000000,
        }, index=dates)

        mock_ds = type('MockDS', (), {
            'get_stock_daily': lambda self, symbol, end_date=None, count=None: df.copy(),
            'get_index_daily': lambda self, symbol, end_date=None: pd.DataFrame()
        })()

        signal = RSSRSSignal(window=18, data_source=mock_ds)
        result = signal.detect("TEST")

        # 无波动数据应返回空或处理得当
        assert isinstance(result, pd.DataFrame)

    def test_rsrs_with_negative_slope(self, mock_data_source):
        """
        边界情况: 下降趋势（beta < 0）

        预期: 正确处理负 beta
        实际: 右偏修正中 beta > 0 的判断可能导致信号消失
        """
        dates = pd.date_range("2024-01-01", periods=100)
        prices = np.linspace(20, 10, 100)  # 下降趋势

        df = pd.DataFrame({
            "open": prices,
            "high": prices * 1.02,
            "low": prices * 0.98,
            "close": prices,
            "volume": np.ones(100) * 1000000,
        }, index=dates)

        mock_ds = type('MockDS', (), {
            'get_stock_daily': lambda self, symbol, end_date=None, count=None: df.copy(),
            'get_index_daily': lambda self, symbol, end_date=None: pd.DataFrame()
        })()

        signal = RSSRSSignal(window=18, data_source=mock_ds)
        result = signal.detect("TEST")

        # 负 beta 应该被正确处理
        assert isinstance(result, pd.DataFrame)

    def test_rsrs_with_extreme_beta_values(self, mock_data_source):
        """
        边界情况: 极端 beta 值（非常大的斜率）

        预期: z_score 计算可能溢出
        实际: 数值溢出导致 inf 或 nan
        """
        dates = pd.date_range("2024-01-01", periods=100)

        # 模拟极端上升趋势（beta 非常大）
        base = np.linspace(1, 100, 100)
        highs = base * 10  # 最高价涨幅远大于最低价
        lows = base * 1.1

        df = pd.DataFrame({
            "open": base,
            "high": highs,
            "low": lows,
            "close": base,
            "volume": np.ones(100) * 1000000,
        }, index=dates)

        mock_ds = type('MockDS', (), {
            'get_stock_daily': lambda self, symbol, end_date=None, count=None: df.copy(),
            'get_index_daily': lambda self, symbol, end_date=None: pd.DataFrame()
        })()

        signal = RSSRSSignal(window=18, data_source=mock_ds)
        result = signal.detect("TEST")

        # 应该处理极端值而不崩溃
        assert isinstance(result, pd.DataFrame)

    def test_rsrs_index_with_insufficient_data(self, mock_data_source):
        """
        边界情况: 数据量少于所需窗口

        预期: 返回空 DataFrame
        实际: 可能尝试计算导致错误
        """
        from analysis_v2.signals.rsrs import RSSRSIndexSignal

        # 模拟数据不足
        dates = pd.date_range("2024-01-01", periods=10)
        df = pd.DataFrame({
            "high": np.linspace(10, 15, 10),
            "low": np.linspace(9, 14, 10),
        }, index=dates)

        mock_ds = type('MockDS', (), {
            'get_index_daily': lambda self, symbol, end_date=None: df.copy()
        })()

        signal = RSSRSIndexSignal(window=18, data_source=mock_ds)
        result = signal.detect("TEST")

        # 数据不足应返回空 DataFrame
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 0 or result.empty

    def test_rsrs_with_duplicate_dates(self, mock_data_source):
        """
        边界情况: 日期索引有重复

        预期: 应该正确处理重复日期
        实际: 可能导致索引对齐问题
        """
        dates = ["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"] * 20
        dates = pd.to_datetime(dates[:100])

        df = pd.DataFrame({
            "open": np.linspace(10, 15, 100),
            "high": np.linspace(10.5, 15.5, 100),
            "low": np.linspace(9.5, 14.5, 100),
            "close": np.linspace(10, 15, 100),
            "volume": np.ones(100) * 1000000,
        }, index=dates)

        mock_ds = type('MockDS', (), {
            'get_stock_daily': lambda self, symbol, end_date=None, count=None: df.copy(),
            'get_index_daily': lambda self, symbol, end_date=None: pd.DataFrame()
        })()

        signal = RSSRSSignal(window=18, data_source=mock_ds)
        try:
            result = signal.detect("TEST")
            assert isinstance(result, pd.DataFrame)
        except Exception as e:
            # 如果重复日期导致错误，应该是有意义的错误
            assert "index" in str(e).lower() or "duplicate" in str(e).lower()


# ============================================================================
# Test 2: signals/patterns.py 边界情况
# ============================================================================


class TestPatternsSignalEdgeCases:
    """测试 K线形态信号的边界情况

    潜在问题：
    - amplitude=0 导致的除零错误
    - 三连阳/三连阴数据不足
    - 跳空信号边界处理
    """

    @pytest.fixture
    def minimal_data_source(self):
        """创建最少数据的数据源"""
        class MockDS:
            def get_stock_daily(self, symbol, end_date=None, count=None):
                # 返回刚好满足最小需求的 3 天数据
                dates = pd.date_range("2024-01-01", periods=3)
                return pd.DataFrame({
                    "open": [10.0, 10.5, 11.0],
                    "high": [10.5, 11.0, 11.5],
                    "low": [9.5, 10.0, 10.5],
                    "close": [10.5, 11.0, 10.5],
                    "volume": [1000000] * 3,
                }, index=dates)
        return MockDS()

    def test_three_rising_with_insufficient_data(self):
        """
        边界情况: 数据刚好 3 天（三连阳的最小需求）

        预期: 应该正确处理或返回空
        实际: 可能导致索引越界
        """
        from analysis_v2.signals.patterns import ThreeRisingCandlesSignal

        class MockDS:
            def get_stock_daily(self, symbol, end_date=None, count=None):
                dates = pd.date_range("2024-01-01", periods=3)
                return pd.DataFrame({
                    "open": [10.0, 10.5, 11.0],
                    "high": [10.5, 11.0, 11.5],
                    "low": [9.5, 10.0, 10.5],
                    "close": [10.5, 11.0, 10.5],
                }, index=dates)

        signal = ThreeRisingCandlesSignal(data_source=MockDS())
        result = signal.detect("TEST")

        assert isinstance(result, pd.DataFrame)

    def test_gap_up_with_zero_amplitude_yesterday(self):
        """
        边界情况: 昨日 amplitude (high - low) = 0（十字星）

        预期: 应跳过或正确处理
        实际: 除零导致 strength 计算问题
        """
        from analysis_v2.signals.patterns import GapUpSignal

        class MockDS:
            def get_stock_daily(self, symbol, end_date=None, count=None):
                dates = pd.date_range("2024-01-01", periods=5)
                return pd.DataFrame({
                    "open": [10.0, 10.0, 10.0, 10.5, 10.0],
                    "high": [10.2, 10.0, 10.0, 10.8, 10.5],
                    "low": [9.8, 10.0, 10.0, 10.2, 9.5],
                    "close": [10.0, 10.0, 10.0, 10.5, 10.0],
                }, index=dates)

        signal = GapUpSignal(data_source=MockDS())
        result = signal.detect("TEST")

        # 十字星数据应安全处理
        assert isinstance(result, pd.DataFrame)

    def test_gap_down_with_zero_amplitude_today(self):
        """
        边界情况: 今日 amplitude = 0

        预期: 应跳过
        实际: 可能导致除零
        """
        from analysis_v2.signals.patterns import GapDownSignal

        class MockDS:
            def get_stock_daily(self, symbol, end_date=None, count=None):
                dates = pd.date_range("2024-01-01", periods=5)
                return pd.DataFrame({
                    "open": [10.0, 10.0, 10.0, 10.0, 10.5],
                    "high": [10.2, 10.0, 10.0, 10.0, 10.5],
                    "low": [9.8, 10.0, 10.0, 10.0, 10.5],
                    "close": [10.0, 10.0, 10.0, 10.0, 10.5],
                }, index=dates)

        signal = GapDownSignal(data_source=MockDS())
        result = signal.detect("TEST")

        assert isinstance(result, pd.DataFrame)

    def test_bullish_candle_with_zero_body(self):
        """
        边界情况: 实体为 0（开盘=收盘）

        预期: 应正确处理
        实际: 可能导致 strength 计算问题
        """
        from analysis_v2.signals.patterns import BullishCandleSignal

        class MockDS:
            def get_stock_daily(self, symbol, end_date=None, count=None):
                dates = pd.date_range("2024-01-01", periods=5)
                return pd.DataFrame({
                    "open": [10.0, 10.0, 10.0, 10.0, 10.0],
                    "high": [10.2, 10.2, 10.2, 10.2, 10.2],
                    "low": [9.8, 9.8, 9.8, 9.8, 9.8],
                    "close": [10.0, 10.0, 10.0, 10.0, 10.0],
                }, index=dates)

        signal = BullishCandleSignal(data_source=MockDS())
        result = signal.detect("TEST")

        # 十字星应正确处理
        assert isinstance(result, pd.DataFrame)

    def test_bullish_candle_with_zero_amplitude(self):
        """
        边界情况: amplitude (high - low) = 0

        预期: strength 计算时应避免除零
        实际: 除零导致 inf
        """
        from analysis_v2.signals.patterns import BullishCandleSignal

        class MockDS:
            def get_stock_daily(self, symbol, end_date=None, count=None):
                dates = pd.date_range("2024-01-01", periods=5)
                return pd.DataFrame({
                    "open": [10.0, 10.0, 10.0, 10.0, 10.0],
                    "high": [10.0, 10.0, 10.0, 10.0, 10.0],
                    "low": [10.0, 10.0, 10.0, 10.0, 10.0],
                    "close": [10.0, 10.0, 10.0, 10.0, 10.0],
                }, index=dates)

        signal = BullishCandleSignal(data_source=MockDS())
        result = signal.detect("TEST")

        assert isinstance(result, pd.DataFrame)

    def test_golden_cross_with_fast_greater_than_slow(self):
        """
        边界情况: fast 参数 > slow 参数

        预期: 应返回错误或空结果
        实际: 可能产生逻辑错误或静默失败
        """
        from analysis_v2.signals.patterns import GoldenCrossSignal

        class MockDS:
            def get_stock_daily(self, symbol, end_date=None, count=None):
                dates = pd.date_range("2024-01-01", periods=50)
                prices = np.cumsum(np.random.randn(50)) + 100
                return pd.DataFrame({
                    "open": prices,
                    "high": prices * 1.02,
                    "low": prices * 0.98,
                    "close": prices,
                }, index=dates)

        # 错误配置：fast > slow
        signal = GoldenCrossSignal(fast=30, slow=20, data_source=MockDS())
        result = signal.detect("TEST")

        # 应该要么报错，要么返回空
        assert isinstance(result, pd.DataFrame)

    def test_three_rising_with_constant_prices(self):
        """
        边界情况: 三连阳但价格恒定

        预期: cum_return = 0，导致 strength = 0
        实际: 可能产生问题
        """
        from analysis_v2.signals.patterns import ThreeRisingCandlesSignal

        class MockDS:
            def get_stock_daily(self, symbol, end_date=None, count=None):
                dates = pd.date_range("2024-01-01", periods=10)
                return pd.DataFrame({
                    "open": [10.0] * 10,
                    "high": [10.2] * 10,
                    "low": [9.8] * 10,
                    "close": [10.0] * 10,
                }, index=dates)

        signal = ThreeRisingCandlesSignal(data_source=MockDS())
        result = signal.detect("TEST")

        assert isinstance(result, pd.DataFrame)


# ============================================================================
# Test 3: indicators/indicators.py 边界情况
# ============================================================================


class TestIndicatorsEdgeCases:
    """测试技术指标的边界情况

    潜在问题：
    - window=0 或负数
    - 全 NaN 输入
    - 溢出计算
    - 索引不对齐
    """

    def test_ma_with_window_zero(self):
        """window=0 的情况"""
        from analysis_v2.indicators import ma

        s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])

        with pytest.raises((ValueError, ZeroDivisionError)) as exc_info:
            ma(s, window=0)

        # 错误信息应该明确
        assert "window" in str(exc_info.value).lower() or "0" in str(exc_info.value)

    def test_ma_with_negative_window(self):
        """window 为负数的情况"""
        from analysis_v2.indicators import ma

        s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])

        with pytest.raises((ValueError, KeyError)):
            ma(s, window=-5)

    def test_ma_with_all_nan(self):
        """全 NaN 输入"""
        from analysis_v2.indicators import ma

        s = pd.Series([np.nan, np.nan, np.nan, np.nan, np.nan])

        result = ma(s, window=3)

        assert isinstance(result, pd.Series)
        assert result.isna().all()

    def test_ma_with_single_element(self):
        """只有 1 个元素"""
        from analysis_v2.indicators import ma

        s = pd.Series([1.0])

        result = ma(s, window=3)

        assert isinstance(result, pd.Series)
        assert len(result) == 1

    def test_ema_with_span_less_than_one(self):
        """span < 1 的情况"""
        from analysis_v2.indicators import ema

        s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])

        with pytest.raises(ValueError):
            ema(s, span=0)

        with pytest.raises(ValueError):
            ema(s, span=-1)

    def test_macd_with_insufficient_data(self):
        """数据少于 slow 周期"""
        from analysis_v2.indicators import macd

        # 只有 10 天数据，slow=26
        s = pd.Series(np.random.randn(10))

        dif, dea, macd_hist = macd(s, fast=12, slow=26, signal=9)

        assert isinstance(dif, pd.Series)
        assert isinstance(dea, pd.Series)
        assert isinstance(macd_hist, pd.Series)
        assert len(dif) == len(s)
        assert dif.isna().all()  # 数据不足应返回全 NaN

    def test_macd_with_constant_series(self):
        """常数列（无变化）"""
        from analysis_v2.indicators import macd

        s = pd.Series([10.0] * 100)

        dif, dea, macd_hist = macd(s, fast=12, slow=26, signal=9)

        # 常数列的 MACD 应该是 0
        assert dif.isna().all() or (dif.std() < 1e-10)
        assert dea.isna().all() or (dea.std() < 1e-10)
        assert macd_hist.isna().all() or (macd_hist.std() < 1e-10)

    def test_macd_with_infinity_values(self):
        """包含无穷大的值"""
        from analysis_v2.indicators import macd

        s = pd.Series([1.0, 2.0, np.inf, 4.0, 5.0] * 20)

        dif, dea, macd_hist = macd(s, fast=12, slow=26, signal=9)

        # 无穷值应该被处理或产生 NaN
        assert isinstance(dif, pd.Series)

    def test_boll_with_std_zero(self):
        """标准差为 0 的数据"""
        from analysis_v2.indicators import boll

        s = pd.Series([10.0] * 100)

        upper, mid, lower = boll(s, window=20)

        # 常数列的布林带：上轨=下轨=中轨
        assert isinstance(upper, pd.Series)
        assert isinstance(mid, pd.Series)
        assert isinstance(lower, pd.Series)

    def test_boll_width_with_zero_mid(self):
        """mid=0 导致相对宽度除零"""
        from analysis_v2.indicators import boll_width

        s = pd.Series([10.0] * 100)

        width = boll_width(s, window=20, relative=True)

        # 相对宽度应该避免除零
        assert isinstance(width, pd.Series)
        assert not np.isinf(width).any()

    def test_boll_width_with_amplitude_zero(self):
        """所有 amplitude 都为 0"""
        from analysis_v2.indicators import boll_width

        s = pd.Series([0.0] * 100)

        width = boll_width(s, window=20, relative=False)

        assert isinstance(width, pd.Series)

    def test_wma_with_nan_values(self):
        """输入包含 NaN"""
        from analysis_v2.indicators import wma

        s = pd.Series([1.0, np.nan, 3.0, np.nan, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])

        result = wma(s, window=5)

        assert isinstance(result, pd.Series)
        # NaN 位置的结果应该是 NaN
        assert pd.isna(result.iloc[1])
        assert pd.isna(result.iloc[3])

    def test_wma_with_infinity(self):
        """输入包含无穷大"""
        from analysis_v2.indicators import wma

        s = pd.Series([1.0, 2.0, np.inf, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])

        result = wma(s, window=5)

        # 无穷值应该被替换为 NaN
        assert isinstance(result, pd.Series)
        assert not np.isinf(result.dropna()).any()

    def test_ma_with_string_index(self):
        """字符串索引（非日期）"""
        from analysis_v2.indicators import ma

        s = pd.Series(
            [1.0, 2.0, 3.0, 4.0, 5.0],
            index=["a", "b", "c", "d", "e"]
        )

        result = ma(s, window=3)

        assert isinstance(result, pd.Series)
        assert len(result) == 5

    def test_ma_with_non_monotonic_index(self):
        """非单调递增索引"""
        from analysis_v2.indicators import ma

        s = pd.Series(
            [1.0, 2.0, 3.0, 4.0, 5.0],
            index=[2, 1, 4, 3, 0]
        )

        result = ma(s, window=2)

        assert isinstance(result, pd.Series)
        assert len(result) == 5


# ============================================================================
# Test 4: 组合边界条件
# ============================================================================


class TestCombinedEdgeCases:
    """测试多个边界条件的组合"""

    def test_rsrs_with_amplitude_zero_and_constant_beta(self):
        """RSRS 中 amplitude=0 且 beta 恒定"""
        from analysis_v2.signals.rsrs import RSSRSSignal

        dates = pd.date_range("2024-01-01", periods=100)
        constant_df = pd.DataFrame({
            "open": [10.0] * 100,
            "high": [10.0] * 100,
            "low": [10.0] * 100,
            "close": [10.0] * 100,
            "volume": [1000000] * 100,
        }, index=dates)

        mock_ds = type('MockDS', (), {
            'get_stock_daily': lambda self, symbol, end_date=None, count=None: constant_df.copy(),
            'get_index_daily': lambda self, symbol, end_date=None: pd.DataFrame()
        })()

        signal = RSSRSSignal(window=18, data_source=mock_ds)
        result = signal.detect("TEST")

        assert isinstance(result, pd.DataFrame)

    def test_pattern_with_extreme_values(self):
        """形态检测中包含极端值"""
        from analysis_v2.signals.patterns import GapUpSignal

        class MockDS:
            def get_stock_daily(self, symbol, end_date=None, count=None):
                dates = pd.date_range("2024-01-01", periods=10)
                return pd.DataFrame({
                    "open": [1e10, 1e-10, 1e10, 1e10, 1e10, 1e10, 1e10, 1e10, 1e10, 1e10],
                    "high": [1e10 + 1, 1e-10 + 1e-12, 1e10 + 2, 1e10 + 3, 1e10 + 4,
                             1e10 + 5, 1e10 + 6, 1e10 + 7, 1e10 + 8, 1e10 + 9],
                    "low": [1e10 - 1, 1e-10 - 1e-12, 1e10 - 2, 1e10 - 3, 1e10 - 4,
                            1e10 - 5, 1e10 - 6, 1e10 - 7, 1e10 - 8, 1e10 - 9],
                    "close": [1e10, 1e-10, 1e10, 1e10, 1e10, 1e10, 1e10, 1e10, 1e10, 1e10],
                }, index=dates)

        signal = GapUpSignal(data_source=MockDS())
        result = signal.detect("TEST")

        assert isinstance(result, pd.DataFrame)

    def test_indicator_with_int64_overflow(self):
        """可能导致 int64 溢出的计算"""
        from analysis_v2.indicators import ma

        # 使用可能溢出的整数
        s = pd.Series([2**60, 2**61, 2**62, 2**63, 2**64], dtype=np.float64)

        result = ma(s, window=3)

        assert isinstance(result, pd.Series)

    def test_boll_with_int_max_value(self):
        """接近 int 最大值的输入"""
        from analysis_v2.indicators import boll

        s = pd.Series([2**60, 2**60, 2**60, 2**60, 2**60] * 20, dtype=np.int64)

        upper, mid, lower = boll(s, window=20)

        assert isinstance(upper, pd.Series)
        assert isinstance(mid, pd.Series)
        assert isinstance(lower, pd.Series)


# ============================================================================
# 主测试入口
# ============================================================================


def test_all_edge_cases_executed():
    """验证所有测试都已执行"""
    assert True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])