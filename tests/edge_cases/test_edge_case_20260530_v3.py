"""
刁钻角度边界条件测试用例 - 第三批次

从非常规角度寻找代码中的 bug 和边界条件漏洞。
本测试文件刻意制造边界条件，目标是"让代码失败"而非"证明代码正确"。

测试角度（第三批）：
1. Signals 模块 - SignalBase/SignalDetector 边界条件
2. SAR 指标的边界条件（停牌、极端价格）
3. CCI 指标的除零场景（标准差为0）
4. ATR 指标的特殊场景

覆盖的已有测试：indicators 和 signals 的交叉场景测试
"""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

# ─────────────────────────────────────────────────────────────────────────────
# 辅助函数：创建测试数据
# ─────────────────────────────────────────────────────────────────────────────


def _make_ohlcv(
    n: int,
    start_price: float = 100.0,
    volatility: float = 0.02,
    seed: int = 42,
) -> pd.DataFrame:
    """创建标准 OHLCV DataFrame 用于测试。"""
    np.random.seed(seed)
    dates = pd.date_range("2025-01-01", periods=n, freq="D")
    returns = np.random.normal(0, volatility, n)
    close = pd.Series(start_price * (1 + returns).cumprod(), index=dates)
    high = close * (1 + np.abs(np.random.normal(0, 0.01, n)))
    low = close * (1 - np.abs(np.random.normal(0, 0.01, n)))
    open_ = close * (1 + np.random.normal(0, 0.005, n))
    volume = np.abs(np.random.normal(1_000_000, 100_000, n))
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=dates,
    )


def _create_mock_data_source(df: pd.DataFrame) -> MagicMock:
    """创建模拟数据源。"""
    mock_ds = MagicMock()
    mock_ds.get_stock_daily.return_value = df
    return mock_ds


# ─────────────────────────────────────────────────────────────────────────────
# 测试角度1: SignalBase 和 SignalDetector 边界条件
# ─────────────────────────────────────────────────────────────────────────────


class TestSignalDetectorEdgeCases:
    """测试 SignalDetector 在边界条件下的行为。"""

    def test_detector_empty_registry(self):
        """测试空注册表的行为。"""
        from analysis_v2.signals.base import SignalDetector

        detector = SignalDetector()

        # 应该能创建空注册表
        assert len(detector.list_signals()) == 0

        # detect 一个不存在的信号应抛出 ValueError
        with pytest.raises(ValueError, match="Unknown signal"):
            detector.detect("nonexistent_signal", "000001.SZ")

    def test_detector_detect_all_with_single_signal(self):
        """测试只有一个信号时的 detect_all 行为。"""
        from analysis_v2.signals.base import SignalBase, SignalDetector

        class DummySignal(SignalBase):
            name = "dummy"

            def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
                return pd.DataFrame()

        detector = SignalDetector()
        detector.register(DummySignal())

        # 应该正常工作
        result = detector.detect_all("000001.SZ")
        assert isinstance(result, pd.DataFrame)

    def test_detector_unregister_nonexistent(self):
        """测试取消注册不存在的信号。"""
        from analysis_v2.signals.base import SignalDetector

        detector = SignalDetector()

        # 应该不抛异常
        result = detector.unregister("nonexistent")
        assert result is None

    def test_signal_registry_get_nonexistent(self):
        """测试从注册表获取不存在的信号。"""
        from analysis_v2.signals.base import SignalRegistry

        # 应该抛出 KeyError
        with pytest.raises(KeyError, match="not registered"):
            SignalRegistry.get("totally_fake_signal_12345")

    def test_signal_registry_multiple_tags(self):
        """测试按多个标签查询注册表。"""
        from analysis_v2.signals.base import SignalBase, SignalRegistry

        # 创建带有特定标签的测试信号
        class TaggedSignal(SignalBase):
            name = "tagged_test_signal"
            tags = ["test", "demo"]

            def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
                return pd.DataFrame()

        # 清理测试信号（如果存在）
        if "tagged_test_signal" in SignalRegistry._registry:
            del SignalRegistry._registry["tagged_test_signal"]

        # 重新注册
        SignalRegistry.register(TaggedSignal)

        try:
            # 查询单个标签
            single = SignalRegistry.list_by_tags("test")
            assert "tagged_test_signal" in single

            # 查询多个标签（应同时满足）
            multi = SignalRegistry.list_by_tags("test", "demo")
            assert "tagged_test_signal" in multi

            # 查询不匹配的标签应返回空
            no_match = SignalRegistry.list_by_tags("nonexistent")
            assert "tagged_test_signal" not in no_match
        finally:
            # 清理
            if "tagged_test_signal" in SignalRegistry._registry:
                del SignalRegistry._registry["tagged_test_signal"]


# ─────────────────────────────────────────────────────────────────────────────
# 测试角度2: SAR 指标的边界条件
# ─────────────────────────────────────────────────────────────────────────────


class TestSAREdgeCases:
    """测试 SAR（抛物线转向指标）在边界条件下的行为。"""

    def test_sar_empty_input(self):
        """测试空输入。"""
        from analysis_v2.indicators import sar

        empty_series = pd.Series([], dtype=float)
        result = sar(empty_series, empty_series)

        assert result.empty, "空输入应返回空 Series"

    def test_sar_single_bar(self):
        """测试只有1根K线的情况。"""
        from analysis_v2.indicators import sar

        dates = pd.date_range("2025-01-01", periods=1, freq="D")
        high = pd.Series([100.0], index=dates)
        low = pd.Series([99.0], index=dates)

        result = sar(high, low)

        assert len(result) == 1, "单根K线应返回1个值"
        assert result.iloc[0] == 99.0, "SAR 初值应为最低价"

    def test_sar_constant_price(self):
        """测试价格恒定（high == low == close）的情况。"""
        from analysis_v2.indicators import sar

        dates = pd.date_range("2025-01-01", periods=20, freq="D")
        price = 100.0
        high = pd.Series([price] * 20, index=dates)
        low = pd.Series([price] * 20, index=dates)

        result = sar(high, low)

        # 价格恒定时，SAR 应该稳定在一个值附近
        # 不会出现 inf 或崩溃
        assert not np.isinf(result.dropna()).any(), "恒定价格 SAR 不应产生 inf"
        assert result.notna().any(), "应至少有部分有效值"

    def test_sar_malicious_acceleration_factor(self):
        """测试极端加速因子（af_max 极小/极大）。"""
        from analysis_v2.indicators import sar

        dates = pd.date_range("2025-01-01", periods=30, freq="D")
        np.random.seed(42)
        high = pd.Series([100 + abs(np.random.normal(0, 2)) for _ in range(30)], index=dates)
        low = pd.Series([100 - abs(np.random.normal(0, 2)) for _ in range(30)], index=dates)

        # 极小的 af_max
        result_small = sar(high, low, af_max=0.01)
        assert len(result_small) == 30, "极小 af_max 应正常返回"

        # 极大的 af_max
        result_large = sar(high, low, af_max=10.0)
        assert len(result_large) == 30, "极大 af_max 应正常返回"

        # 负的 af_max（应该被接受或报错）
        try:
            result_neg = sar(high, low, af_max=-0.1)
            # 如果没报错，应该返回合理结果
            assert len(result_neg) == 30
        except (ValueError, RuntimeError):
            pass  # 负值被拒绝也是合理的

    def test_sar_all_up_trend_then_reverse(self):
        """测试连续上涨后突然下跌的极端情况。"""
        from analysis_v2.indicators import sar

        dates = pd.date_range("2025-01-01", periods=40, freq="D")
        # 前30天持续上涨
        high = pd.Series([100 + i * 0.5 for i in range(30)] + [115] * 10, index=dates)
        low = pd.Series([99 + i * 0.5 for i in range(30)] + [114] * 10, index=dates)

        result = sar(high, low)

        # 应该正常计算
        assert len(result) == 40, "应返回40个值"
        assert not np.isinf(result.dropna()).any(), "不应产生 inf"

    def test_sar_with_nan_in_high_low(self):
        """测试输入含 NaN 的情况。"""
        from analysis_v2.indicators import sar

        dates = pd.date_range("2025-01-01", periods=10, freq="D")
        high = pd.Series([100.0, np.nan, 102.0, 103.0, 104.0, 105.0, 106.0, 107.0, 108.0, 109.0], index=dates)
        low = pd.Series([99.0, np.nan, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0, 107.0, 108.0], index=dates)

        result = sar(high, low)

        # ffill 应该处理 NaN
        assert len(result) == 10, "应返回10个值"


# ─────────────────────────────────────────────────────────────────────────────
# 测试角度3: CCI 指标的除零场景
# ─────────────────────────────────────────────────────────────────────────────


class TestCCIEdgeCases:
    """测试 CCI（顺势指标）在边界条件下的行为。"""

    def test_cci_empty_input(self):
        """测试空输入。"""
        from analysis_v2.indicators import cci

        empty_series = pd.Series([], dtype=float)
        result = cci(empty_series, empty_series, empty_series)

        assert result.empty, "空输入应返回空 Series"

    def test_cci_constant_price_high_equals_low(self):
        """
        测试 CCI 在 high == low == close 时的行为。

        边界条件：TP = H = L = C，MD（平均偏差）可能为0
        预期行为：CCI 应返回 NaN，而非 inf
        """
        from analysis_v2.indicators import cci

        dates = pd.date_range("2025-01-01", periods=30, freq="D")
        price = 100.0
        high = pd.Series([price] * 30, index=dates)
        low = pd.Series([price] * 30, index=dates)
        close = pd.Series([price] * 30, index=dates)

        result = cci(high, low, close, window=14)

        # 恒定价格时 CCI 应返回 NaN（分母为0）
        # 不应产生 inf
        assert not np.isinf(result.dropna()).any(), "CCI 在价格恒定时不应产生 inf"

    def test_cci_very_small_std_dev(self):
        """测试 CCI 在极小标准差时的行为。"""
        from analysis_v2.indicators import cci

        dates = pd.date_range("2025-01-01", periods=30, freq="D")
        # 价格几乎恒定，只有微小波动
        base = 100.0
        high = pd.Series([base + 1e-10 for _ in range(30)], index=dates)
        low = pd.Series([base - 1e-10 for _ in range(30)], index=dates)
        close = pd.Series([base + 1e-11 * i for i in range(30)], index=dates)

        result = cci(high, low, close, window=14)

        # 应该返回合理值或 NaN
        assert len(result) == 30, "应返回30个值"
        assert not np.isinf(result.dropna()).any(), "CCI 不应产生 inf"

    def test_cci_mixed_nan_values(self):
        """测试 CCI 在含 NaN 的混合数据中的行为。"""
        from analysis_v2.indicators import cci

        dates = pd.date_range("2025-01-01", periods=20, freq="D")
        high = pd.Series([100.0, 101.0, np.nan, 103.0, 104.0, 105.0, 106.0, 107.0, 108.0, 109.0,
                         110.0, 111.0, 112.0, 113.0, 114.0, 115.0, 116.0, 117.0, 118.0, 119.0],
                        index=dates)
        low = pd.Series([99.0, 100.0, np.nan, 102.0, 103.0, 104.0, 105.0, 106.0, 107.0, 108.0,
                        109.0, 110.0, 111.0, 112.0, 113.0, 114.0, 115.0, 116.0, 117.0, 118.0],
                       index=dates)
        close = pd.Series([99.5, 100.5, np.nan, 102.5, 103.5, 104.5, 105.5, 106.5, 107.5, 108.5,
                          109.5, 110.5, 111.5, 112.5, 113.5, 114.5, 115.5, 116.5, 117.5, 118.5],
                         index=dates)

        result = cci(high, low, close, window=14)

        # 应该处理 NaN 并返回结果
        assert len(result) == 20, "应返回20个值"


# ─────────────────────────────────────────────────────────────────────────────
# 测试角度4: ATR 指标的特殊场景
# ─────────────────────────────────────────────────────────────────────────────


class TestATREdgeCases:
    """测试 ATR（平均真实波幅）在边界条件下的行为。"""

    def test_atr_empty_input(self):
        """测试空输入。"""
        from analysis_v2.indicators import atr

        empty_series = pd.Series([], dtype=float)
        result = atr(empty_series, empty_series, empty_series)

        assert result.empty, "空输入应返回空 Series"

    def test_atr_constant_price(self):
        """测试价格恒定（波动为0）的情况。"""
        from analysis_v2.indicators import atr

        dates = pd.date_range("2025-01-01", periods=30, freq="D")
        price = 100.0
        high = pd.Series([price] * 30, index=dates)
        low = pd.Series([price] * 30, index=dates)
        close = pd.Series([price] * 30, index=dates)

        result = atr(high, low, close, window=14)

        # 价格恒定时 TR 应为 0，ATR 也应为 0
        # 前13个应该是 NaN（窗口不足）
        assert result.iloc[:13].isna().all(), "前13个应为 NaN（窗口14）"
        # 后续应该是 0
        valid = result.iloc[14:].dropna()
        assert (valid == 0).all() or valid.isna().all(), (
            "恒定价格 ATR 应为 0 或 NaN"
        )

    def test_atr_first_bar_nan_handling(self):
        """测试 ATR 第一根K线的 NaN 处理（需要前一日收盘价）。"""
        from analysis_v2.indicators import atr

        dates = pd.date_range("2025-01-01", periods=10, freq="D")
        # 正常数据
        high = pd.Series([100.0 + i for i in range(10)], index=dates)
        low = pd.Series([99.0 + i for i in range(10)], index=dates)
        close = pd.Series([99.5 + i for i in range(10)], index=dates)

        result = atr(high, low, close, window=5)

        # 第一根K线没有前一日收盘，TR2/TR3 会是 NaN
        # 结果中应该反映这一点
        assert result.iloc[0].isna(), "第一根K线 ATR 应为 NaN"

    def test_atr_with_gaps(self):
        """测试带跳空的数据。"""
        from analysis_v2.indicators import atr

        dates = pd.date_range("2025-01-01", periods=10, freq="D")
        # 第5天跳空高开
        high = pd.Series([100, 101, 102, 103, 110, 111, 112, 113, 114, 115], index=dates)
        low = pd.Series([99, 100, 101, 102, 109, 110, 111, 112, 113, 114], index=dates)
        close = pd.Series([100, 101, 102, 103, 110, 111, 112, 113, 114, 115], index=dates)

        result = atr(high, low, close, window=5)

        # 跳空会导致 TR 较大
        assert len(result) == 10, "应返回10个值"
        assert not np.isinf(result.dropna()).any(), "跳空数据 ATR 不应产生 inf"


# ─────────────────────────────────────────────────────────────────────────────
# 测试角度5: Signals 模块的交叉场景测试
# ─────────────────────────────────────────────────────────────────────────────


class TestSignalCrossScenarioEdgeCases:
    """测试信号模块在交叉场景下的边界条件。"""

    def test_macross_signal_with_insufficient_data(self):
        """测试数据不足时的均线交叉信号。"""
        from analysis_v2.signals.cross import MACrossSignal

        # 创建不足的数据
        dates = pd.date_range("2025-01-01", periods=5, freq="D")
        df = pd.DataFrame(
            {"close": [100, 101, 102, 103, 104]},
            index=dates,
        )

        mock_ds = _create_mock_data_source(df)
        signal = MACrossSignal(fast=5, slow=20, data_source=mock_ds)

        result = signal.detect("000001.SZ")

        # 数据不足应返回空 DataFrame
        assert result.empty, "数据不足时应返回空 DataFrame"

    def test_rsi_signal_with_constant_price(self):
        """测试价格恒定时的 RSI 信号。"""
        from analysis_v2.signals.cross import RSISignal

        dates = pd.date_range("2025-01-01", periods=30, freq="D")
        df = pd.DataFrame(
            {"close": [100.0] * 30},
            index=dates,
        )

        mock_ds = _create_mock_data_source(df)
        signal = RSISignal(window=14, overbought=70, oversold=30, data_source=mock_ds)

        result = signal.detect("000001.SZ")

        # 价格恒定时不应产生 inf 或崩溃
        assert isinstance(result, pd.DataFrame), "应返回 DataFrame"

    def test_divergence_signal_with_insufficient_extrema(self):
        """测试背离信号在极值点不足时的行为。"""
        from analysis_v2.signals.divergence import RSIDivergenceSignal

        dates = pd.date_range("2025-01-01", periods=10, freq="D")
        # 只有少量数据，局部极值点可能不足
        df = pd.DataFrame(
            {"close": [100, 101, 102, 103, 104, 105, 106, 107, 108, 109]},
            index=dates,
        )

        mock_ds = _create_mock_data_source(df)
        signal = RSIDivergenceSignal(window=14, lookback=10, data_source=mock_ds)

        result = signal.detect("000001.SZ")

        # 应该正常返回空 DataFrame
        assert isinstance(result, pd.DataFrame), "应返回 DataFrame"

    def test_signal_with_nan_in_data(self):
        """测试数据含 NaN 时的信号检测。"""
        from analysis_v2.signals.cross import EMACrossSignal

        dates = pd.date_range("2025-01-01", periods=30, freq="D")
        close_vals = [100.0 + i for i in range(10)] + [np.nan] * 5 + [110.0 + i for i in range(15)]
        df = pd.DataFrame(
            {"close": close_vals},
            index=dates,
        )

        mock_ds = _create_mock_data_source(df)
        signal = EMACrossSignal(fast=12, slow=26, data_source=mock_ds)

        result = signal.detect("000001.SZ")

        # 应该处理 NaN 并返回结果
        assert isinstance(result, pd.DataFrame), "应返回 DataFrame"


# ─────────────────────────────────────────────────────────────────────────────
# 测试角度6: 指标计算器的综合边界场景
# ─────────────────────────────────────────────────────────────────────────────


class TestIndicatorCalculatorComprehensive:
    """测试指标计算器在综合边界场景下的行为。"""

    def test_all_indicators_with_same_constant_price(self):
        """测试所有主要指标在价格恒定时的表现。"""
        from analysis_v2.indicators import (
            atr,
            boll,
            cci,
            macd,
            rsi,
            sar,
            volatility,
        )

        dates = pd.date_range("2025-01-01", periods=50, freq="D")
        price = 100.0
        close = pd.Series([price] * 50, index=dates)
        high = pd.Series([price] * 50, index=dates)
        low = pd.Series([price] * 50, index=dates)

        # RSI - 价格恒定
        rsi_result = rsi(close, window=14)
        assert not np.isinf(rsi_result.dropna()).any(), "RSI 不应产生 inf"

        # MACD - 价格恒定
        dif, dea, hist = macd(close)
        assert not np.isinf(dif.dropna()).any(), "MACD 不应产生 inf"

        # Bollinger - 价格恒定
        upper, mid, lower = boll(close, window=20)
        assert not np.isinf(mid.dropna()).any(), "布林带中轨不应产生 inf"

        # CCI - 价格恒定
        cci_result = cci(high, low, close, window=14)
        assert not np.isinf(cci_result.dropna()).any(), "CCI 不应产生 inf"

        # SAR - 价格恒定
        sar_result = sar(high, low)
        assert not np.isinf(sar_result.dropna()).any(), "SAR 不应产生 inf"

        # ATR - 价格恒定
        atr_result = atr(high, low, close, window=14)
        assert not np.isinf(atr_result.dropna()).any(), "ATR 不应产生 inf"

        # Volatility - 价格恒定
        vol_result = volatility(close, window=20)
        assert not np.isinf(vol_result.dropna()).any(), "波动率不应产生 inf"
        # 价格恒定波动率应为0
        assert vol_result.iloc[-1] == 0.0, "恒定价格波动率应为0"

    def test_all_indicators_with_extreme_values(self):
        """测试所有主要指标在极端值时的表现。"""
        from analysis_v2.indicators import (
            atr,
            boll,
            macd,
            rsi,
        )

        dates = pd.date_range("2025-01-01", periods=30, freq="D")
        # 极端价格（接近 float 溢出边界）
        extreme = 1e150
        close = pd.Series([extreme] * 30, index=dates)
        high = pd.Series([extreme * 1.01] * 30, index=dates)
        low = pd.Series([extreme * 0.99] * 30, index=dates)

        try:
            # RSI
            rsi_result = rsi(close, window=14)
            assert len(rsi_result) == 30

            # MACD
            dif, dea, hist = macd(close)
            assert len(dif) == 30

            # Bollinger
            upper, mid, lower = boll(close, window=20)
            assert len(mid) == 30

            # ATR
            atr_result = atr(high, low, close, window=14)
            assert len(atr_result) == 30
        except (OverflowError, FloatingPointError) as e:
            pytest.skip(f"极端值导致数值溢出（预期行为）: {e}")

    def test_all_indicators_with_nan_at_boundaries(self):
        """测试所有主要指标在边界 NaN 时的表现。"""
        from analysis_v2.indicators import (
            boll,
            macd,
            rsi,
            vwma,
        )

        dates = pd.date_range("2025-01-01", periods=20, freq="D")
        # 开头和结尾都是 NaN
        close_vals = [np.nan, np.nan, np.nan, 103, 104, 105, 106, 107, 108, 109,
                     110, 111, 112, 113, 114, np.nan, np.nan, np.nan, np.nan, np.nan]
        close = pd.Series(close_vals, index=dates)
        volume = pd.Series([1000.0] * 20, index=dates)

        # RSI
        rsi_result = rsi(close, window=5)
        assert len(rsi_result) == 20, "RSI 应返回20个值"

        # MACD
        dif, dea, hist = macd(close)
        assert len(dif) == 20, "MACD 应返回20个值"

        # Bollinger
        upper, mid, lower = boll(close, window=5)
        assert len(mid) == 20, "Bollinger 应返回20个值"

        # VWMA
        vwma_result = vwma(close, volume, window=5)
        assert len(vwma_result) == 20, "VWMA 应返回20个值"


# ─────────────────────────────────────────────────────────────────────────────
# 运行所有测试的便捷方法
# ─────────────────────────────────────────────────────────────────────────────


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
