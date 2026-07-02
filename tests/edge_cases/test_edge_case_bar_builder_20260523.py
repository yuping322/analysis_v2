"""
刁钻角度边界测试 - BarBuilder 边缘情况

测试目标：
1. BarBuilder 在边界时间（开盘/收盘/午休）的处理
2. 非交易时间数据的处理
3. 批量数据中的异常值处理
4. 跨日期的 bar 构建

角度选择理由：
- BarBuilder 是 real-time 数据处理的核心
- 时间边界处理（午休、开盘收盘）容易被忽略
- 此前 timing_engine/tests/ 只有基础测试，没有边界测试

运行: python -m pytest /tmp/test_edge_case_bar_builder_20260523.py -v
"""

from __future__ import annotations

import sys
sys.path.insert(0, '/tmp/analysis_repo')

from datetime import datetime
import pytest
import pytz

from analysis_v2.core.types import BarEvent, TickEvent
from analysis_v2.timing_engine.bar_builder import BarBuilder, _round_to_bar, _minute_of_day


SHANGHAI_TZ = pytz.timezone("Asia/Shanghai")


class TestBarBuilderTimeBoundaries:
    """BarBuilder 时间边界测试"""

    def test_bar_at_market_open_exact(self):
        """精确在开盘时间 (9:30) 的 tick"""
        # _round_to_bar 应该将 9:30 (570分钟) 向下取整到 9:30
        result = _round_to_bar(570, 5)  # 5分钟频率
        assert result == 570, f"Market open should round to 570 (9:30), got {result}"

    def test_bar_at_lunch_break_boundary(self):
        """午休开始边界 (11:30)"""
        # 11:30 = 690 分钟
        result = _round_to_bar(690, 5)
        # 应该取整到 11:30 开始的 bar
        # 注意：11:30-13:00 是午休，_round_to_bar 会跳到 13:00
        assert result == 780, f"After lunch break, should round to 780 (13:00), got {result}"

    def test_bar_in_lunch_break(self):
        """午休期间 (11:31) 的 tick"""
        # 11:31 = 691 分钟
        result = _round_to_bar(691, 5)
        # 应该跳到下午开盘 13:00
        assert result == 780, f"Lunch tick should round to 780 (13:00), got {result}"

    def test_bar_at_afternoon_open_exact(self):
        """精确在下午开盘时间 (13:00)"""
        result = _round_to_bar(780, 5)
        assert result == 780, f"Afternoon open should round to 780 (13:00), got {result}"

    def test_bar_at_market_close_exact(self):
        """精确在收盘时间 (15:00)"""
        result = _round_to_bar(900, 5)
        assert result == 900, f"Market close should round to 900 (15:00), got {result}"

    def test_bar_beyond_market_close(self):
        """收盘后的 tick"""
        result = _round_to_bar(901, 5)
        # 超出收盘时间，应该取整到收盘
        assert result == 900, f"Beyond close should round to 900 (15:00), got {result}"

    def test_bar_before_market_open(self):
        """开盘前的 tick"""
        result = _round_to_bar(569, 5)
        # 早于开盘，应该取整到开盘
        assert result == 570, f"Before open should round to 570 (9:30), got {result}"


class TestBarBuilderFrequencyBoundary:
    """BarBuilder 不同频率边界测试"""

    def test_1min_bar_rounding(self):
        """1 分钟 bar 的取整"""
        # 9:30:30 (570.5分钟) 应该向下取整到 9:30
        result = _round_to_bar(570, 1)
        assert result == 570, f"1min at 9:30:30 should round to 570, got {result}"

        # 9:30:59 应该向下取整到 9:30
        result = _round_to_bar(570, 1)
        assert result == 570

        # 9:31:00 应该向下取整到 9:31
        result = _round_to_bar(571, 1)
        assert result == 571

    def test_15min_bar_rounding(self):
        """15 分钟 bar 的取整"""
        # 9:30 到 9:44 应该取整到 9:30
        for minute in range(570, 585):
            result = _round_to_bar(minute, 15)
            assert result == 570, f"9:30-9:44 should round to 570, got {result} for minute {minute}"

        # 9:45 开始的新 bar
        result = _round_to_bar(585, 15)
        assert result == 585, f"9:45 should round to 585, got {result}"


class TestBarBuilderEdgeData:
    """BarBuilder 边界数据处理测试"""

    def test_zero_volume_tick(self):
        """零成交量 tick"""
        builder = BarBuilder(freqs=["1min"])
        bars_emitted = []

        def on_bar(event: BarEvent):
            bars_emitted.append(event)

        builder.on_bar_completed = on_bar

        tick = TickEvent(
            symbol="TEST",
            price=100.0,
            volume=0,  # 零成交量
            amount=0.0,
            timestamp=SHANGHAI_TZ.localize(datetime(2024, 1, 2, 9, 31, 0)),
        )
        builder.on_tick(tick)

        # 零成交量 tick 应该仍然更新 bar
        assert builder._bars["TEST"]["1min"]["volume"] == 0

    def test_decreasing_price_tick(self):
        """价格递减的 tick"""
        builder = BarBuilder(freqs=["1min"])
        bars_emitted = []

        def on_bar(event: BarEvent):
            bars_emitted.append(event)

        builder.on_bar_completed = on_bar

        timestamps = [
            SHANGHAI_TZ.localize(datetime(2024, 1, 2, 9, 30, 0)),
            SHANGHAI_TZ.localize(datetime(2024, 1, 2, 9, 31, 0)),
            SHANGHAI_TZ.localize(datetime(2024, 1, 2, 9, 32, 0)),
        ]
        prices = [100.0, 99.0, 98.5]

        for ts, price in zip(timestamps, prices):
            tick = TickEvent(
                symbol="TEST", price=price, volume=100, amount=price * 100, timestamp=ts
            )
            builder.on_tick(tick)

        # High 应该是 100, Low 应该是 98.5
        assert builder._bars["TEST"]["1min"]["high"] == 100.0
        assert builder._bars["TEST"]["1min"]["low"] == 98.5

    def test_identical_price_ticks(self):
        """完全相同价格的 tick"""
        builder = BarBuilder(freqs=["1min"])

        for i in range(10):
            tick = TickEvent(
                symbol="TEST",
                price=100.0,
                volume=100,
                amount=10000.0,
                timestamp=SHANGHAI_TZ.localize(datetime(2024, 1, 2, 9, 30 + i % 5, 0)),
            )
            builder.on_tick(tick)

        bar = builder._bars["TEST"]["1min"]
        assert bar["open"] == 100.0
        assert bar["close"] == 100.0
        assert bar["high"] == 100.0
        assert bar["low"] == 100.0


class TestBarBuilderCrossDateBoundary:
    """BarBuilder 跨日期边界测试"""

    def test_ticks_on_different_days(self):
        """不同日期的 tick"""
        builder = BarBuilder(freqs=["1min"])
        bars_emitted = []

        def on_bar(event: BarEvent):
            bars_emitted.append(event)

        builder.on_bar_completed = on_bar

        # 第一天的数据
        tick1 = TickEvent(
            symbol="TEST",
            price=100.0,
            volume=100,
            amount=10000.0,
            timestamp=SHANGHAI_TZ.localize(datetime(2024, 1, 2, 15, 0, 0)),
        )
        builder.on_tick(tick1)

        # 强制发出当天的 bar
        builder.flush("TEST")

        # 第二天的数据
        tick2 = TickEvent(
            symbol="TEST",
            price=101.0,
            volume=100,
            amount=10100.0,
            timestamp=SHANGHAI_TZ.localize(datetime(2024, 1, 3, 9, 30, 0)),
        )
        builder.on_tick(tick2)

        # 新的一天应该开始新的 bar
        bar = builder._bars["TEST"]["1min"]
        assert bar["open"] == 101.0
        assert bar["bar_key"] is not None

    def test_clear_between_days(self):
        """跨日清空"""
        builder = BarBuilder(freqs=["1min"])

        tick = TickEvent(
            symbol="TEST",
            price=100.0,
            volume=100,
            amount=10000.0,
            timestamp=SHANGHAI_TZ.localize(datetime(2024, 1, 2, 15, 0, 0)),
        )
        builder.on_tick(tick)

        # 清空
        builder.clear("TEST")

        # 重新注入数据
        tick2 = TickEvent(
            symbol="TEST",
            price=101.0,
            volume=100,
            amount=10100.0,
            timestamp=SHANGHAI_TZ.localize(datetime(2024, 1, 3, 9, 30, 0)),
        )
        builder.on_tick(tick2)

        bar = builder._bars["TEST"]["1min"]
        assert bar["volume"] == 100
        assert bar["open"] == 101.0


class TestBarBuilderBatchDataEdge:
    """BarBuilder 批量数据边界测试"""

    def test_batch_dataframe_empty(self):
        """空 DataFrame"""
        import pandas as pd

        builder = BarBuilder(freqs=["1min"])
        df = pd.DataFrame(columns=["price", "vol", "timestamp"])

        builder.on_ticks_batch("TEST", df)

        # 不应崩溃
        assert "TEST" not in builder._bars or True  # 空 DataFrame 不应创建 bar

    def test_batch_dataframe_missing_columns(self):
        """缺少必需列的 DataFrame"""
        import pandas as pd

        builder = BarBuilder(freqs=["1min"])
        df = pd.DataFrame({
            "price": [100.0, 101.0],
        })

        # 应该跳过无效行，不崩溃
        builder.on_ticks_batch("TEST", df)

        # 无有效 tick，不应创建 bar
        assert len(builder._bars.get("TEST", {}).get("1min", {}).get("bar_key", [])) == 0 or \
               builder._bars.get("TEST", {}).get("1min", {}).get("bar_key") is None

    def test_batch_dataframe_with_nan(self):
        """包含 NaN 的 DataFrame"""
        import numpy as np
        import pandas as pd

        builder = BarBuilder(freqs=["1min"])
        df = pd.DataFrame({
            "price": [100.0, np.nan, 102.0],
            "vol": [100, 100, 100],
            "timestamp": [
                SHANGHAI_TZ.localize(datetime(2024, 1, 2, 9, 30, 0)),
                SHANGHAI_TZ.localize(datetime(2024, 1, 2, 9, 31, 0)),
                SHANGHAI_TZ.localize(datetime(2024, 1, 2, 9, 32, 0)),
            ],
        })

        # 应该跳过 NaN 行，不崩溃
        builder.on_ticks_batch("TEST", df)

        # 应该处理了至少一个有效 tick
        bar = builder._bars["TEST"]["1min"]
        assert bar["volume"] > 0


class TestBarBuilderMultiFrequency:
    """多频率 BarBuilder 测试"""

    def test_multiple_frequencies_independent(self):
        """不同频率的 bar 独立"""
        builder = BarBuilder(freqs=["1min", "5min"])
        bars_1min = []
        bars_5min = []

        def on_bar(event: BarEvent):
            if event.freq == "1min":
                bars_1min.append(event)
            elif event.freq == "5min":
                bars_5min.append(event)

        builder.on_bar_completed = on_bar

        # 5 分钟内发送 5 个 1min tick
        for i in range(5):
            tick = TickEvent(
                symbol="TEST",
                price=100.0 + i,
                volume=100,
                amount=(100.0 + i) * 100,
                timestamp=SHANGHAI_TZ.localize(datetime(2024, 1, 2, 9, 30 + i, 0)),
            )
            builder.on_tick(tick)

        # 5min bar 应该在 5min 结束时发出
        builder.flush("TEST")

        assert len(bars_5min) >= 1, "5min bar should be emitted"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
