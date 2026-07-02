"""
刁钻角度边界测试 - SignalAccumulator 边缘情况

测试目标：
1. 信号衰减和过期逻辑的边缘情况
2. 多信号同名的刷新行为
3. 并发访问和线程安全边界
4. 空数据和边界条件处理

角度选择理由：
- SignalAccumulator 是 timing_engine 的核心组件
- 此前没有任何测试覆盖此模块
- 信号衰减和过期逻辑容易出现 off-by-one 错误
- 线程锁的使用需要边界测试

运行: python -m pytest /tmp/test_edge_case_signal_accumulator_20260523.py -v
"""

from __future__ import annotations

import threading
import time
from datetime import date

import pytest

# 直接从源代码导入测试目标
import sys
sys.path.insert(0, '/tmp/analysis_repo')

from analysis_v2.core.types import SignalResult
from analysis_v2.timing_engine.signal_accumulator import SignalAccumulator


class TestSignalAccumulatorDecayEdgeCases:
    """SignalAccumulator 衰减和过期逻辑测试"""

    def test_signal_expires_at_window_boundary(self):
        """信号在 age >= window 时应该被移除（不返回）"""
        acc = SignalAccumulator(window=3, decay=0.5, expire_strength=0.01)

        sig = SignalResult(
            symbol="TEST",
            signal_name="RSRS",
            signal_type="timing",
            direction="buy",
            strength=0.8,
            date=date(2024, 1, 1),
        )

        result = acc.feed("TEST", [sig])
        assert len(result) == 1
        assert result[0].metadata["age"] == 0

        result = acc.feed("TEST", [])
        assert len(result) == 1
        assert result[0].metadata["age"] == 1
        assert abs(result[0].strength - 0.4) < 1e-6

        result = acc.feed("TEST", [])
        assert len(result) == 1
        assert result[0].metadata["age"] == 2
        assert abs(result[0].strength - 0.2) < 1e-6

        result = acc.feed("TEST", [])
        assert len(result) == 0, (
            "Signal should expire when age >= window. "
            "This suggests an off-by-one bug in expiration logic."
        )

    def test_signal_refresh_resets_age_correctly(self):
        """同类型信号刷新时应重置 age=0 并更新 strength"""
        acc = SignalAccumulator(window=5, decay=0.5, expire_strength=0.01)

        sig1 = SignalResult(
            symbol="TEST", signal_name="RSRS", signal_type="timing",
            direction="buy", strength=0.8, date=date(2024, 1, 1),
        )
        acc.feed("TEST", [sig1])

        for _ in range(3):
            acc.feed("TEST", [])
            time.sleep(0.001)

        sig2 = SignalResult(
            symbol="TEST", signal_name="RSRS", signal_type="timing",
            direction="buy", strength=0.6, date=date(2024, 1, 4),
        )
        result = acc.feed("TEST", [sig2])

        assert len(result) == 1
        assert result[0].metadata["age"] == 0
        assert abs(result[0].strength - 0.6) < 1e-6

    def test_decimal_decay_precision_loss(self):
        """连续衰减 100 次后精度损失是否可控"""
        acc = SignalAccumulator(window=200, decay=0.99, expire_strength=1e-20)

        sig = SignalResult(
            symbol="TEST", signal_name="RSRS", signal_type="timing",
            direction="buy", strength=1.0, date=date(2024, 1, 1),
        )
        acc.feed("TEST", [sig])

        for _ in range(100):
            acc.feed("TEST", [])
            time.sleep(0.001)

        result = acc.feed("TEST", [])
        if len(result) > 0:
            expected = 1.0 * (0.99 ** 100)
            actual = result[0].strength
            assert abs(actual - expected) / expected < 0.01

    def test_expire_strength_threshold_exact_match(self):
        """当 decayed strength == expire_strength 时的边界行为"""
        acc = SignalAccumulator(window=10, decay=0.5, expire_strength=0.1)

        sig = SignalResult(
            symbol="TEST", signal_name="RSRS", signal_type="timing",
            direction="buy", strength=0.2, date=date(2024, 1, 1),
        )
        acc.feed("TEST", [sig])

        result = acc.feed("TEST", [])
        assert len(result) == 1


class TestSignalAccumulatorConcurrency:
    """SignalAccumulator 线程安全边界测试"""

    def test_concurrent_feed_from_multiple_threads(self):
        """多线程同时 feed 不应导致数据竞争"""
        acc = SignalAccumulator(window=100, decay=0.5, expire_strength=0.01)

        errors = []

        def feed_worker(worker_id: int):
            try:
                for i in range(50):
                    sig = SignalResult(
                        symbol=f"SYM{worker_id}", signal_name="RSRS", signal_type="timing",
                        direction="buy", strength=0.8, date=date(2024, 1, 1),
                    )
                    acc.feed(f"SYM{worker_id}", [sig])
                    time.sleep(0.001)
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=feed_worker, args=(i,)) for i in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0, f"Data race detected: {errors}"
        assert acc.size == 5

    def test_concurrent_clear_and_feed(self):
        """同时 clear 和 feed 不应崩溃"""
        acc = SignalAccumulator(window=10, decay=0.5, expire_strength=0.01)

        sig = SignalResult(
            symbol="TEST", signal_name="RSRS", signal_type="timing",
            direction="buy", strength=0.8, date=date(2024, 1, 1),
        )
        acc.feed("TEST", [sig])

        errors = []

        def feed_worker():
            try:
                for _ in range(100):
                    acc.feed("TEST", [sig])
                    time.sleep(0.001)
            except Exception as e:
                errors.append(e)

        def clear_worker():
            try:
                for _ in range(50):
                    acc.clear("TEST")
                    time.sleep(0.002)
            except Exception as e:
                errors.append(e)

        t1 = threading.Thread(target=feed_worker)
        t2 = threading.Thread(target=clear_worker)

        t1.start()
        t2.start()
        t1.join()
        t2.join()

        assert len(errors) == 0, f"Crash detected: {errors}"


class TestSignalAccumulatorEdgeData:
    """SignalAccumulator 边界数据处理测试"""

    def test_feed_with_empty_signal_list(self):
        """空信号列表不应改变已有状态"""
        acc = SignalAccumulator(window=5, decay=0.5, expire_strength=0.01)

        sig = SignalResult(
            symbol="TEST", signal_name="RSRS", signal_type="timing",
            direction="buy", strength=0.8, date=date(2024, 1, 1),
        )
        acc.feed("TEST", [sig])

        result = acc.feed("TEST", [])
        assert len(result) == 1
        assert acc.size == 1

    def test_feed_same_signal_multiple_times(self):
        """连续多次 feed 相同信号"""
        acc = SignalAccumulator(window=5, decay=0.5, expire_strength=0.01)

        for i in range(10):
            sig = SignalResult(
                symbol="TEST", signal_name="RSRS", signal_type="timing",
                direction="buy", strength=0.8, date=date(2024, 1, 1),
            )
            acc.feed("TEST", [sig])

        assert acc.size == 1

    def test_different_direction_signals_coexist(self):
        """不同方向的信号应该共存"""
        acc = SignalAccumulator(window=5, decay=0.5, expire_strength=0.01)

        buy_sig = SignalResult(
            symbol="TEST", signal_name="RSRS", signal_type="timing",
            direction="buy", strength=0.8, date=date(2024, 1, 1),
        )
        sell_sig = SignalResult(
            symbol="TEST", signal_name="RSRS", signal_type="timing",
            direction="sell", strength=0.7, date=date(2024, 1, 1),
        )

        acc.feed("TEST", [buy_sig, sell_sig])
        result = acc.feed("TEST", [])

        assert len(result) == 2


class TestSignalAccumulatorStress:
    """大批量信号快速过期压力测试"""

    def test_rapid_signal_creation_and_expiry(self):
        """大量信号快速创建和过期"""
        acc = SignalAccumulator(window=1, decay=0.9, expire_strength=0.01)

        for i in range(100):
            sig = SignalResult(
                symbol=f"SYM{i % 10}", signal_name="RSRS", signal_type="timing",
                direction="buy", strength=0.8, date=date(2024, 1, 1),
            )
            acc.feed(f"SYM{i % 10}", [sig])
            acc.feed(f"SYM{i % 10}", [])

        assert acc.size == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
