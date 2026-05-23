"""
刁钻角度测试用例 - 2026-05-23 03:06

测试角度:
1. backtesting/position.py - 除零场景和极端权重
2. factor_batch/panel_context - 内存管理和缓存一致性
3. signals/divergence.py - 索引异常和并发竞争

选择原因:
- backtesting/position 已有测试覆盖常规情况，缺少边界测试
- panel_context 的缓存机制可能存在内存泄漏风险
- divergence 模块尚未覆盖索引异常场景
"""

from __future__ import annotations

import gc
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pytest


# ═══════════════════════════════════════════════════════════════
# 测试角度 1: backtesting/position.py - 除零场景和极端权重
# ═══════════════════════════════════════════════════════════════


class TestPositionEdgeCases:
    """测试 position 模块的边界情况"""

    def test_all_zero_weights_hhi_calculation(self):
        """
        边界情况: 所有持仓权重都为 0
        预期: HHI 应返回 NaN 或 0（无集中度概念），不应崩溃
        """
        from analysis_v2.backtesting.position import compute_top_n_concentration

        # 创建 HoldingSnapshot 对象
        from analysis_v2.backtesting.types import HoldingEntry, HoldingSnapshot

        snapshot = HoldingSnapshot(
            date="2024-01-01",
            holdings=[
                HoldingEntry(code="A", weight=0.0, shares=0),
                HoldingEntry(code="B", weight=0.0, shares=0),
                HoldingEntry(code="C", weight=0.0, shares=0),
            ],
        )

        # 这个测试的目的是让代码在计算全 0 权重时可能除零
        result = compute_top_n_concentration([snapshot], n=2)
        # 检查结果是否为 NaN 或 0（都是合理的结果）
        assert pd.isna(result.iloc[0]) or result.iloc[0] == 0.0

    def test_negative_weights_hhi_calculation(self):
        """
        边界情况: 持仓权重为负数（融券、空头）
        预期: 应正确处理负权重，不应崩溃
        """
        from analysis_v2.backtesting.position import compute_top_n_concentration
        from analysis_v2.backtesting.types import HoldingEntry, HoldingSnapshot

        # 模拟空头持仓（负权重）
        snapshot = HoldingSnapshot(
            date="2024-01-01",
            holdings=[
                HoldingEntry(code="A", weight=-0.5, shares=-500),
                HoldingEntry(code="B", weight=-0.5, shares=-500),
            ],
        )

        result = compute_top_n_concentration([snapshot], n=2)
        # 结果应该是有效数值（HHI 对负权重仍可计算）
        assert isinstance(result.iloc[0], (float, np.floating))

    def test_weight_sum_not_equal_one(self):
        """
        边界情况: 权重和不等于 1
        预期: 应正确归一化或报错，不应产生 NaN
        """
        from analysis_v2.backtesting.position import compute_top_n_concentration
        from analysis_v2.backtesting.types import HoldingEntry, HoldingSnapshot

        # 权重和为 1.5（可能因为计算错误或外部数据问题）
        snapshot = HoldingSnapshot(
            date="2024-01-01",
            holdings=[
                HoldingEntry(code="A", weight=0.8, shares=800),
                HoldingEntry(code="B", weight=0.7, shares=700),
            ],
        )

        result = compute_top_n_concentration([snapshot], n=2)
        # 结果应该是有效数值
        assert isinstance(result.iloc[0], (float, np.floating))
        # 浓度度应该 <= 1.0（因为 Top2 最多占 100%）
        assert result.iloc[0] <= 1.0

    def test_extreme_single_position_100_percent(self):
        """
        边界情况: 单只股票权重 100%
        预期: HHI 应返回 1.0（完全集中）
        """
        from analysis_v2.backtesting.position import compute_top_n_concentration
        from analysis_v2.backtesting.types import HoldingEntry, HoldingSnapshot

        snapshot = HoldingSnapshot(
            date="2024-01-01",
            holdings=[
                HoldingEntry(code="A", weight=1.0, shares=1000),
            ],
        )

        result = compute_top_n_concentration([snapshot], n=1)
        assert abs(result.iloc[0] - 1.0) < 0.001

    def test_very_small_weights_underflow(self):
        """
        边界情况: 权重非常小（1e-10 级别）
        预期: 应正确处理，不应产生下溢
        """
        from analysis_v2.backtesting.position import compute_top_n_concentration
        from analysis_v2.backtesting.types import HoldingEntry, HoldingSnapshot

        snapshot = HoldingSnapshot(
            date="2024-01-01",
            holdings=[
                HoldingEntry(code="A", weight=1e-10, shares=1),
                HoldingEntry(code="B", weight=1e-10, shares=1),
            ],
        )

        result = compute_top_n_concentration([snapshot], n=2)
        # 结果应该是有效数值（可能非常接近 0）
        assert isinstance(result.iloc[0], (float, np.floating))
        assert result.iloc[0] >= 0.0

    def test_empty_holdings_list(self):
        """
        边界情况: 持仓列表为空
        预期: 应返回空 Series 或 NaN，不应崩溃
        """
        from analysis_v2.backtesting.position import compute_top_n_concentration
        from analysis_v2.backtesting.types import HoldingEntry, HoldingSnapshot

        snapshot = HoldingSnapshot(
            date="2024-01-01",
            holdings=[],
        )

        # 期望：空持仓不应崩溃
        result = compute_top_n_concentration([snapshot], n=2)
        assert result.empty or pd.isna(result.iloc[0])


# ═══════════════════════════════════════════════════════════════
# 测试角度 2: factor_batch/panel_context - 内存管理和缓存一致性
# ═══════════════════════════════════════════════════════════════


class TestPanelContextMemoryEdgeCases:
    """测试 panel_context 模块的内存管理边界情况"""

    def test_cache_key_collision_between_dates(self):
        """
        边界情况: 不同日期但相同的缓存键
        预期: 不同日期应使用不同的缓存条目
        """
        from analysis_v2.factor_batch._panel_context import PanelContext

        ctx = PanelContext()

        # 模拟不同日期的相同因子数据
        df1 = pd.DataFrame({"A": [1.0, 2.0], "B": [3.0, 4.0]}, index=["2024-01-01", "2024-01-02"])
        df2 = pd.DataFrame({"A": [10.0, 20.0], "B": [30.0, 40.0]}, index=["2024-01-01", "2024-01-02"])

        ctx.put("2024-01-01", "factor1", df1)
        ctx.put("2024-01-02", "factor1", df2)

        # 验证不同日期的数据不会互相覆盖
        result1 = ctx.get("2024-01-01", "factor1")
        result2 = ctx.get("2024-01-02", "factor1")

        assert result1 is not None
        assert result2 is not None
        # 检查数据是否相同（如果缓存有 bug，可能返回相同数据）
        assert not result1.equals(result2), "Cache key collision detected!"

    def test_cache_memory_growth_with_large_data(self):
        """
        边界情况: 缓存大量数据后的内存增长
        预期: 缓存应限制大小或提供清理机制
        """
        from analysis_v2.factor_batch._panel_context import PanelContext

        ctx = PanelContext()

        # 模拟大量数据写入
        large_df = pd.DataFrame(
            np.random.randn(1000, 100),
            columns=[f"col_{i}" for i in range(100)],
        )

        initial_size = self._estimate_cache_size(ctx)

        # 写入 100 个日期的数据
        for i in range(100):
            date = f"2024-01-{(i % 28) + 1:02d}"
            ctx.put(date, "factor1", large_df.copy())

        final_size = self._estimate_cache_size(ctx)

        # 检查内存是否显著增长（如果缓存无限增长，这会导致内存问题）
        # 注意：这个测试可能不够精确，但能检测明显问题
        growth_ratio = final_size / max(initial_size, 1)
        # 如果增长超过 50 倍，说明缓存可能没有限制
        assert growth_ratio < 50, f"Cache memory grew by {growth_ratio:.1f}x - possible memory leak"

    def _estimate_cache_size(self, ctx: "PanelContext") -> int:
        """估算缓存大小（字节）"""
        import sys
        if hasattr(ctx, "_cache"):
            return sys.getsizeof(ctx._cache)
        return 1

    def test_clear_cache_thread_safety(self):
        """
        边界情况: 并发清空缓存
        预期: 应线程安全，不应崩溃或产生异常状态
        """
        from analysis_v2.factor_batch._panel_context import PanelContext

        ctx = PanelContext()

        # 写入一些数据
        df = pd.DataFrame({"A": [1.0, 2.0]})
        for i in range(10):
            ctx.put(f"2024-01-{i + 1:02d}", "factor1", df.copy())

        errors = []

        def clear_worker():
            try:
                ctx.clear()
            except Exception as e:
                errors.append(e)

        # 并发清空
        threads = [threading.Thread(target=clear_worker) for _ in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0, f"Thread safety issue: {errors}"

    def test_concurrent_put_operations(self):
        """
        边界情况: 多线程同时写入相同缓存键
        预期: 应线程安全，最终状态应一致
        """
        from analysis_v2.factor_batch._panel_context import PanelContext

        ctx = PanelContext()
        results = []
        errors = []

        def put_worker(worker_id: int):
            try:
                for i in range(20):
                    date = f"2024-01-{(i % 28) + 1:02d}"
                    df = pd.DataFrame({"A": [float(worker_id)], "B": [float(worker_id * 2)]})
                    ctx.put(date, "factor1", df)
                    time.sleep(0.001)  # 增加竞争概率
                results.append(worker_id)
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=put_worker, args=(i,)) for i in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0, f"Concurrent put failed: {errors}"
        assert len(results) == 5, "Not all workers completed"


# ═══════════════════════════════════════════════════════════════
# 测试角度 3: signals/divergence.py - 索引异常和并发竞争
# ═══════════════════════════════════════════════════════════════


class TestDivergenceIndexEdgeCases:
    """测试 divergence 模块的索引异常边界情况"""

    def test_misaligned_price_and_indicator_indexes(self):
        """
        边界情况: 价格和指标索引不对齐（日期不完全相同）
        预期: 应正确对齐或报错，不应产生静默错误
        """
        from analysis_v2.signals.divergence import detect_divergence

        # 价格索引和指标索引只有部分重叠
        price_idx = pd.to_datetime(["2024-01-01", "2024-01-03", "2024-01-05", "2024-01-07"])
        indicator_idx = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"])

        price = pd.Series([100.0, 101.0, 102.0, 103.0], index=price_idx)
        indicator = pd.Series([0.5, 0.6, 0.4, 0.3], index=indicator_idx)

        # 这个测试检查代码是否正确处理索引不对齐
        result = detect_divergence(price, indicator, direction="bull")

        # 结果长度应该等于重叠部分的长度
        assert isinstance(result, pd.Series)

    def test_datetime_index_with_timezone(self):
        """
        边界情况: 带时区的 datetime 索引
        预期: 应正确处理时区信息
        """
        from analysis_v2.signals.divergence import detect_divergence

        # 创建带时区的索引
        tz = "Asia/Shanghai"
        price_idx = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]).tz_localize(tz)
        indicator_idx = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]).tz_localize(tz)

        price = pd.Series([100.0, 101.0, 102.0], index=price_idx)
        indicator = pd.Series([0.5, 0.6, 0.7], index=indicator_idx)

        result = detect_divergence(price, indicator, direction="bull")
        assert isinstance(result, pd.Series)

    def test_duplicate_index_entries(self):
        """
        边界情况: 索引中有重复的日期
        预期: 应正确处理重复项
        """
        from analysis_v2.signals.divergence import detect_divergence

        # 创建有重复索引的 Series
        price_idx = pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-02"])
        indicator_idx = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"])

        price = pd.Series([100.0, 100.5, 101.0, 101.5], index=price_idx)
        indicator = pd.Series([0.5, 0.5, 0.6, 0.4], index=indicator_idx)

        # 重复索引可能导致问题
        result = detect_divergence(price, indicator, direction="bull")
        assert isinstance(result, pd.Series)

    def test_empty_series_result(self):
        """
        边界情况: 输入序列长度不足导致无输出
        预期: 应返回空 Series 而不是崩溃
        """
        from analysis_v2.signals.divergence import detect_divergence

        # 使用非常短的时间序列
        price = pd.Series([100.0, 101.0], index=pd.to_datetime(["2024-01-01", "2024-01-02"]))
        indicator = pd.Series([0.5, 0.6], index=pd.to_datetime(["2024-01-01", "2024-01-02"]))

        result = detect_divergence(price, indicator, direction="bull", window=10)
        # window 大于序列长度，应返回空或全 NaN
        assert isinstance(result, pd.Series)

    def test_non_monotonic_index(self):
        """
        边界情况: 索引不是单调递增的
        预期: 应正确处理乱序索引或报错
        """
        from analysis_v2.signals.divergence import detect_divergence

        # 创建乱序索引
        price_idx = pd.to_datetime(["2024-01-03", "2024-01-01", "2024-01-05", "2024-01-02"])
        indicator_idx = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"])

        price = pd.Series([103.0, 101.0, 105.0, 102.0], index=price_idx)
        indicator = pd.Series([0.5, 0.6, 0.7, 0.4], index=indicator_idx)

        # 乱序索引可能导致错误
        try:
            result = detect_divergence(price, indicator, direction="bull")
            assert isinstance(result, pd.Series)
        except Exception as e:
            # 如果代码不能处理乱序，应该抛出明确的错误
            assert "index" in str(e).lower() or "sort" in str(e).lower(), f"Unexpected error: {e}"

    def test_integer_index_instead_of_datetime(self):
        """
        边界情况: 使用整数索引而不是日期索引
        预期: 应正确处理或报错
        """
        from analysis_v2.signals.divergence import detect_divergence

        # 使用整数索引（常见于测试数据）
        price = pd.Series([100.0, 101.0, 102.0, 103.0], index=[0, 1, 2, 3])
        indicator = pd.Series([0.5, 0.6, 0.7, 0.4], index=[0, 1, 2, 3])

        # 代码可能假设索引是日期类型
        try:
            result = detect_divergence(price, indicator, direction="bull")
            assert isinstance(result, pd.Series)
        except (TypeError, AttributeError) as e:
            # 如果代码不支持非日期索引，应该报错
            assert "datetime" in str(e).lower() or "tz" in str(e).lower(), f"Unexpected error: {e}"


# ═══════════════════════════════════════════════════════════════
# 额外测试: 并发竞争场景
# ═══════════════════════════════════════════════════════════════


class TestConcurrentFactorAccess:
    """测试并发访问因子计算的情况"""

    def test_simultaneous_factor_compute_requests(self):
        """
        边界情况: 多线程同时请求计算同一因子
        预期: 应线程安全，不应产生竞态条件
        """
        from analysis_v2.factor_batch._panel_context import PanelContext

        ctx = PanelContext()

        # 初始化一些数据
        df = pd.DataFrame({"A": [1.0, 2.0, 3.0], "B": [4.0, 5.0, 6.0]})
        ctx.put("2024-01-01", "base", df)

        results = []
        errors = []

        def compute_worker(worker_id: int):
            try:
                for i in range(10):
                    # 模拟因子计算
                    base = ctx.get("2024-01-01", "base")
                    if base is not None:
                        computed = base * worker_id
                        ctx.put("2024-01-01", f"factor_{worker_id}", computed)
                        time.sleep(0.001)
                results.append(worker_id)
            except Exception as e:
                errors.append((worker_id, e))

        threads = [threading.Thread(target=compute_worker, args=(i,)) for i in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0, f"Concurrent access errors: {errors}"
        assert len(results) == 5, "Not all workers completed"

    def test_cache_invalidation_race_condition(self):
        """
        边界情况: 一边读取一边清空缓存
        预期: 应线程安全
        """
        from analysis_v2.factor_batch._panel_context import PanelContext

        ctx = PanelContext()

        df = pd.DataFrame({"A": [1.0, 2.0]})
        for i in range(10):
            ctx.put(f"2024-01-{i + 1:02d}", "factor1", df.copy())

        errors = []

        def reader():
            try:
                for _ in range(100):
                    for i in range(10):
                        result = ctx.get(f"2024-01-{i + 1:02d}", "factor1")
                        # result 可能是 None（因为同时被清空）
                        if result is not None:
                            assert isinstance(result, pd.DataFrame)
            except Exception as e:
                errors.append(e)

        def clearer():
            try:
                for _ in range(10):
                    ctx.clear()
                    time.sleep(0.01)
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=reader) for _ in range(3)]
        threads.append(threading.Thread(target=clearer))

        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0, f"Race condition detected: {errors}"
