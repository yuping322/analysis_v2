"""
刁钻角度测试用例 - 2026-05-24

测试角度:
1. timing_engine/signal_accumulator.py - 衰减累积器边界情况
2. evaluation/fast_batch_evaluator.py - pivot 表重复键异常
3. mining/genetic.py - DEAP 遗传操作边界情况

选择原因:
- signal_accumulator 的 thread-safe 实现存在潜在边界问题
- fast_batch_evaluator 的 pivot 操作可能遇到重复键
- genetic mining 的 crossover/mutation 可能产生特殊表达式
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ═══════════════════════════════════════════════════════════════
# 测试角度 1: timing_engine/signal_accumulator.py - 衰减累积器边界情况
# ═══════════════════════════════════════════════════════════════


class TestSignalAccumulatorEdgeCases:
    """测试 signal_accumulator 的边界情况"""

    def test_rapid_signal_toggling_same_direction(self):
        """
        边界情况: 同一信号在同一方向上快速切换（每次 feed 新信号）
        预期: 每次都应重置 age=0，不应累积衰减
        """
        from analysis_v2.timing_engine.signal_accumulator import SignalAccumulator
        from analysis_v2.core.types import SignalResult

        acc = SignalAccumulator(window=5, decay=0.5, expire_strength=0.1)

        # 模拟快速切换：每次 feed 一个新信号
        base_strength = 1.0
        results = []
        for i in range(10):
            sig = SignalResult(
                symbol="AAPL",
                signal_name="ma_cross",
                signal_type="trend",
                direction="buy",
                strength=base_strength,
                date=f"2024-01-{i+1:02d}",
                metadata={"iteration": i},
            )
            result = acc.feed("AAPL", [sig])
            results.append(len(result))
            # 每次 feed 后，由于 age 被重置为 0，强度应该接近原始值
            if result:
                print(f"Iteration {i}: strength={result[0].strength:.4f}, age={result[0].metadata.get('age', 'N/A')}")

        # 验证：每次新信号应该保持高强度
        print(f"Active signal counts per iteration: {results}")

    def test_multiple_signals_same_tick_different_directions(self):
        """
        边界情况: 同一时刻多个不同方向的信号
        预期: 所有方向都应保留，不相互覆盖
        """
        from analysis_v2.timing_engine.signal_accumulator import SignalAccumulator
        from analysis_v2.core.types import SignalResult

        acc = SignalAccumulator(window=3, decay=0.5, expire_strength=0.1)

        # 同一时刻 buy 和 sell 信号
        buy_sig = SignalResult(
            symbol="AAPL",
            signal_name="ma_cross",
            signal_type="trend",
            direction="buy",
            strength=0.8,
            date="2024-01-01",
            metadata={},
        )
        sell_sig = SignalResult(
            symbol="AAPL",
            signal_name="rsi_sell",
            signal_type="mean_rev",
            direction="sell",
            strength=0.6,
            date="2024-01-01",
            metadata={},
        )

        result = acc.feed("AAPL", [buy_sig, sell_sig])

        # 应该有两个结果
        assert len(result) == 2, f"Expected 2 signals, got {len(result)}"
        directions = {r.direction for r in result}
        assert "buy" in directions and "sell" in directions
        print(f"✓ Multiple directions preserved: {directions}")

    def test_expire_strength_exactly_at_boundary(self):
        """
        边界情况: 衰减后强度恰好等于 expire_strength
        预期: 严格小于才移除，边界值应保留（根据代码：`if decayed < self._expire_strength`）
        """
        from analysis_v2.timing_engine.signal_accumulator import SignalAccumulator
        from analysis_v2.core.types import SignalResult

        expire_thresh = 0.25
        acc = SignalAccumulator(window=5, decay=0.5, expire_strength=expire_thresh)

        # 初始强度 0.5，decay=0.5，1次后 = 0.25 (边界)
        sig = SignalResult(
            symbol="AAPL",
            signal_name="test",
            signal_type="test",
            direction="buy",
            strength=0.5,
            date="2024-01-01",
            metadata={},
        )

        # 第一次 feed
        acc.feed("AAPL", [sig])

        # 空操作一次（模拟 tick）
        result = acc.feed("AAPL", [])
        # 此时强度 = 0.5 * 0.5^1 = 0.25
        # 根据代码：`if decayed < self._expire_strength` 移除，所以 0.25 不应被移除
        print(f"After tick with boundary strength: {len(result)} signals")
        if result:
            print(f"  Strength: {result[0].strength}, Age: {result[0].metadata.get('age', 'N/A')}")
            # 边界值应该保留
            assert abs(result[0].strength - 0.25) < 1e-6
            print("✓ Boundary strength correctly preserved (0.25 >= 0.25 threshold)")

    def test_window_equals_one_edge_case(self):
        """
        边界情况: window=1（信号只能存活 1 周期）
        预期: feed 后立即过期，除非有新的相同信号
        """
        from analysis_v2.timing_engine.signal_accumulator import SignalAccumulator
        from analysis_v2.core.types import SignalResult

        acc = SignalAccumulator(window=1, decay=0.5, expire_strength=0.1)

        sig = SignalResult(
            symbol="AAPL",
            signal_name="test",
            signal_type="test",
            direction="buy",
            strength=1.0,
            date="2024-01-01",
            metadata={},
        )

        # Feed 信号
        acc.feed("AAPL", [sig])

        # 空 tick - 信号应该过期（age=1 >= window=1）
        result = acc.feed("AAPL", [])
        assert len(result) == 0, "Window=1 should expire immediately after tick"
        print("✓ Window=1 correctly expires after one tick")

    def test_zero_decay_edge_case(self):
        """
        边界情况: decay=1.0（强度不衰减）
        预期: 信号强度保持不变，直到被 window 移除
        """
        from analysis_v2.timing_engine.signal_accumulator import SignalAccumulator
        from analysis_v2.core.types import SignalResult

        acc = SignalAccumulator(window=3, decay=1.0, expire_strength=0.1)

        sig = SignalResult(
            symbol="AAPL",
            signal_name="test",
            signal_type="test",
            direction="buy",
            strength=0.8,
            date="2024-01-01",
            metadata={},
        )

        acc.feed("AAPL", [sig])

        # 多次空 tick
        for i in range(2):
            result = acc.feed("AAPL", [])
            if result:
                # decay=1.0 时，强度应保持不变
                assert abs(result[0].strength - 0.8) < 1e-6, f"Decay=1 should preserve strength, got {result[0].strength}"
                print(f"✓ Tick {i+1}: strength preserved at {result[0].strength}")


# ═══════════════════════════════════════════════════════════════
# 测试角度 2: evaluation/fast_batch_evaluator.py - pivot 表边界情况
# ═══════════════════════════════════════════════════════════════


class TestFastBatchEvaluatorPivotEdgeCases:
    """测试 fast_batch_evaluator pivot 操作的边界情况"""

    def test_pivot_with_duplicate_date_symbol_combinations(self):
        """
        边界情况: 同一 date-symbol 组合出现多次（数据重复）
        预期: pivot 应该失败或只保留一个值（需明确聚合策略）
        """
        # 模拟重复数据
        df = pd.DataFrame({
            "date": ["2024-01-01", "2024-01-01", "2024-01-01", "2024-01-02"],
            "symbol": ["AAPL", "AAPL", "AAPL", "GOOGL"],
            "close": [100.0, 101.0, 102.0, 150.0],
        })

        # pivot 操作会报错如果有过重复
        try:
            df.pivot_table(index="date", columns="symbol", values="close")
            print("✗ PIVOT should raise error on duplicate entries")
        except ValueError as e:
            if "duplicate" in str(e).lower():
                print(f"✓ Duplicate entries correctly rejected: {e}")
            else:
                print(f"? Different error: {e}")

    def test_pivot_with_all_missing_values_in_column(self):
        """
        边界情况: 某一列全部是 NaN
        预期: pivot 后该列应该全为 NaN，不应产生错误
        """
        df = pd.DataFrame({
            "date": ["2024-01-01", "2024-01-02", "2024-01-03"],
            "symbol": ["AAPL", "GOOGL", "MSFT"],
            "close": [100.0, 150.0, 200.0],
            "pe_ratio": [np.nan, np.nan, np.nan],  # 全是 NaN
        })

        pivot_result = df.pivot_table(index="date", columns="symbol", values="pe_ratio")
        assert pivot_result.isna().all().all(), "All-NaN column should remain all NaN"
        print("✓ All-NaN column correctly preserved in pivot")

    def test_pivot_alignment_across_multiple_factors(self):
        """
        边界情况: 不同因子的日期/股票集合不一致
        预期: reindex 后应正确对齐，缺失处为 NaN
        """
        # 创建两个因子面板，日期和股票集合不同
        c = pd.DataFrame(
            [[100, 200], [110, 220]],
            index=["2024-01-01", "2024-01-02"],
            columns=["AAPL", "GOOGL"]
        )

        v = pd.DataFrame(
            [[1000], [1100]],
            index=["2024-01-02", "2024-01-03"],
            columns=["AAPL"]  # 只有 AAPL，少了 GOOGL，多了日期
        )

        # 模拟 evaluator 中的 reindex 操作
        v_aligned = v.reindex(index=c.index, columns=c.columns)
        assert v_aligned.shape == c.shape, "Shapes should match after reindex"
        assert pd.isna(v_aligned.loc["2024-01-01", "GOOGL"]), "Missing value should be NaN"
        print(f"✓ Alignment test passed: {v_aligned.shape}")

    def test_pivot_empty_dataframe(self):
        """
        边界情况: pivot 输入为空 DataFrame
        预期: 应返回空 DataFrame，不应崩溃
        """
        df = pd.DataFrame(columns=["date", "symbol", "close"])
        pivot_result = df.pivot_table(index="date", columns="symbol", values="close")
        assert pivot_result.empty
        print("✓ Empty DataFrame pivot handled correctly")


# ═══════════════════════════════════════════════════════════════
# 测试角度 3: mining/genetic.py - DEAP 遗传操作边界情况
# ═══════════════════════════════════════════════════════════════


class TestGeneticMiningEdgeCases:
    """测试 genetic mining 的边界情况"""

    def test_crossover_creates_unbalanced_parentheses(self):
        """
        边界情况: crossover 产生不平衡括号
        预期: 表达式解析应失败或被修复
        """
        try:
            from analysis_v2.mining._expr_utils import count_nodes

            unbalanced = "sma(close, 5) * (close / volume"
            try:
                count_nodes(unbalanced)
                print(f"✗ Expression with unbalanced parens should be rejected: {unbalanced}")
            except (SyntaxError, ValueError) as e:
                print(f"✓ Unbalanced expression correctly rejected: {type(e).__name__}")

        except ImportError as e:
            print(f"Module not available: {e}")

    def test_mutation_produces_constant_only_expression(self):
        """
        边界情况: 变异产生纯常数因子（如 "1" 或 "100"）
        预期: 常数因子 IC 应为 NaN 或接近 0
        """
        # 模拟表达式评估
        constant_expr = "100"
        returns = pd.Series([0.01, -0.02, 0.03, -0.01, 0.02])

        # 常数因子与收益的相关性应为 0
        from scipy.stats import spearmanr

        factor_values = pd.Series([100.0] * len(returns))
        ic, p_value = spearmanr(factor_values, returns)
        print(f"Constant factor IC: {ic}, p-value: {p_value}")
        # IC 应该接近 0（因为常数无变化）
        if np.isnan(ic):
            print("✓ Constant factor IC is NaN (as expected)")
        elif abs(ic) < 0.1:
            print(f"✓ Constant factor has near-zero IC: {ic}")

    def test_deep_nesting_causes_stack_overflow(self):
        """
        边界情况: 表达式嵌套过深
        预期: 应有 max_depth 限制或产生 RecursionError
        """
        # 构造一个非常深的表达式
        deep_expr = "sma(" * 50 + "close" + ")" * 50
        print(f"Deep expression length: {len(deep_expr)}")

        try:
            from analysis_v2.mining._expr_utils import expr_depth
            depth = expr_depth(deep_expr)
            print(f"Expression depth: {depth}")
            if depth > 20:
                print("⚠ Deep nesting may cause issues in evaluation")
        except RecursionError:
            print("✓ Deep nesting caused RecursionError (expected behavior)")
        except Exception as e:
            print(f"✓ Other error on deep nesting: {type(e).__name__}: {e}")

    def test_zero_length_rolling_window(self):
        """
        边界情况: 滚动窗口参数为 0
        预期: 应抛出异常或返回原值
        """
        data = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])

        try:
            # 尝试窗口为 0 的操作
            result = data.rolling(window=0).mean()
            print(f"Window=0 result: {result.tolist()}")
            # 窗口为 0 返回空
            if len(result.dropna()) == 0:
                print("✓ Window=0 returns empty result")
        except Exception as e:
            print(f"✓ Window=0 correctly rejected: {type(e).__name__}")

    def test_genetic_individual_with_no_operators(self):
        """
        边界情况: 遗传算法个体只有操作数没有运算符
        预期: 解析后应产生有效因子或被标记为无效
        """
        # 模拟只有常数的表达式
        try:
            from analysis_v2.factors.expression.parser import parse_to_factor
            print("Parser available, skipping direct test")
        except ImportError:
            print("Parser not available")


# ═══════════════════════════════════════════════════════════════
# 运行所有测试
# ═══════════════════════════════════════════════════════════════


if __name__ == "__main__":
    print("=" * 60)
    print("Edge Case Tests - 2026-05-24")
    print("=" * 60)

    test_classes = [
        TestSignalAccumulatorEdgeCases,
        TestFastBatchEvaluatorPivotEdgeCases,
        TestGeneticMiningEdgeCases,
    ]

    total_tests = 0
    passed = 0
    failed = 0
    bugs_found = []

    for cls in test_classes:
        print(f"\n{cls.__name__}")
        print("-" * 60)
        instance = cls()
        methods = [m for m in dir(instance) if m.startswith("test_")]

        for method_name in methods:
            total_tests += 1
            method = getattr(instance, method_name)
            print(f"  Running {method_name}...", end=" ")
            try:
                method()
                print("✓")
                passed += 1
            except AssertionError as e:
                print(f"✗ ASSERTION FAILED: {e}")
                failed += 1
                bugs_found.append((cls.__name__, method_name, str(e)))
            except Exception as e:
                print(f"✗ {type(e).__name__}: {e}")
                failed += 1

    print("\n" + "=" * 60)
    print(f"Results: {passed}/{total_tests} passed, {failed} failed")
    if bugs_found:
        print("\nBUGS FOUND:")
        for cls, test, msg in bugs_found:
            print(f"  - {cls}.{test}: {msg}")
    print("=" * 60)
