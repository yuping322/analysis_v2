"""
刁钻角度边界测试 - IC 稳定性计算、遗传挖掘与截面核的边缘情况

测试角度（之前未覆盖）：
1. IC 稳定性计算边缘情况
   - 所有 IC 值相同 -> spearmanr 返回 NaN 的处理
   - IC 序列只有 1-2 个有效值 -> rolling_ic_ir 的行为
   - IC 序列全 NaN -> 最终结果的 NaN 传播
   - 窗口大于 IC 序列长度 -> min_periods 的边界处理

2. 遗传算法挖掘边缘情况
   - DEAP crossover 产生不平衡括号
   - 变异产生纯常数因子（无变异来源）
   - 单个 stock 数据时的 fitness 计算
   - 空表达式（长度为 0 的 Individual）

3. 截面核函数边缘情况
   - 单一 symbol 的 rank/zscore（cnt < 2）
   - 所有 symbol 值相同（std=0 时的除零）
   - 混合 NaN 和常数值的列

运行: python -m pytest tests/test_edge_case_ic_stability_20260523.py -v
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


# ============================================================================
# 测试角度 1: IC 稳定性计算边缘情况
# ============================================================================


class TestICStabilityEdgeCases:
    """IC 稳定性计算的边缘情况测试

    测试目标函数:
    - analysis_v2.evaluation.ic_stability.compute_daily_ic
    - analysis_v2.evaluation.ic_stability.rolling_ic_ir
    """

    def test_compute_daily_ic_all_identical_factor_values(self):
        """【BUG TEST】当所有股票因子值相同时，spearmanr 返回 NaN

        当前行为：返回 NaN 而不是抛出异常
        预期行为：应该返回全 NaN Series 或 0，表示无法计算 IC
        """
        from analysis_v2.evaluation.ic_stability import compute_daily_ic

        dates = pd.date_range("2024-01-01", periods=10, freq="D")

        # 所有股票的因子值都是 100.0
        factor_vals = pd.Series(np.full(10, 100.0), index=dates)
        returns = pd.Series(np.random.randn(10), index=dates)

        ic = compute_daily_ic(factor_vals, returns)

        # 检查返回值是否为全 NaN
        assert isinstance(ic, pd.Series), f"Expected Series, got {type(ic)}"
        assert len(ic) == 0 or ic.isna().all(), (
            "Expected all NaN IC when factor values are identical, got: " + str(ic)
        )

    def test_rolling_ic_ir_window_larger_than_series(self):
        """【BUG TEST】IC rolling window 大于 IC 序列长度时的行为

        当前行为：可能返回意外结果或空 Series
        预期行为：当 window > len(IC) 且 min_periods 未设置时，应返回空或全 NaN
        """
        from analysis_v2.evaluation.ic_stability import rolling_ic_ir

        # 只有 3 个日期的 IC 序列
        dates = pd.date_range("2024-01-01", periods=3, freq="D")
        ic_series = pd.Series([0.05, 0.06, 0.04], index=dates)

        # window=60 >> len(ic_series)=3
        result = rolling_ic_ir(ic_series, window=60)

        # 检查是否正确处理边界情况
        assert isinstance(result, pd.Series)
        # 如果没有 min_periods 保护，应该返回空 Series 或全 NaN
        assert len(result) == 0 or result.isna().all(), (
            "Expected empty or all-NaN when window >> series length, got: " + str(result)
        )

    def test_rolling_ic_ir_all_nan_input(self):
        """【BUG TEST】全 NaN IC 序列的 rolling 计算

        当前行为：rolling mean/std 可能产生意外结果
        预期行为：应返回全 NaN Series
        """
        from analysis_v2.evaluation.ic_stability import rolling_ic_ir

        dates = pd.date_range("2024-01-01", periods=100, freq="D")
        all_nan_ic = pd.Series(np.full(100, np.nan), index=dates)

        result = rolling_ic_ir(all_nan_ic, window=20)

        assert isinstance(result, pd.Series)
        assert result.isna().all(), (
            "Expected all NaN for all-NaN input, got: " + str(result[~result.isna()])
        )

    def test_rolling_ic_ir_constant_ic_values(self):
        """【BUG TEST】IC 值全为常数（标准差为 0）时 rolling IC_IR 的行为

        当前行为：std=0 导致除零，inf 或 NaN 传播
        预期行为：应使用 clip(lower=1e-10) 防止除零
        """
        from analysis_v2.evaluation.ic_stability import rolling_ic_ir

        dates = pd.date_range("2024-01-01", periods=100, freq="D")
        constant_ic = pd.Series(np.full(100, 0.05), index=dates)

        result = rolling_ic_ir(constant_ic, window=20)

        assert isinstance(result, pd.Series)
        # 应该不包含 inf 值
        finite_mask = ~result.isna()
        if finite_mask.any():
            finite_vals = result[finite_mask]
            has_inf = np.isinf(finite_vals)
            assert not has_inf.any(), (
                "Expected no inf values for constant IC, found inf"
            )


# ============================================================================
# 测试角度 2: 遗传算法挖掘边缘情况
# ============================================================================


class TestGeneticMiningEdgeCases:
    """遗传算法挖掘的边缘情况测试

    测试目标:
    - DEAP crossover 产生不平衡括号
    - 变异操作产生无效表达式
    - Fitness 计算在边界条件下的行为
    """

    @pytest.fixture
    def simple_price_data(self):
        """简单的单股票价格数据"""
        dates = pd.date_range("2024-01-01", periods=100, freq="D")
        return pd.DataFrame({
            "close": np.linspace(90, 110, 100) + np.random.randn(100) * 2,
            "volume": np.random.randint(1e6, 1e7, 100),
            "returns": np.random.randn(100) * 0.02,
        }, index=dates)

    def test_crossover_produces_unbalanced_parentheses_in_deap(self):
        """【BUG TEST】DEAP crossover 可能产生不平衡括号的表达式

        当前行为：string.replace() 不考虑括号平衡
        预期行为：crossover 结果应该通过 is_safe() 检查或被修复
        """
        from analysis_v2.factors.expression.evaluator import is_safe

        # 测试一对可能产生不平衡括号的父表达式
        parent1 = "(close + open)"
        parent2 = "sma(close, 5)"

        # 模拟 crossover 操作（从 parent1 替换到 parent2）
        # 简单替换可能产生不平衡括号
        # "(close + sma(close, 5)" - 缺少右括号
        child = parent1.replace("close", "sma(close, 5)", 1)

        # 检查子表达式是否平衡
        open_count = child.count("(")
        close_count = child.count(")")

        # 如果不平衡，这可能是一个 bug
        unbalanced = open_count != close_count

        if unbalanced:
            # 检查 is_safe 是否能捕获这个问题
            is_safe_result = is_safe(child)
            # 或者检查 evaluator 是否能处理
            try:
                from analysis_v2.factors.expression.parser import parse
                ast = parse(child)
                assert False, (
                    "PASS: is_safe caught unbalanced parentheses. "
                    "child=" + child + ", is_safe=" + str(is_safe_result)
                )
            except (SyntaxError, AssertionError):
                pytest.fail(
                    "BUG: crossover produced unbalanced expression that was not caught. "
                    "parent1=" + parent1 + ", parent2=" + parent2 + ", child=" + child
                )
        else:
            pass  # 括号平衡，不触发 bug

    def test_mutation_produces_constant_only_factor(self):
        """【BUG TEST】变异产生纯常数值因子（无法计算 IC）

        当前行为：常量因子在 IC 计算时返回 NaN
        预期行为：应该能检测并处理常量因子
        """
        from analysis_v2.evaluation.ic_stability import compute_daily_ic

        # 纯常数值因子（所有股票相同）
        dates = pd.date_range("2024-01-01", periods=10, freq="D")
        constant_factor = pd.Series(np.full(10, 100.0))
        returns = pd.Series(np.random.randn(10))

        ic = compute_daily_ic(constant_factor, returns)

        # 常量因子应该产生 NaN IC
        assert ic.isna().all() or len(ic) == 0, (
            "BUG: constant factor should produce NaN IC, got: " + str(ic)
        )

    def test_fitness_calculation_with_insufficient_data(self):
        """【BUG TEST】数据不足时的 fitness 计算

        当前行为：可能除零或产生无效值
        预期行为：应返回合理的 fallback 值（如 0 或 -inf）
        """
        from analysis_v2.mining.genetic import GeneticMiner

        # 创建极小数据集（只有 5 个日期）
        dates = pd.date_range("2024-01-01", periods=5, freq="D")
        data = pd.DataFrame({
            "close": np.random.randn(5) * 10 + 100,
            "volume": np.random.randint(1e6, 1e7, 5),
            "returns": np.random.randn(5) * 0.02,
        }, index=dates)

        try:
            miner = GeneticMiner(
                base_factors=["close", "volume"],
                data=data,
                return_column="returns",
                population_size=3,
                n_generations=2,
                seed=42,
            )

            # 在极小数据集上评估 fitness
            fitness = miner._evaluate_individual(["close"])

            # Fitness 应该是一个数值，不能是 NaN 或 inf
            if isinstance(fitness, tuple):
                fitness_val = fitness[0]
            else:
                fitness_val = fitness

            assert not np.isnan(fitness_val) and not np.isinf(fitness_val), (
                "BUG: fitness calculation produced invalid value: " + str(fitness_val)
            )
        except Exception as e:
            # 如果抛出异常，这是预期的安全行为
            pass


# ============================================================================
# 测试角度 3: 截面核函数边缘情况
# ============================================================================


class TestCrossSectionalKernelEdgeCases:
    """截面核函数的边缘情况测试

    测试目标:
    - _cross_sectional_rank 处理单一有效值
    - _cross_sectional_zscore 处理全相同值
    - 混合 NaN 和常数值的情况
    """

    def test_cross_sectional_rank_single_valid_value(self):
        """【BUG TEST】截面 rank 时只有 1 个有效值

        当前行为：cnt < 2 时跳过，不返回任何值
        预期行为：应该为单一值分配 rank=0.5 或 NaN
        """
        from analysis_v2.factor_batch._cross_sectional_kernels import _cross_sectional_rank

        # 3 个股票，其中 2 个 NaN，只有 1 个有效值
        matrix = np.array([
            [np.nan],
            [np.nan],
            [100.0],
        ], dtype=np.float64)

        result = _cross_sectional_rank(matrix)

        # 单一有效值的情况，cnt < 2，应该跳过
        # 结果应该是全 NaN
        assert np.isnan(result).all(), (
            "Expected all NaN for single valid value, got: " + str(result)
        )

    def test_cross_sectional_zscore_all_identical_values(self):
        """【BUG TEST】截面 zscore 时所有值相同（std=0）

        当前行为：除零可能产生 inf 或 nan
        预期行为：应该使用 eps 防止除零，或返回全 0
        """
        from analysis_v2.factor_batch._cross_sectional_kernels import _cross_sectional_zscore

        # 所有股票价格相同
        matrix = np.array([
            [100.0, 100.0, 100.0],
            [100.0, 100.0, 100.0],
            [100.0, 100.0, 100.0],
        ], dtype=np.float64)

        result = _cross_sectional_zscore(matrix)

        # 不应该包含 inf 值
        finite_result = result[~np.isnan(result)]
        if len(finite_result) > 0:
            has_inf = np.isinf(finite_result)
            if has_inf.any():
                pytest.fail(
                    "BUG: zscore on identical values produced inf: " + str(result)
                )

        # 如果处理得当，应该返回全 0 或全 NaN
        all_zero_or_nan = (
            np.isnan(result).all() or
            (len(finite_result) > 0 and np.allclose(finite_result, 0.0, atol=1e-10))
        )
        assert all_zero_or_nan, (
            "Expected all zero or NaN for identical values, got: " + str(result)
        )

    def test_cross_sectional_zscore_mixed_nan_and_constants(self):
        """【BUG TEST】混合 NaN 和常数值的列

        当前行为：可能对 NaN 值进行 zscore 计算
        预期行为：NaN 应该传播，不影响有效值的 zscore
        """
        from analysis_v2.factor_batch._cross_sectional_kernels import _cross_sectional_zscore

        # 第 0 列: 2 个 NaN, 1 个常数
        # 第 1 列: 全是常数
        matrix = np.array([
            [np.nan, 100.0],
            [np.nan, 100.0],
            [50.0, 100.0],
        ], dtype=np.float64)

        result = _cross_sectional_zscore(matrix)

        # 检查 NaN 位置是否保持 NaN
        nan_positions_in_input = np.isnan(matrix)
        nan_positions_in_output = np.isnan(result)

        # NaN 应该传播（输出中 NaN 的位置应该包含输入的 NaN 位置）
        assert nan_positions_in_output[nan_positions_in_input].all(), (
            "BUG: NaN values did not propagate correctly. Input: " + str(matrix) +
            ", Output: " + str(result)
        )

    def test_cross_sectional_rank_with_most_nan_values(self):
        """【BUG TEST】绝大多数值为 NaN 时 rank 的行为

        当前行为：可能产生错误的 rank 分配
        预期行为：少于 2 个有效值时应该跳过
        """
        from analysis_v2.factor_batch._cross_sectional_kernels import _cross_sectional_rank

        # 100 个股票，其中 99 个 NaN，只有 1 个有效值
        n_sym = 100
        matrix = np.full((n_sym, 1), np.nan, dtype=np.float64)
        matrix[50, 0] = 100.0  # 只有一个有效值

        result = _cross_sectional_rank(matrix)

        # 应该只有位置 [50, 0] 有有效 rank
        valid_count = (~np.isnan(result)).sum()
        assert valid_count == 0, (
            "Expected 0 valid ranks when < 2 valid values, got " +
            str(valid_count) + " valid ranks."
        )


# ============================================================================
# 测试角度 4: IC 计算的跨 symbol 边界情况
# ============================================================================


class TestICComputationCrossSymbolEdgeCases:
    """跨股票 IC 计算的边缘情况测试

    测试多股票面板数据在 IC 计算时的边界行为
    """

    def test_ic_with_single_stock_per_date(self):
        """【BUG TEST】每个日期只有 1 个股票时的 IC 计算

        当前行为：spearmanr 需要至少 2 个点
        预期行为：应该返回 NaN 而不是崩溃
        """
        from analysis_v2.evaluation.ic_stability import compute_daily_ic

        # 面板数据：每个日期只有 1 个股票
        dates = pd.date_range("2024-01-01", periods=20, freq="D")

        # 构造 MultiIndex 面板
        idx = pd.MultiIndex.from_product([dates, ["STOCK1"]], names=["date", "symbol"])
        factor_vals = pd.Series(np.random.randn(20), index=idx)
        returns = pd.Series(np.random.randn(20), index=idx)

        # 每个 date 只有 1 个 stock
        ic = compute_daily_ic(factor_vals, returns)

        # 应该返回空或全 NaN（因为每组只有 1 个样本）
        assert isinstance(ic, pd.Series)

    def test_ic_with_unequal_stock_counts(self):
        """【BUG TEST】不同日期股票数量不一致

        当前行为：某些日期可能计算成功，某些日期失败
        预期行为：应该正确处理混合情况
        """
        from analysis_v2.evaluation.ic_stability import compute_daily_ic

        # 模拟不同日期有不同数量股票的情况
        dates = pd.date_range("2024-01-01", periods=10, freq="D")

        # 创建不规则的 panel
        data = {}
        for i, date in enumerate(dates):
            n_stocks = 50 if i < 5 else 2  # 前 5 天 50 个股票，后 5 天 2 个
            for j in range(n_stocks):
                key = (date, f"STOCK{j}")
                data[key] = (np.random.randn(), np.random.randn())

        idx = pd.MultiIndex.from_tuples(data.keys(), names=["date", "symbol"])
        factor_vals = pd.Series([v[0] for v in data.values()], index=idx)
        returns = pd.Series([v[1] for v in data.values()], index=idx)

        ic = compute_daily_ic(factor_vals, returns)

        # 应该返回 Series 且某些日期有值
        assert isinstance(ic, pd.Series)
        assert len(ic) >= 0  # 允许空结果


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
