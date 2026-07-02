"""
刁钻角度边界测试 - 2026-05-23 (第二波)

测试角度:
1. core/ic_core.py - IC计算零方差边界
2. core/store/duckdb.py - DuckDB查询边界条件
3. mining/genetic.py - 遗传算法复合分数边界

选择原因:
- ic_core.py 的 ic_ir 计算在 IC 全为 0 时会除以零保护 (1e-8)，但边界条件未测试
- duckdb.py 的查询处理可能存在空结果集、类型不匹配等边界情况
- genetic.py 的复合分数在极端输入时可能产生数值溢出

运行: python -m pytest tests/test_edge_case_20260523_second_wave.py -v
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


# ============================================================================
# Test 1: core/ic_core.py - IC计算零方差边界
# ============================================================================


class TestICZeroVarianceEdgeCases:
    """测试 IC 计算在零方差场景下的边界行为"""

    def test_ic_ir_with_constant_ic_series(self):
        """
        边界情况: IC 序列全部为相同值 (std=0)
        预期: 应该使用 1e-8 保护避免除零，但 IR 会非常大
        """
        from analysis_v2.core.ic_core import ic_ir

        # 所有 IC 值相同 -> std = 0
        constant_ic = pd.Series([0.05] * 10)

        result = ic_ir(constant_ic)

        # 应该返回非 inf、非 nan 的值
        assert not np.isinf(result), "ic_ir with constant IC should not return inf"
        assert not np.isnan(result), "ic_ir with constant IC should not return nan"
        # IR 会非常大（使用保护后 0.05 / 1e-8 = 5e6）
        assert result > 1e5, f"ic_ir with constant IC should be huge, got {result}"

    def test_ic_ir_with_zero_mean_and_zero_std(self):
        """
        边界情况: IC 均值为 0 且标准差也为 0
        预期: IR 应该返回 0（分子为 0）
        """
        from analysis_v2.core.ic_core import ic_ir

        # 所有 IC 值都是 0
        zero_ic = pd.Series([0.0] * 10)

        result = ic_ir(zero_ic)

        # 0 / (0 + 1e-8) 应该返回 0
        assert result == 0.0, f"ic_ir with all zeros should be 0.0, got {result}"

    def test_ic_ir_with_single_value(self):
        """
        边界情况: IC 序列只有 1 个值
        预期: std = 0，IR 会非常大
        """
        from analysis_v2.core.ic_core import ic_ir

        single_ic = pd.Series([0.03])

        result = ic_ir(single_ic)

        assert not np.isnan(result), "ic_ir with single value should not be nan"
        assert result > 1e5, f"ic_ir with single value should be huge, got {result}"

    def test_cross_sectional_ic_with_all_nan_columns(self):
        """
        边界情况: 因子面板所有列都是 NaN
        预期: 应该返回空或全 NaN
        """
        from analysis_v2.core.ic_core import cross_sectional_ic

        dates = pd.date_range("2024-01-01", periods=20)
        nan_factor = pd.DataFrame(
            np.nan,
            index=dates,
            columns=["A", "B", "C", "D", "E"]
        )
        returns = pd.DataFrame(
            np.random.randn(20, 5),
            index=dates,
            columns=["A", "B", "C", "D", "E"]
        )

        result = cross_sectional_ic(nan_factor, returns, min_stocks=3)

        # 应该返回全 NaN 或空 Series
        assert isinstance(result, pd.Series)
        assert result.isna().all() or len(result) == 0

    def test_cross_sectional_ic_with_insufficient_stocks(self):
        """
        边界情况: 截面股票数量少于 min_stocks
        预期: 应该返回空或跳过该截面
        """
        from analysis_v2.core.ic_core import cross_sectional_ic

        dates = pd.date_range("2024-01-01", periods=20)
        factor = pd.DataFrame(
            np.random.randn(20, 2),
            index=dates,
            columns=["A", "B"]
        )
        returns = pd.DataFrame(
            np.random.randn(20, 2),
            index=dates,
            columns=["A", "B"]
        )

        result = cross_sectional_ic(factor, returns, min_stocks=5)

        # 只有 2 只股票，少于 min_stocks=5，应该返回空或全 NaN
        assert isinstance(result, pd.Series)
        assert result.isna().all() or len(result) == 0

    def test_ic_half_life_with_decreasing_ic(self):
        """
        边界情况: IC 序列单调递减（不存在自相关峰值）
        预期: 半衰期计算可能返回特殊值
        """
        from analysis_v2.core.ic_core import ic_half_life

        # 单调递减的 IC
        decreasing_ic = pd.Series([0.1, 0.09, 0.08, 0.07, 0.06, 0.05, 0.04, 0.03, 0.02, 0.01])

        result = ic_half_life(decreasing_ic)

        # 半衰期可能为 0 或负数（取决于实现）
        assert isinstance(result, (int, float))
        # 如果实现正确，半衰期不应为负
        if result > 0:
            assert result <= len(decreasing_ic)

    def test_ic_half_life_with_oscillating_ic(self):
        """
        边界情况: IC 序列振荡（正负交替）
        预期: 半衰期计算可能返回特殊值
        """
        from analysis_v2.core.ic_core import ic_half_life

        # 振荡的 IC
        oscillating_ic = pd.Series([0.1, -0.1, 0.09, -0.09, 0.08, -0.08, 0.07, -0.07])

        result = ic_half_life(oscillating_ic)

        assert isinstance(result, (int, float, type(None)))
        # 不应该崩溃

    def test_rank_ic_with_tied_values(self):
        """
        边界情况: 因子值全部相同（无法区分排名）
        预期: Rank IC 应该返回 0 或 NaN
        """
        from analysis_v2.core.ic_core import cross_sectional_rank_ic

        dates = pd.date_range("2024-01-01", periods=10)
        factor = pd.DataFrame(
            1.0,  # 所有因子值相同
            index=dates,
            columns=["A", "B", "C"]
        )
        returns = pd.DataFrame(
            np.random.randn(10, 3),
            index=dates,
            columns=["A", "B", "C"]
        )

        result = cross_sectional_rank_ic(factor, returns)

        # 所有因子相同，排名无意义，IC 应该为 0 或 NaN
        assert isinstance(result, pd.Series)


# ============================================================================
# Test 2: core/store/duckdb.py - DuckDB查询边界条件
# ============================================================================


class TestDuckDBQueryEdgeCases:
    """测试 DuckDB 存储的边界查询条件"""

    def test_empty_result_set_handling(self):
        """
        边界情况: 查询返回空结果集
        预期: 应该返回空 DataFrame，不崩溃
        """
        try:
            from analysis_v2.core.store.duckdb import DuckDBStore

            store = DuckDBStore()
            store.connect()

            # 执行一个永远不会匹配的查询
            result = store.execute("SELECT * FROM range(10) WHERE 1=0")

            assert isinstance(result, (pd.DataFrame, type(None)))
            if isinstance(result, pd.DataFrame):
                assert result.empty or len(result) == 0

            store.disconnect()
        except ImportError:
            pytest.skip("DuckDBStore not available")
        except Exception as e:
            if "duckdb" in str(type(e)).lower():
                pytest.skip(f"DuckDB not available: {e}")
            raise

    def test_null_value_handling_in_query(self):
        """
        边界情况: 查询结果包含 NULL 值
        预期: NULL 应该被转换为 NaN
        """
        try:
            from analysis_v2.core.store.duckdb import DuckDBStore

            store = DuckDBStore()
            store.connect()

            # 创建一个包含 NULL 的表
            store.execute("CREATE TABLE test_null (id INTEGER, value DOUBLE)")
            store.execute("INSERT INTO test_null VALUES (1, NULL), (2, 3.14), (3, NULL)")

            result = store.execute("SELECT * FROM test_null")

            if isinstance(result, pd.DataFrame):
                # NULL 应该被转换为 NaN
                assert result["value"].isna().sum() >= 2

            # 清理
            store.execute("DROP TABLE test_null")
            store.disconnect()
        except ImportError:
            pytest.skip("DuckDBStore not available")
        except Exception as e:
            if "duckdb" in str(type(e)).lower():
                pytest.skip(f"DuckDB not available: {e}")
            raise

    def test_timestamp_type_handling(self):
        """
        边界情况: 存储和读取时间戳类型
        预期: 应该正确保留时间戳精度
        """
        try:
            from analysis_v2.core.store.duckdb import DuckDBStore

            store = DuckDBStore()
            store.connect()

            # 创建包含时间戳的表
            store.execute("CREATE TABLE test_ts (ts TIMESTAMP, value DOUBLE)")
            store.execute("INSERT INTO test_ts VALUES ('2024-01-01 00:00:00', 1.0), ('2024-12-31 23:59:59', 2.0)")

            result = store.execute("SELECT * FROM test_ts ORDER BY ts")

            if isinstance(result, pd.DataFrame):
                assert len(result) == 2
                # 时间戳应该被正确解析
                assert pd.Timestamp("2024-01-01 00:00:00") <= result.iloc[0]["ts"]
                assert pd.Timestamp("2024-12-31 23:59:59") >= result.iloc[1]["ts"]

            # 清理
            store.execute("DROP TABLE test_ts")
            store.disconnect()
        except ImportError:
            pytest.skip("DuckDBStore not available")
        except Exception as e:
            if "duckdb" in str(type(e)).lower():
                pytest.skip(f"DuckDB not available: {e}")
            raise

    def test_extreme_numeric_values_storage(self):
        """
        边界情况: 存储极端数值 (1e308, -1e308, inf)
        预期: 应该正确存储和读取
        """
        try:
            from analysis_v2.core.store.duckdb import DuckDBStore

            store = DuckDBStore()
            store.connect()

            # 创建包含极端值的表
            store.execute("CREATE TABLE test_extreme (id INTEGER, value DOUBLE)")
            store.execute("INSERT INTO test_extreme VALUES (1, 1e308), (2, -1e308), (3, 'Infinity'::DOUBLE), (4, '-Infinity'::DOUBLE)")

            result = store.execute("SELECT * FROM test_extreme ORDER BY id")

            if isinstance(result, pd.DataFrame):
                # 检查极端值是否被正确存储
                assert result.iloc[0]["value"] == pytest.approx(np.inf, abs=1e100)
                assert result.iloc[1]["value"] == pytest.approx(-np.inf, abs=1e100)
                # 1e308 可能会被转换为 inf
                assert result.iloc[2]["value"] == np.inf
                assert result.iloc[3]["value"] == -np.inf

            # 清理
            store.execute("DROP TABLE test_extreme")
            store.disconnect()
        except ImportError:
            pytest.skip("DuckDBStore not available")
        except Exception as e:
            if "duckdb" in str(type(e)).lower():
                pytest.skip(f"DuckDB not available: {e}")
            raise


# ============================================================================
# Test 3: mining/genetic.py - 遗传算法复合分数边界
# ============================================================================


class TestGeneticCompositeScoreEdgeCases:
    """测试遗传算法复合分数的边界情况"""

    def test_composite_score_with_extreme_ic_ir(self):
        """
        边界情况: IC_IR 极大 (1e10)
        预期: 复合分数可能溢出或被截断
        """
        from analysis_v2.mining.genetic import COMPOSITE_WEIGHTS

        ic_mean_val = 10.0
        ic_ir_val = 1e10  # 极端值
        ic_pos_ratio = 1.0
        complexity_penalty = 0.0

        score = (
            COMPOSITE_WEIGHTS["ic_ir"] * abs(ic_ir_val)
            + COMPOSITE_WEIGHTS["ic_mean"] * abs(ic_mean_val)
            + COMPOSITE_WEIGHTS["ic_pos_ratio"] * ic_pos_ratio
            + COMPOSITE_WEIGHTS["complexity"] * (1.0 - complexity_penalty)
        )

        # 分数应该小于 1e10（即使极端情况下）
        assert not np.isinf(score), "Composite score should not overflow to inf"
        assert score > 1e9, f"Extreme IR should produce large score, got {score}"

    def test_composite_score_with_nan_inputs(self):
        """
        边界情况: 复合分数接收 NaN 输入
        预期: 应该返回 -1e-6 或类似的默认值
        """
        from analysis_v2.mining.genetic import COMPOSITE_WEIGHTS

        # NaN 输入
        ic_mean_val = np.nan
        ic_ir_val = 0.8
        ic_pos_ratio = 0.6
        complexity_penalty = 0.5

        score = (
            COMPOSITE_WEIGHTS["ic_ir"] * abs(ic_ir_val)
            + COMPOSITE_WEIGHTS["ic_mean"] * abs(ic_mean_val)
            + COMPOSITE_WEIGHTS["ic_pos_ratio"] * ic_pos_ratio
            + COMPOSITE_WEIGHTS["complexity"] * (1.0 - complexity_penalty)
        )

        # 当 ic_mean 是 NaN 时，abs(NaN) = NaN，整个表达式可能变成 NaN
        # 代码应该检测到这个情况并返回默认值
        assert not pd.isna(score), "Composite score with NaN input should be handled"

    def test_composite_score_with_negative_inputs(self):
        """
        边界情况: IC 均值为负数
        预期: abs() 会取绝对值，所以负数不会有问题
        """
        from analysis_v2.mining.genetic import COMPOSITE_WEIGHTS

        ic_mean_val = -0.1  # 负 IC
        ic_ir_val = -5.0  # 负 IR
        ic_pos_ratio = 0.3
        complexity_penalty = 0.2

        score = (
            COMPOSITE_WEIGHTS["ic_ir"] * abs(ic_ir_val)
            + COMPOSITE_WEIGHTS["ic_mean"] * abs(ic_mean_val)
            + COMPOSITE_WEIGHTS["ic_pos_ratio"] * ic_pos_ratio
            + COMPOSITE_WEIGHTS["complexity"] * (1.0 - complexity_penalty)
        )

        # abs() 会取绝对值，所以分数应该是正值
        assert not pd.isna(score)
        assert score > 0

    def test_composite_score_with_extreme_complexity_penalty(self):
        """
        边界情况: complexity_penalty = 1.0 (最复杂)
        预期: complexity 部分为 0
        """
        from analysis_v2.mining.genetic import COMPOSITE_WEIGHTS

        ic_mean_val = 0.05
        ic_ir_val = 2.0
        ic_pos_ratio = 0.8
        complexity_penalty = 1.0  # 最复杂

        score = (
            COMPOSITE_WEIGHTS["ic_ir"] * abs(ic_ir_val)
            + COMPOSITE_WEIGHTS["ic_mean"] * abs(ic_mean_val)
            + COMPOSITE_WEIGHTS["ic_pos_ratio"] * ic_pos_ratio
            + COMPOSITE_WEIGHTS["complexity"] * (1.0 - complexity_penalty)
        )

        # complexity 部分 = 0.15 * 0 = 0
        assert not pd.isna(score)
        assert score < 1.0, "Maximum complexity should reduce score"

    def test_composite_score_with_zero_ic_pos_ratio(self):
        """
        边界情况: IC 正比例为 0 (所有 IC 都是负数)
        预期: ic_pos_ratio 部分为 0
        """
        from analysis_v2.mining.genetic import COMPOSITE_WEIGHTS

        ic_mean_val = -0.05
        ic_ir_val = -2.0
        ic_pos_ratio = 0.0  # 没有正的 IC
        complexity_penalty = 0.3

        score = (
            COMPOSITE_WEIGHTS["ic_ir"] * abs(ic_ir_val)
            + COMPOSITE_WEIGHTS["ic_mean"] * abs(ic_mean_val)
            + COMPOSITE_WEIGHTS["ic_pos_ratio"] * ic_pos_ratio
            + COMPOSITE_WEIGHTS["complexity"] * (1.0 - complexity_penalty)
        )

        # ic_pos_ratio 部分 = 0.20 * 0 = 0
        assert not pd.isna(score)
        assert score < 1.0, "Zero positive ratio should reduce score"

    def test_composite_score_minimum_value(self):
        """
        边界情况: 所有输入都是最小值
        预期: 复合分数应该 >= -1e-6 (最小值保护)
        """
        from analysis_v2.mining.genetic import COMPOSITE_WEIGHTS

        ic_mean_val = 0.0
        ic_ir_val = 0.0
        ic_pos_ratio = 0.0
        complexity_penalty = 1.0

        score = (
            COMPOSITE_WEIGHTS["ic_ir"] * abs(ic_ir_val)
            + COMPOSITE_WEIGHTS["ic_mean"] * abs(ic_mean_val)
            + COMPOSITE_WEIGHTS["ic_pos_ratio"] * ic_pos_ratio
            + COMPOSITE_WEIGHTS["complexity"] * (1.0 - complexity_penalty)
        )

        # 所有最小值 -> score = 0
        # 但代码会返回 max(0, -1e-6) = 0
        assert score == 0.0, "Minimum input should produce score >= 0"


# ============================================================================
# Test 4: core/transform.py - 数值变换边界
# ============================================================================


class TestTransformEdgeCases:
    """测试 core/transform 中的安全函数的边界情况"""

    def test_safe_log_with_extreme_negative(self):
        """
        边界情况: log(-1e10)
        预期: 应该返回 NaN，不崩溃
        """
        from analysis_v2.core.transform import safe_log

        result = safe_log(-1e10)

        assert np.isnan(result) or np.isinf(result)

    def test_safe_sqrt_with_negative(self):
        """
        边界情况: sqrt(-1.0)
        预期: 应该返回 NaN
        """
        from analysis_v2.core.transform import safe_sqrt

        result = safe_sqrt(-1.0)

        assert np.isnan(result)

    def test_safe_inverse_with_zero(self):
        """
        边界情况: inverse(0)
        预期: 应该返回 inf 或 NaN
        """
        from analysis_v2.core.transform import safe_inverse

        result = safe_inverse(0.0)

        assert np.isinf(result) or np.isnan(result)

    def test_safe_zscore_with_constant_series(self):
        """
        边界情况: 常数序列的 z-score
        预期: 应该返回全 NaN（因为 std=0）
        """
        from analysis_v2.core.transform import safe_zscore

        s = pd.Series([100.0] * 10)
        result = safe_zscore(s)

        assert result.isna().all() or (result == 0).all()

    def test_safe_rank_with_empty_series(self):
        """
        边界情况: 空 Series 的排名
        预期: 应该返回空 Series
        """
        from analysis_v2.core.transform import safe_rank

        s = pd.Series(dtype=float)
        result = safe_rank(s)

        assert len(result) == 0


# ============================================================================
# Test 5: 跨模块边界条件组合
# ============================================================================


class TestCrossModuleEdgeCases:
    """测试多个模块边界条件组合的场景"""

    def test_ic_with_zero_variance_and_extreme_values(self):
        """
        边界情况: IC 零方差且值为极端值
        预期: 不应该崩溃
        """
        from analysis_v2.core.ic_core import ic_ir

        extreme_ic = pd.Series([1e10] * 10)
        result = ic_ir(extreme_ic)

        assert not np.isnan(result), "Extreme IC should not produce NaN"
        assert result < float("inf"), "Should not overflow to inf"

    def test_factor_panel_with_all_constants(self):
        """
        边界情况: 因子面板所有值都相同
        预期: IC 计算应该返回 0 或 NaN
        """
        from analysis_v2.core.ic_core import cross_sectional_ic

        dates = pd.date_range("2024-01-01", periods=50)
        factor = pd.DataFrame(
            100.0,  # 常数值
            index=dates,
            columns=["A", "B", "C"]
        )
        returns = pd.DataFrame(
            np.random.randn(50, 3),
            index=dates,
            columns=["A", "B", "C"]
        )

        result = cross_sectional_ic(factor, returns)

        # 常数因子无法预测收益，IC 应该为 0 或 NaN
        assert isinstance(result, pd.Series)

    def test_empty_dataframe_through_pipeline(self):
        """
        边界情况: 空 DataFrame 通过 IC 管道
        预期: 应该返回空 Series
        """
        from analysis_v2.core.ic_core import cross_sectional_ic

        empty_factor = pd.DataFrame(columns=["A", "B", "C"])
        empty_returns = pd.DataFrame(columns=["A", "B", "C"])

        result = cross_sectional_ic(empty_factor, empty_returns)

        assert isinstance(result, pd.Series)
        assert len(result) == 0 or result.isna().all()


# ============================================================================
# 主测试入口
# ============================================================================


def test_all_edge_cases_executed():
    """验证所有测试都已执行

    这是一个占位测试，用于确保测试文件被正确加载。
    """
    assert True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])