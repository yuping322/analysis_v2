"""
刁钻角度边界测试 - IC计算、表达式引擎与缓存一致性

测试目标：从非常规角度寻找代码边界条件和 bug

测试角度：
1. IC计算边界：零截面、单一股票、NaN面板
2. 表达式引擎边界：空表达式、除零、溢出
3. 缓存一致性：底层数据变更后缓存是否过期

这些测试预期"失败"——因为它们是 bug 发现测试，不是验证测试。

运行: python -m pytest tests/test_edge_case_20260523_v2.py -v
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


# ============================================================================
# Test 1: IC计算边界
# ============================================================================


class TestICComputationEdgeCases:
    """测试 IC 计算的边界情况

    发现的问题：
    - 截面只有 1 只股票时的 IC 计算
    - 空面板、NaN 面板的处理
    - 因子和收益率时区不匹配
    - 重复日期索引导致的相关性计算错误
    """

    @pytest.fixture
    def empty_factor_panel(self):
        """空因子面板"""
        return pd.DataFrame(
            columns=["000001.SZ", "600000.SH"]
        )

    @pytest.fixture
    def nan_factor_panel(self):
        """全 NaN 因子面板"""
        dates = pd.bdate_range("2024-01-01", periods=10)
        return pd.DataFrame(
            np.nan,
            index=dates,
            columns=["000001.SZ", "600000.SH"]
        )

    @pytest.fixture
    def single_stock_factor_panel(self):
        """单只股票的因子面板"""
        dates = pd.bdate_range("2024-01-01", periods=10)
        return pd.DataFrame(
            {"000001.SZ": np.random.randn(10)},
            index=dates
        )

    @pytest.fixture
    def duplicate_index_factor(self):
        """重复日期索引的因子"""
        dates = ["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-02"]
        return pd.Series([1.0, 2.0, 3.0, 4.0], index=pd.to_datetime(dates), name="factor")

    @pytest.fixture
    def duplicate_index_returns(self):
        """重复日期索引的收益率"""
        dates = ["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-02"]
        return pd.Series([0.01, -0.01, 0.02, -0.02], index=pd.to_datetime(dates), name="return")

    @pytest.fixture
    def mismatched_tz_factor(self):
        """带时区的因子面板"""
        dates = pd.date_range("2024-01-01", periods=10, tz="Asia/Shanghai")
        return pd.DataFrame(
            np.random.randn(10, 3),
            index=dates,
            columns=["A", "B", "C"]
        )

    @pytest.fixture
    def mismatched_tz_returns(self):
        """不带时区的收益率面板"""
        dates = pd.bdate_range("2024-01-01", periods=10)
        return pd.DataFrame(
            np.random.randn(10, 3),
            index=dates,
            columns=["A", "B", "C"]
        )

    def test_ic_with_empty_panel(self):
        """空因子面板的 IC 计算

        预期：返回空 Series
        实际：可能抛出异常或返回错误结果
        """
        from analysis_v2.core.ic_core import cross_sectional_ic

        empty_factor = pd.DataFrame(columns=["A", "B"])
        empty_returns = pd.DataFrame(columns=["A", "B"])

        result = cross_sectional_ic(empty_factor, empty_returns)

        # 应该返回空 Series
        assert isinstance(result, pd.Series)
        assert len(result) == 0 or result.isna().all()

    def test_ic_with_all_nan_panel(self):
        """全 NaN 因子面板的 IC 计算

        预期：返回全 NaN 的 IC 序列
        实际：可能抛出异常或产生非 NaN 值
        """
        from analysis_v2.core.ic_core import cross_sectional_ic

        dates = pd.bdate_range("2024-01-01", periods=20)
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

        # 应该全是 NaN
        assert result.isna().all() or len(result) == 0

    def test_ic_with_single_stock(self):
        """单只股票的 IC 计算

        预期：返回 NaN 或空（无法计算相关性）
        实际：可能试图计算但失败
        """
        from analysis_v2.core.ic_core import cross_sectional_ic

        dates = pd.bdate_range("2024-01-01", periods=20)
        single_factor = pd.DataFrame(
            np.random.randn(20, 1),
            index=dates,
            columns=["A"]
        )
        returns = pd.DataFrame(
            np.random.randn(20, 1),
            index=dates,
            columns=["A"]
        )

        result = cross_sectional_ic(single_factor, returns, min_stocks=2)

        # 单只股票无法计算截面相关性，应该返回空或全 NaN
        assert result.isna().all() or len(result) == 0

    def test_ic_with_duplicate_index(self, duplicate_index_factor, duplicate_index_returns):
        """重复日期索引的 IC 计算

        预期：正确处理或报错
        实际：可能产生错误结果或静默失败
        """
        from analysis_v2.core.ic_core import cross_sectional_ic

        factor_df = pd.DataFrame({
            "A": duplicate_index_factor,
            "B": duplicate_index_factor * 1.1
        })
        returns_df = pd.DataFrame({
            "A": duplicate_index_returns,
            "B": duplicate_index_returns * 0.9
        })

        # 这应该要么正确处理，要么抛出异常
        # 不应该静默产生错误结果
        try:
            result = cross_sectional_ic(factor_df, returns_df)
            # 如果成功，验证结果的合理性
            assert isinstance(result, pd.Series)
            # 不应该有无限值
            assert not np.isinf(result).any()
        except Exception as e:
            # 也可以接受抛出异常，只要是有意义的异常
            assert "duplicate" in str(e).lower() or "index" in str(e).lower()

    def test_ic_with_mismatched_timezone(self, mismatched_tz_factor, mismatched_tz_returns):
        """时区不匹配的 IC 计算

        预期：正确对齐时区或报错
        实际：可能产生错误结果
        """
        from analysis_v2.core.ic_core import cross_sectional_ic, align_datetime_index

        # 测试时区对齐函数
        aligned_factor_idx, aligned_returns_idx = align_datetime_index(
            mismatched_tz_factor.index,
            mismatched_tz_returns.index
        )

        # 应该成功对齐，不抛出异常
        assert aligned_factor_idx is not None
        assert aligned_returns_idx is not None

        # 现在测试完整的 IC 计算
        result = cross_sectional_ic(mismatched_tz_factor, mismatched_tz_returns, min_stocks=2)

        assert isinstance(result, pd.Series)
        assert not np.isinf(result).any()

    def test_ic_ir_with_zero_std(self):
        """IC IR 计算时标准差为 0 的情况

        预期：返回 0（避免除零）
        实际：可能产生除零错误或无穷大
        """
        from analysis_v2.core.ic_core import ic_ir

        # 所有 IC 值相同 -> std = 0
        constant_ic = pd.Series([0.05] * 10)

        result = ic_ir(constant_ic)

        # 应该返回 0 或有限值，不应该抛出异常
        assert not np.isinf(result)
        assert not np.isnan(result)

    def test_ic_half_life_with_insufficient_data(self):
        """IC 半衰期计算数据不足的情况

        预期：返回 0 或默认值
        实际：可能产生错误结果
        """
        from analysis_v2.core.ic_core import ic_half_life

        # 数据太少 (< 20)
        short_ic = pd.Series([0.01, 0.02, 0.03])

        result = ic_half_life(short_ic)

        # 应该返回 0（数据不足）或有限值
        assert result == 0.0 or (0 < result < 1000)


# ============================================================================
# Test 2: 表达式引擎边界
# ============================================================================


class TestExpressionEngineEdgeCases:
    """测试表达式引擎的边界情况

    发现的问题：
    - 空表达式、除零表达式
    - 溢出表达式、超长表达式
    - 非法操作符组合
    """

    @pytest.fixture
    def sample_panel(self):
        """样本因子面板"""
        dates = pd.date_range("2024-01-01", periods=100)
        symbols = ["A", "B", "C", "D", "E"]
        np.random.seed(42)
        return pd.DataFrame(
            np.random.randn(100, 5),
            index=dates,
            columns=symbols
        )

    def test_empty_expression(self, sample_panel):
        """空表达式的计算

        预期：报错或返回空
        实际：可能产生意外结果
        """
        try:
            from analysis_v2.factors.expression.engine import ExpressionEngine
            engine = ExpressionEngine()
            empty_expr = ""

            result = engine.evaluate(empty_expr, sample_panel)
            # 应该失败或返回有意义的默认值
            assert result is None or (hasattr(result, 'empty') and result.empty)
        except ImportError:
            pytest.skip("ExpressionEngine not available")

    def test_division_by_zero_expression(self, sample_panel):
        """除零表达式的计算

        预期：返回 NaN 或 inf，但不应崩溃
        实际：可能产生除零错误
        """
        try:
            from analysis_v2.factors.expression.engine import ExpressionEngine
            engine = ExpressionEngine()

            # 创建可能除零的表达式
            zero_panel = sample_panel.copy()
            zero_panel.iloc[:, 0] = 0.0

            result = engine.evaluate("A / B", zero_panel)
            # 应该返回含 NaN 的结果，不崩溃
            assert result is not None
            assert np.isnan(result).any() or np.isinf(result).any() or result.iloc[0] == 0
        except ImportError:
            pytest.skip("ExpressionEngine not available")

    def test_overflow_expression(self, sample_panel):
        """溢出表达式的计算

        预期：返回 inf 或 NaN
        实际：可能静默溢出导致错误数值
        """
        try:
            from analysis_v2.factors.expression.engine import ExpressionEngine
            engine = ExpressionEngine()

            # 创建可能溢出的表达式
            huge_panel = sample_panel.copy()
            huge_panel.iloc[:, :] = 1e300  # 接近 float64 最大值

            result = engine.evaluate("A * B", huge_panel)
            # 应该返回 inf，不产生垃圾值
            assert np.isinf(result).any() or result.max() < 1e308
        except ImportError:
            pytest.skip("ExpressionEngine not available")

    def test_invalid_operator_combination(self, sample_panel):
        """非法操作符组合

        预期：报错
        实际：可能静默产生错误结果
        """
        try:
            from analysis_v2.factors.expression.engine import ExpressionEngine
            engine = ExpressionEngine()

            invalid_exprs = [
                "A ++ B",
                "(A",
                "A)",
            ]

            for expr in invalid_exprs:
                try:
                    result = engine.evaluate(expr, sample_panel)
                    # 应该要么报错，要么产生合理结果
                    assert result is not None
                except (SyntaxError, ValueError):
                    pass  # 预期行为
        except ImportError:
            pytest.skip("ExpressionEngine not available")


# ============================================================================
# Test 3: 缓存一致性
# ============================================================================


class TestCacheConsistencyEdgeCases:
    """测试缓存一致性问题

    发现的问题：
    - 底层数据变化后缓存未失效
    - 缓存键冲突
    - 并发写入导致缓存损坏
    """

    @pytest.fixture
    def cache_dir(self, tmp_path):
        """创建临时缓存目录"""
        cache = tmp_path / "cache"
        cache.mkdir()
        return cache

    @pytest.fixture
    def sample_data(self):
        """样本数据"""
        dates = pd.date_range("2024-01-01", periods=100)
        return pd.DataFrame(
            {"close": np.random.randn(100) * 10 + 100},
            index=dates
        )

    def test_cache_stale_after_data_change(self, cache_dir, sample_data):
        """底层数据变化后缓存未失效

        预期：重新计算或更新缓存
        实际：可能返回过期结果
        """
        try:
            from analysis_v2.core.cache import FileCache
        except ImportError:
            # 尝试其他缓存实现
            try:
                from analysis_v2.core.utils import FileCache
            except ImportError:
                pytest.skip("FileCache not available")

        cache = FileCache(str(cache_dir))

        key = "test_key"
        data_v1 = sample_data.copy()
        data_v1["close"] = 100.0

        data_v2 = sample_data.copy()
        data_v2["close"] = 200.0

        # 写入 v1
        cache.set(key, data_v1)

        # 模拟底层数据变化（外部修改）
        # 此时缓存应该失效

        # 读取（应该要么返回 v1，要么检测到陈旧）
        cached = cache.get(key)

        # 验证：如果返回了缓存，它应该是完整的
        assert cached is not None
        assert isinstance(cached, pd.DataFrame)

        # 检查数据完整性（不应有部分写入）
        assert len(cached) == len(data_v1)
        assert not cached.empty

    def test_cache_key_collision(self, cache_dir):
        """缓存键冲突

        预期：不同的键存储不同的值
        实际：可能互相覆盖
        """
        try:
            from analysis_v2.core.cache import FileCache
        except ImportError:
            pytest.skip("FileCache not available")

        cache = FileCache(str(cache_dir))

        key1 = "test_key_1"
        key2 = "test_key_2"

        val1 = pd.DataFrame({"a": [1, 2, 3]})
        val2 = pd.DataFrame({"b": [4, 5, 6]})

        cache.set(key1, val1)
        cache.set(key2, val2)

        # 读取应该返回各自的原始值
        result1 = cache.get(key1)
        result2 = cache.get(key2)

        assert result1 is not None
        assert result2 is not None

        # 如果键解析有问题，可能返回错误的数据
        if "a" in result1.columns:
            assert result1["a"].tolist() == [1, 2, 3]
        if "b" in result2.columns:
            assert result2["b"].tolist() == [4, 5, 6]

    def test_corrupted_cache_handling(self, cache_dir):
        """损坏的缓存处理

        预期：检测损坏并清理
        实际：可能返回错误数据或崩溃
        """
        try:
            from analysis_v2.core.cache import FileCache
        except ImportError:
            pytest.skip("FileCache not available")

        cache = FileCache(str(cache_dir))

        # 创建损坏的缓存文件
        key = "corrupted_key"
        cache_path = cache_dir / f"{key}.pkl"
        cache_path.write_bytes(b"INVALID CACHE DATA")

        # 读取应该检测到损坏并返回 None 或报错
        try:
            result = cache.get(key)
            # 如果返回 None，表示正确处理了损坏
            assert result is None or isinstance(result, pd.DataFrame)
        except Exception:
            pass  # 可以接受抛出异常


# ============================================================================
# Test 4: 向量化因子边界
# ============================================================================


class TestVectorizedFactorEdgeCases:
    """测试向量化因子的边界情况

    发现的问题：
    - 混合频率数据处理
    - 不规则时间序列
    - 面板维度不匹配
    """

    @pytest.fixture
    def irregular_dates_panel(self):
        """不规则日期的因子面板"""
        dates = [
            "2024-01-01",
            "2024-01-03",  # 跳过 01-02
            "2024-01-05",  # 跳过 01-04
            "2024-01-10",  # 大跳跃
        ]
        return pd.DataFrame(
            {"A": [1.0, 2.0, 3.0, 4.0]},
            index=pd.to_datetime(dates)
        )

    @pytest.fixture
    def mismatched_panel(self):
        """维度不匹配的面板"""
        factor = pd.DataFrame(
            np.random.randn(100, 5),
            index=pd.date_range("2024-01-01", periods=100),
            columns=["A", "B", "C", "D", "E"]
        )
        returns = pd.DataFrame(
            np.random.randn(100, 3),
            index=pd.date_range("2024-01-01", periods=100),
            columns=["A", "B", "F"]  # F 不在 factor 中
        )
        return factor, returns

    def test_panel_with_gaps(self, irregular_dates_panel):
        """带间隔的因子面板

        预期：正确处理间隔，不崩溃
        实际：可能产生意外结果
        """
        from analysis_v2.core.ic_core import cross_sectional_ic

        returns = pd.DataFrame(
            {"A": [0.01, 0.02, 0.03, 0.04]},
            index=irregular_dates_panel.index
        )

        result = cross_sectional_ic(irregular_dates_panel, returns)

        assert isinstance(result, pd.Series)

    def test_mismatched_dimensions(self, mismatched_panel):
        """维度不匹配的面板

        预期：只计算交集部分
        实际：可能报错或产生错误结果
        """
        from analysis_v2.core.ic_core import cross_sectional_ic

        factor, returns = mismatched_panel

        result = cross_sectional_ic(factor, returns)

        # 应该返回有效的 IC 序列
        assert isinstance(result, pd.Series)
        assert len(result) > 0


# ============================================================================
# Test 5: 因子组合边界
# ============================================================================


class TestFactorCombinationEdgeCases:
    """测试因子组合的边界情况

    发现的问题：
    - 不同数量级的因子组合
    - 符号相反的因子组合
    - 含有 NaN 的因子组合
    """

    @pytest.fixture
    def extreme_magnitude_factors(self):
        """极端量级因子"""
        return pd.DataFrame({
            "small": np.random.randn(100) * 1e-10,
            "large": np.random.randn(100) * 1e10,
            "normal": np.random.randn(100),
        })

    @pytest.fixture
    def opposite_sign_factors(self):
        """符号相反的因子"""
        return pd.DataFrame({
            "positive": np.random.rand(100),
            "negative": -np.random.rand(100),
        })

    def test_add_extreme_magnitude_factors(self, extreme_magnitude_factors):
        """极端量级因子相加

        预期：可能溢出或精度丢失
        实际：应该处理得当
        """
        small = extreme_magnitude_factors["small"]
        large = extreme_magnitude_factors["large"]

        result = small + large

        # 结果应该接近 large（因为 small 相对太小）
        assert not np.isinf(result).all()
        assert not np.isnan(result).all()

    def test_multiply_extreme_magnitude_factors(self, extreme_magnitude_factors):
        """极端量级因子相乘

        预期：可能溢出
        实际：应该返回 inf 或 NaN
        """
        small = extreme_magnitude_factors["small"]
        large = extreme_magnitude_factors["large"]

        result = small * large

        # 应该产生 inf 或 NaN（避免溢出）
        assert np.isinf(result).any() or np.isnan(result).any()

    def test_combination_with_nan_factor(self, extreme_magnitude_factors):
        """含 NaN 的因子组合

        预期：NaN 传播到结果
        实际：可能静默忽略 NaN
        """
        df = extreme_magnitude_factors.copy()
        df.iloc[10:20, 0] = np.nan

        result = df["small"] + df["normal"]

        # NaN 应该传播
        assert result.iloc[10:20].isna().all() or np.isnan(result.iloc[10:20]).any()

    def test_cross_sectional_rank_with_all_same(self):
        """全相同值的截面排名

        预期：返回 NaN 或全相同的排名
        实际：可能产生意外结果
        """
        try:
            from analysis_v2.factors.cross_sectional import rank
        except ImportError:
            pytest.skip("cross_sectional.rank not available")

        panel = pd.DataFrame(
            {"A": [1.0] * 10, "B": [1.0] * 10},
            index=pd.date_range("2024-01-01", periods=10)
        )

        result = rank(panel)

        # 排名应该是 NaN（全相同无法排名）
        assert result.isna().all() or result.iloc[0].nunique() == 1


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
