"""
边缘测试用例 - 2026-05-23

测试角度:
1. evaluation/data.py - build_factor_panel MultiIndex columns 边界情况
2. evaluation/quality_gate.py - quantize_factor zero_aware 极端数据
3. signals/divergence.py - _find_local_extrema 异常数据处理
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


# ═══════════════════════════════════════════════════════════════
# 测试角度 1: evaluation/data.py - build_factor_panel 边界情况
# ═══════════════════════════════════════════════════════════════


class TestBuildFactorPanelEdgeCases:
    """测试 build_factor_panel 对各种异常输入的处理"""

    def test_empty_dataframe_with_multiindex_columns(self):
        """
        边界情况: DataFrame 有 MultiIndex columns 但为空
        预期: 应正确处理空 DataFrame，不应崩溃
        """
        from analysis_v2.evaluation.data import build_factor_panel

        # 创建一个有 MultiIndex columns 但为空行为的 DataFrame
        columns = pd.MultiIndex.from_tuples(
            [("factor1", "000001.SZ"), ("factor1", "000002.SZ")],
            names=["factor", "symbol"],
        )
        df = pd.DataFrame(columns=columns)
        df.index.name = "date"

        # 这个测试的目的是让代码在处理空 MultiIndex DataFrame 时可能出错
        result = build_factor_panel(df, factor_name="factor1")
        assert isinstance(result, pd.DataFrame)
        assert result.empty

    def test_dict_with_missing_factor_name(self):
        """
        边界情况: 传入 dict 但 factor_name 不存在于 dict 中
        预期: 应抛出 KeyError 而不是其他异常
        """
        from analysis_v2.evaluation.data import build_factor_panel

        data = {"alpha1": pd.DataFrame({"000001.SZ": [1.0]})}

        with pytest.raises(KeyError) as exc_info:
            build_factor_panel(data, factor_name="nonexistent_factor")

        # 确保错误信息清晰指出缺失的因子
        assert "nonexistent_factor" in str(exc_info.value).lower() or "not found" in str(exc_info.value).lower()

    def test_dataframe_column_levels_unsupported(self):
        """
        边界情况: DataFrame column levels 既不是 1 也不是 2
        预期: 应抛出 ValueError
        """
        from analysis_v2.evaluation.data import build_factor_panel

        # 创建一个 3 层 MultiIndex columns 的 DataFrame
        columns = pd.MultiIndex.from_tuples(
            [
                ("level1", "level2", "000001.SZ"),
                ("level1", "level2", "000002.SZ"),
            ],
            names=["a", "b", "c"],
        )
        df = pd.DataFrame([[1.0, 2.0]], columns=columns)

        with pytest.raises(ValueError) as exc_info:
            build_factor_panel(df)

        assert "column" in str(exc_info.value).lower() or "level" in str(exc_info.value).lower()

    def test_dict_with_none_factor(self):
        """
        边界情况: dict 中目标 factor 值为 None
        预期: 应抛出 KeyError，说明 None 值不等于 KeyError
        """
        from analysis_v2.evaluation.data import build_factor_panel

        data = {"factor1": None, "factor2": pd.DataFrame({"000001.SZ": [1.0]})}

        # .get() 返回 None，但 factor_name 存在于 dict 中
        # build_factor_panel 内部调用 .get()，返回 None 后会触发其他错误
        # 这个测试检查代码是否正确区分"不存在"和"值为 None"
        result = data.get("factor1")
        assert result is None

        # 实际上 build_factor_panel 会对 None 调用 .get(factor_name) 并期望得到 DataFrame
        # 这会引发 AttributeError 而不是 KeyError - 这是潜在的 bug
        try:
            build_factor_panel(data, factor_name="factor1")
            pytest.fail("Should have raised an error for None value")
        except (KeyError, AttributeError, TypeError):
            # 这些都是可接受的错误类型，因为 None 值不是有效的因子数据
            pass


# ═══════════════════════════════════════════════════════════════
# 测试角度 2: evaluation/quality_gate.py - quantize_factor 极端情况
# ═══════════════════════════════════════════════════════════════


class TestQuantizeFactorEdgeCases:
    """测试 quantize_factor 对极端分位数情况的处理"""

    def test_zero_aware_all_positive_data(self):
        """
        边界情况: zero_aware=True 但数据全部为正数
        预期: 应正确处理，不应崩溃或产生无效分位
        """
        from analysis_v2.evaluation.quality_gate import quantize_factor

        # 全部正数数据
        df = pd.DataFrame(
            {
                "000001.SZ": [1.0, 2.0, 3.0, 4.0, 5.0],
                "000002.SZ": [1.5, 2.5, 3.5, 4.5, 5.5],
            },
            index=pd.date_range("2024-01-01", periods=5),
        )

        result = quantize_factor(df, quantiles=5, zero_aware=True)
        assert result.shape == df.shape
        # 所有值都应该是有效的分位数 (1-5)
        assert result.min().min() >= 1
        assert result.max().max() <= 5

    def test_zero_aware_all_negative_data(self):
        """
        边界情况: zero_aware=True 但数据全部为负数
        预期: 应正确处理，不应崩溃
        """
        from analysis_v2.evaluation.quality_gate import quantize_factor

        # 全部负数数据
        df = pd.DataFrame(
            {
                "000001.SZ": [-5.0, -4.0, -3.0, -2.0, -1.0],
                "000002.SZ": [-5.5, -4.5, -3.5, -2.5, -1.5],
            },
            index=pd.date_range("2024-01-01", periods=5),
        )

        result = quantize_factor(df, quantiles=5, zero_aware=True)
        assert result.shape == df.shape
        # 所有值都应该是有效的分位数 (1-5)
        assert result.min().min() >= 1
        assert result.max().max() <= 5

    def test_zero_aware_all_zero_data(self):
        """
        边界情况: zero_aware=True 且数据全为 0
        预期: 可能产生 NaN 或错误，这是正常的边界行为
        """
        from analysis_v2.evaluation.quality_gate import quantize_factor

        df = pd.DataFrame(
            {
                "000001.SZ": [0.0, 0.0, 0.0, 0.0, 0.0],
                "000002.SZ": [0.0, 0.0, 0.0, 0.0, 0.0],
            },
            index=pd.date_range("2024-01-01", periods=5),
        )

        result = quantize_factor(df, quantiles=5, zero_aware=True)
        # 全 0 数据无法进行分位数切分
        assert isinstance(result, pd.DataFrame)

    def test_quantiles_with_duplicates(self):
        """
        边界情况: 数据中有大量重复值导致 qcut 失败
        预期: 使用 duplicates="drop" 后不应崩溃，但结果可能包含 NaN
        """
        from analysis_v2.evaluation.quality_gate import quantize_factor

        df = pd.DataFrame(
            {
                "000001.SZ": [1.0, 1.0, 1.0, 1.0, 1.0],  # 全部相同
                "000002.SZ": [2.0, 2.0, 2.0, 2.0, 2.0],  # 全部相同
            },
            index=pd.date_range("2024-01-01", periods=5),
        )

        result = quantize_factor(df, quantiles=5, zero_aware=False)
        assert isinstance(result, pd.DataFrame)
        # 结果可能全为 NaN 或全为同一分位数
        assert result.shape == df.shape

    def test_quantize_factor_with_nan_values(self):
        """
        边界情况: 因子数据包含大量 NaN 值
        预期: NaN 值应该被保留而不是被替换或引发错误
        """
        from analysis_v2.evaluation.quality_gate import quantize_factor

        df = pd.DataFrame(
            {
                "000001.SZ": [1.0, np.nan, 3.0, np.nan, 5.0],
                "000002.SZ": [np.nan, 2.0, np.nan, 4.0, np.nan],
            },
            index=pd.date_range("2024-01-01", periods=5),
        )

        result = quantize_factor(df, quantiles=5, zero_aware=False)
        # NaN 位置应该保持 NaN
        assert pd.isna(result.loc["2024-01-02", "000001.SZ"])
        assert pd.isna(result.loc["2024-01-01", "000002.SZ"])


# ═══════════════════════════════════════════════════════════════
# 测试角度 3: signals/divergence.py - _find_local_extrema 异常处理
# ═══════════════════════════════════════════════════════════════


class TestFindLocalExtremaEdgeCases:
    """测试 _find_local_extrema 对异常数据的处理"""

    def test_series_with_infinity(self):
        """
        边界情况: 数据包含正无穷或负无穷
        预期: 可能引发 RuntimeWarning 或产生意外结果
        """
        from analysis_v2.signals.divergence import _find_local_extrema

        s = pd.Series([1.0, 2.0, np.inf, 3.0, 4.0], name="close")

        # 这个测试检查代码是否正确处理无穷大值
        # 不使用 pytest.warns，因为我们需要根据实际行为判断
        try:
            high, low = _find_local_extrema(s, window=3)
            # 检查结果是否为 Series
            assert isinstance(high, pd.Series)
            assert isinstance(low, pd.Series)
            assert len(high) == len(s)
            assert len(low) == len(s)
        except Exception as e:
            # 如果代码因为无穷大值而崩溃，这本身就是一个 bug
            pytest.fail(f"Code crashed with infinity values: {e}")

    def test_series_with_negative_infinity(self):
        """
        边界情况: 数据包含负无穷
        预期: 可能引发 RuntimeWarning 或产生意外结果
        """
        from analysis_v2.signals.divergence import _find_local_extrema

        s = pd.Series([1.0, 2.0, -np.inf, 3.0, 4.0], name="close")

        try:
            high, low = _find_local_extrema(s, window=3)
            assert isinstance(high, pd.Series)
            assert isinstance(low, pd.Series)
        except Exception as e:
            pytest.fail(f"Code crashed with negative infinity: {e}")

    def test_series_all_nan(self):
        """
        边界情况: 序列全部为 NaN
        预期: 应返回全 False 的 Series，而不是崩溃
        """
        from analysis_v2.signals.divergence import _find_local_extrema

        s = pd.Series([np.nan, np.nan, np.nan, np.nan, np.nan], name="close")

        high, low = _find_local_extrema(s, window=3)
        assert isinstance(high, pd.Series)
        assert isinstance(low, pd.Series)
        # 全部 NaN 应该返回全 False
        assert not high.any()
        assert not low.any()

    def test_series_with_nan_at_boundaries(self):
        """
        边界情况: NaN 值出现在序列开始或结束
        预期: 应该正确处理边界 NaN
        """
        from analysis_v2.signals.divergence import _find_local_extrema

        # NaN 在开头
        s1 = pd.Series([np.nan, 1.0, 2.0, 3.0, 4.0], name="close")
        high1, low1 = _find_local_extrema(s1, window=3)
        assert isinstance(high1, pd.Series)

        # NaN 在结尾
        s2 = pd.Series([1.0, 2.0, 3.0, 4.0, np.nan], name="close")
        high2, low2 = _find_local_extrema(s2, window=3)
        assert isinstance(high2, pd.Series)

    def test_window_larger_than_series(self):
        """
        边界情况: window 参数大于序列长度
        预期: 应返回全 False，而不是崩溃
        """
        from analysis_v2.signals.divergence import _find_local_extrema

        s = pd.Series([1.0, 2.0, 3.0], name="close")

        high, low = _find_local_extrema(s, window=10)  # window > len(s)
        assert isinstance(high, pd.Series)
        assert isinstance(low, pd.Series)
        # window 过大应该返回全 False
        assert not high.any()
        assert not low.any()

    def test_series_constant_values(self):
        """
        边界情况: 序列所有值都相同
        预期: _find_local_extrema 内部已有处理: nunique <= 1
        """
        from analysis_v2.signals.divergence import _find_local_extrema

        s = pd.Series([5.0, 5.0, 5.0, 5.0, 5.0], name="close")

        high, low = _find_local_extrema(s, window=3)
        assert isinstance(high, pd.Series)
        assert isinstance(low, pd.Series)
        assert not high.any()
        assert not low.any()

    def test_series_with_extreme_magnitude(self):
        """
        边界情况: 数据值极大或极小（接近浮点数极限）
        预期: 可能引发数值溢出或精度问题
        """
        from analysis_v2.signals.divergence import _find_local_extrema

        s = pd.Series([1e-308, 1e-308, 1e-308, 1e-308, 1e-308], name="close")

        try:
            high, low = _find_local_extrema(s, window=3)
            assert isinstance(high, pd.Series)
            assert isinstance(low, pd.Series)
        except Exception as e:
            pytest.fail(f"Code crashed with extreme small values: {e}")


# ═══════════════════════════════════════════════════════════════
# 额外测试: 组合多个边界条件
# ═══════════════════════════════════════════════════════════════


class TestCrossBoundaryConditions:
    """测试多个边界条件组合的情况"""

    def test_empty_dataframe_quantize(self):
        """
        边界情况: 空 DataFrame 进行分位数处理
        预期: 应返回空 DataFrame，不崩溃
        """
        from analysis_v2.evaluation.quality_gate import quantize_factor

        df = pd.DataFrame()
        result = quantize_factor(df, quantiles=5)
        assert result.empty
        assert isinstance(result, pd.DataFrame)

    def test_single_row_single_column(self):
        """
        边界情况: 只有 1 行 1 列的 DataFrame
        预期: 因子处理和分位数计算可能受限
        """
        from analysis_v2.evaluation.data import build_factor_panel
        from analysis_v2.evaluation.quality_gate import quantize_factor

        df = pd.DataFrame({"000001.SZ": [1.0]}, index=[pd.Timestamp("2024-01-01")])

        # build_factor_panel
        panel = build_factor_panel(df)
        assert panel.shape == (1, 1)

        # quantize_factor - 只有 1 个数据点，无法分 5 份
        result = quantize_factor(df, quantiles=5)
        assert result.shape == df.shape

    def test_duplicate_index_in_factor_panel(self):
        """
        边界情况: 因子 panel 有重复的索引
        预期: 可能导致对齐问题或计算错误
        """
        from analysis_v2.evaluation.data import build_factor_panel

        df = pd.DataFrame(
            {"000001.SZ": [1.0, 2.0], "000002.SZ": [3.0, 4.0]},
            index=[pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-01")],  # 重复索引
        )

        result = build_factor_panel(df)
        # DataFrame 允许重复索引，但下游计算可能出问题
        assert result.shape == (2, 2)
        assert result.index[0] == result.index[1]
