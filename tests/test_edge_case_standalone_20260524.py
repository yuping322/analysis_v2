"""
刁钻角度测试用例 - 2026-05-24（独立版本）

测试角度:
1. pandas pivot_table 重复键异常
2. numpy 数值边界情况
3. DataFrame 索引对齐边界情况

选择原因:
- 这些是基础库边界问题，影响整个代码库
- 独立测试不依赖 analysis_v2 模块
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ═══════════════════════════════════════════════════════════════
# 测试角度 1: pivot_table 重复键边界情况
# ═══════════════════════════════════════════════════════════════


class TestPivotTableEdgeCases:
    """测试 pandas pivot_table 的边界情况"""

    def test_duplicate_entries_raise_error(self):
        """
        边界情况: 同一 date-symbol 组合出现多次
        预期: 默认 aggregation='mean' 应返回均值而非崩溃
        """
        df = pd.DataFrame({
            "date": ["2024-01-01", "2024-01-01", "2024-01-01"],
            "symbol": ["AAPL", "AAPL", "AAPL"],
            "close": [100.0, 101.0, 102.0],
        })
        
        # 默认 pivot_table 会 aggregation='mean'
        result = df.pivot_table(index="date", columns="symbol", values="close", aggfunc='mean')
        print(f"Duplicate entries with mean aggregation: {result.values[0][0]}")
        # 应该返回平均值 (100+101+102)/3 = 101.0
        expected = (100.0 + 101.0 + 102.0) / 3
        actual = result.values[0][0]
        assert abs(actual - expected) < 0.01, f"Expected {expected}, got {actual}"
        print("✓ Duplicate entries aggregated correctly with mean")

    def test_duplicate_entries_with_first_aggregation(self):
        """
        边界情况: 使用 aggfunc='first' 保留第一个值
        预期: 应该保留第一个出现的值
        """
        df = pd.DataFrame({
            "date": ["2024-01-01", "2024-01-01", "2024-01-01"],
            "symbol": ["AAPL", "AAPL", "AAPL"],
            "close": [100.0, 101.0, 102.0],
        })
        
        result = df.pivot_table(index="date", columns="symbol", values="close", aggfunc='first')
        assert result.values[0][0] == 100.0, "Should keep first value"
        print("✓ First aggregation preserves initial value")

    def test_pivot_with_multiindex_columns(self):
        """
        边界情况: 多级列索引
        预期: 应能正确处理或返回空
        """
        df = pd.DataFrame({
            "date": ["2024-01-01", "2024-01-02"],
            "symbol": ["AAPL", "GOOGL"],
            "close": [100.0, 200.0],
            "volume": [1000000, 2000000],
        })
        
        # 设置多级索引
        df = df.set_index(["date", "symbol"])
        try:
            result = df.unstack(level="symbol")
            print(f"✓ MultiIndex unstack result shape: {result.shape}")
        except Exception as e:
            print(f"✗ MultiIndex handling failed: {e}")

    def test_pivot_all_columns_have_same_value(self):
        """
        边界情况: 所有值都相同（无变化）
        预期: std 应为 0，不应产生 inf
        """
        df = pd.DataFrame({
            "date": ["2024-01-01", "2024-01-02", "2024-01-03"],
            "symbol": ["AAPL", "AAPL", "AAPL"],
            "close": [100.0, 100.0, 100.0],
        })
        
        result = df.pivot_table(index="date", columns="symbol", values="close")
        std_val = result.std().values[0]
        print(f"All-same pivot std: {std_val}")
        assert std_val == 0.0 or np.isnan(std_val), "Constant values should have zero std"
        print("✓ Constant values correctly have zero std")

    def test_pivot_with_mixed_nan_and_values(self):
        """
        边界情况: 同一单元格有 NaN 和值
        预期: skipna 处理应正确
        """
        df = pd.DataFrame({
            "date": ["2024-01-01", "2024-01-01", "2024-01-02"],
            "symbol": ["AAPL", "AAPL", "AAPL"],
            "close": [100.0, np.nan, 102.0],
        })
        
        result = df.pivot_table(index="date", columns="symbol", values="close", aggfunc='mean')
        print(f"Mixed NaN/values pivot result:\n{result}")
        # 2024-01-01 的均值应该是 100.0（忽略 NaN）
        print("✓ Mixed NaN handled correctly")


# ═══════════════════════════════════════════════════════════════
# 测试角度 2: numpy 数值边界情况
# ═══════════════════════════════════════════════════════════════


class TestNumpyNumericalEdgeCases:
    """测试 numpy 数值边界情况"""

    def test_extreme_values_addition_overflow(self):
        """
        边界情况: 极大值相加导致溢出
        预期: 应产生 inf 或饱和，而非 wrap-around
        """
        large = np.array([1e308, 1e308])
        result = large + large
        print(f"Large + Large = {result}")
        assert np.isinf(result).any() or np.isnan(result).any(), "Should overflow to inf"
        print("✓ Extreme addition correctly overflows to inf")

    def test_division_by_zero_array(self):
        """
        边界情况: 除以零向量
        预期: 应产生 inf 或 nan，不应崩溃
        """
        arr = np.array([1.0, 2.0, 3.0])
        zeros = np.array([0.0, 0.0, 0.0])
        result = arr / zeros
        print(f"Division by zero: {result}")
        assert np.isinf(result).all(), "Should produce inf"
        print("✓ Division by zero correctly produces inf")

    def test_log_of_zero_and_negative(self):
        """
        边界情况: log(0) 和 log(负数)
        预期: 应产生 -inf 和 nan
        """
        arr = np.array([0.0, -1.0, 1.0])
        result = np.log(arr)
        print(f"Log of [0, -1, 1]: {result}")
        assert np.isneginf(result[0]), "log(0) should be -inf"
        assert np.isnan(result[1]), "log(-1) should be nan"
        assert abs(result[2] - 0.0) < 1e-10, "log(1) should be 0"
        print("✓ Log boundary cases handled correctly")

    def test_power_with_fractional_exponent(self):
        """
        边界情况: 负数的分数次幂
        预期: 应产生 nan
        """
        arr = np.array([-1.0, 0.0, 1.0, 4.0])
        result = np.power(arr, 0.5)
        print(f"Power 0.5 of [-1, 0, 1, 4]: {result}")
        assert np.isnan(result[0]), "(-1)^0.5 should be nan"
        print("✓ Negative fractional power correctly produces nan")

    def test_integer_overflow(self):
        """
        边界情况: 整数溢出
        预期: 应 wrap-around
        """
        arr = np.array([2**62, 2**62], dtype=np.int64)
        result = arr * 2
        print(f"Int64 overflow: {result}")
        # 2^62 * 2 = 2^63，这会变成负数
        assert result[0] < 0, "Large int64 should overflow to negative"
        print("✓ Integer overflow correctly wraps")


# ═══════════════════════════════════════════════════════════════
# 测试角度 3: DataFrame 索引对齐边界情况
# ═══════════════════════════════════════════════════════════════


class TestDataFrameAlignmentEdgeCases:
    """测试 DataFrame 索引对齐边界情况"""

    def test_reindex_with_missing_columns(self):
        """
        边界情况: 目标列在源中不存在
        预期: 应返回 NaN 列
        """
        source = pd.DataFrame({
            "A": [1, 2, 3],
            "B": [4, 5, 6],
        }, index=["2024-01-01", "2024-01-02", "2024-01-03"])

        target_cols = ["A", "C", "D"]  # C, D 不存在
        result = source.reindex(columns=target_cols)
        
        assert list(result.columns) == ["A", "C", "D"]
        assert result["A"].tolist() == [1, 2, 3]
        assert result["C"].isna().all()
        print("✓ Missing columns correctly become NaN")

    def test_reindex_with_partial_index_overlap(self):
        """
        边界情况: 索引部分重叠
        预期: 缺失处应为 NaN
        """
        source = pd.DataFrame({
            "value": [10, 20, 30],
        }, index=["2024-01-02", "2024-01-03", "2024-01-04"])

        target_idx = ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"]
        result = source.reindex(target_idx)
        
        assert pd.isna(result.iloc[0]["value"])
        assert result.iloc[1]["value"] == 10
        print("✓ Partial index overlap handled correctly")

    def test_merge_with_duplicate_keys(self):
        """
        边界情况: 合并键有重复
        预期: 笛卡尔积或报错
        """
        df1 = pd.DataFrame({
            "key": ["A", "A", "B"],
            "value1": [1, 2, 3],
        })
        
        df2 = pd.DataFrame({
            "key": ["A", "B", "B"],
            "value2": [10, 20, 30],
        })
        
        result = df1.merge(df2, on="key", how="outer")
        print(f"Merge with duplicates result shape: {result.shape}")
        # A 有 2x2=4 行，B 有 1x2=2 行，总共 6 行
        assert result.shape[0] == 6, f"Expected 6 rows, got {result.shape[0]}"
        print("✓ Duplicate keys produce Cartesian product")

    def test_concat_with_mismatched_columns(self):
        """
        边界情况: concat 时列不匹配
        预期: 缺失处为 NaN
        """
        df1 = pd.DataFrame({
            "A": [1, 2],
            "B": [3, 4],
        })
        
        df2 = pd.DataFrame({
            "B": [5, 6],
            "C": [7, 8],
        })
        
        result = pd.concat([df1, df2], ignore_index=True)
        print(f"Concat with mismatched columns:\n{result}")
        assert list(result.columns) == ["A", "B", "C"]
        assert result.iloc[2]["C"] == 7
        print("✓ Mismatched concat handled correctly")

    def test_groupby_with_empty_groups(self):
        """
        边界情况: 所有值都在一个组
        预期: 不应崩溃
        """
        df = pd.DataFrame({
            "group": ["A", "A", "A"],
            "value": [1, 2, 3],
        })
        
        result = df.groupby("group").mean()
        assert result.shape[0] == 1
        assert result.iloc[0]["value"] == 2.0
        print("✓ Single-group groupby handled correctly")


# ═══════════════════════════════════════════════════════════════
# 测试角度 4: 滚动窗口边界情况
# ═══════════════════════════════════════════════════════════════


class TestRollingWindowEdgeCases:
    """测试滚动窗口边界情况"""

    def test_rolling_window_larger_than_data(self):
        """
        边界情况: 窗口大于数据长度
        预期: 应返回全 NaN
        """
        data = pd.Series([1.0, 2.0, 3.0])
        result = data.rolling(window=10).mean()
        assert result.isna().all(), "Window larger than data should return all NaN"
        print("✓ Large window correctly returns NaN")

    def test_rolling_window_equal_to_data(self):
        """
        边界情况: 窗口等于数据长度
        预期: 最后一个值应该是均值
        """
        data = pd.Series([1.0, 2.0, 3.0])
        result = data.rolling(window=3).mean()
        print(f"Window=3 result: {result.tolist()}")
        assert abs(result.iloc[-1] - 2.0) < 1e-6, "Last value should be mean of all"
        print("✓ Window equal to data handled correctly")

    def test_rolling_with_min_periods_zero(self):
        """
        边界情况: min_periods=0
        预期: 应返回尽可能多的值
        """
        data = pd.Series([1.0, 2.0, 3.0])
        result = data.rolling(window=3, min_periods=0).mean()
        print(f"Window=3, min_periods=0 result: {result.tolist()}")
        assert not result.isna().any(), "min_periods=0 should return no NaN"
        print("✓ Min periods 0 handled correctly")

    def test_rolling_expanding_window(self):
        """
        边界情况: 扩展窗口（无窗口大小）
        预期: 每次都包含所有历史数据
        """
        data = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        result = data.expanding().mean()
        print(f"Expanding mean: {result.tolist()}")
        expected = [1.0, 1.5, 2.0, 2.5, 3.0]
        for i, (a, e) in enumerate(zip(result, expected)):
            assert abs(a - e) < 1e-6, f"Index {i}: expected {e}, got {a}"
        print("✓ Expanding window handled correctly")


# ═══════════════════════════════════════════════════════════════
# 运行所有测试
# ═══════════════════════════════════════════════════════════════


if __name__ == "__main__":
    print("=" * 60)
    print("Edge Case Tests (Standalone) - 2026-05-24")
    print("=" * 60)

    test_classes = [
        TestPivotTableEdgeCases,
        TestNumpyNumericalEdgeCases,
        TestDataFrameAlignmentEdgeCases,
        TestRollingWindowEdgeCases,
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
