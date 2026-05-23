"""刁钻角度边界测试 - 因子计算的极值边界情况

测试目标：
1. 因子计算在空数据/极小数据场景的处理
2. 数值溢出场景（连续涨跌停后的因子计算）
3. 除零场景的处理

角度选择：
- 极小数据集是量化系统的常见边界情况，容易触发未处理的 edge case
- 连续涨跌停会产生极端数值，测试数值稳定性
- 除零是数学运算的经典边界情况

发现的 BUG：
1. BUG-A: 空数据 SMA 返回 RangeIndex 而不是保持 DatetimeIndex
2. BUG-B: SMA 窗口大于数据行数时直接返回原值而不是 NaN
3. 某些测试因 ImportError 跳过（FactorCache API 不匹配）
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


# ============================================================================
# 测试角度 1：空数据/极小数据场景
# ============================================================================

class TestEmptyAndMinimalData:
    """极小数据集场景测试 - 0行、1行、2行数据"""

    @pytest.fixture
    def empty_df(self):
        """空 DataFrame"""
        return pd.DataFrame({
            "open": pd.Series(dtype=float),
            "high": pd.Series(dtype=float),
            "low": pd.Series(dtype=float),
            "close": pd.Series(dtype=float),
            "volume": pd.Series(dtype=float),
        })

    @pytest.fixture
    def one_row_df(self):
        """只有 1 行数据的 DataFrame"""
        dates = pd.date_range("2024-01-01", periods=1, freq="D")
        return pd.DataFrame({
            "open": [100.0],
            "high": [101.0],
            "low": [99.0],
            "close": [100.5],
            "volume": [1000000],
        }, index=dates)

    @pytest.fixture
    def two_row_df(self):
        """只有 2 行数据的 DataFrame"""
        dates = pd.date_range("2024-01-01", periods=2, freq="D")
        return pd.DataFrame({
            "open": [100.0, 101.0],
            "high": [101.0, 102.0],
            "low": [99.0, 100.0],
            "close": [100.5, 101.5],
            "volume": [1000000, 1100000],
        }, index=dates)

    def test_empty_data_sma_should_return_empty_series(self, empty_df):
        """【BUG TEST】SMA 在空数据时应返回空 Series，保持索引类型
        
        当前行为：返回 RangeIndex 而不是保持 DatetimeIndex
        预期行为：索引类型应保持为 DatetimeIndex
        """
        from analysis_v2.factors.expression.evaluator import evaluate_expression

        result = evaluate_expression("SMA(CLOSE, 5)", empty_df)
        
        assert len(result) == 0, f"Expected empty Series, got {len(result)} rows"
        
        is_datetime = isinstance(result.index, pd.DatetimeIndex)
        if not is_datetime:
            pytest.fail(f"BUG-A: Empty data SMA returns RangeIndex instead of DatetimeIndex. Got {type(result.index)}")

    def test_one_row_data_sma_window_larger_than_data(self, one_row_df):
        """【BUG TEST】SMA 窗口大于数据行数时的行为
        
        当前行为：SMA(5) 在 1 行数据上直接返回原值 [100.5]
        预期行为：窗口大于数据量时应返回 NaN
        """
        from analysis_v2.factors.expression.evaluator import evaluate_expression

        result = evaluate_expression("SMA(CLOSE, 5)", one_row_df)
        
        if not result.isna().all() and len(result) != 0:
            pytest.fail(f"BUG-B: SMA(5) on 1-row data should return NaN, but got {result.values}")

    def test_two_row_data_stddev_calculations(self, two_row_df):
        """【边界测试】2行数据计算标准差"""
        from analysis_v2.factors.expression.evaluator import evaluate_expression

        result = evaluate_expression("STD(CLOSE, 2)", two_row_df)
        
        assert len(result) == 2, f"Expected 2 rows, got {len(result)}"
        # 第一个值应该是 NaN (no prior data)
        if not pd.isna(result.iloc[0]):
            pytest.fail(f"First STD(2) value should be NaN, got {result.iloc[0]}")

    def test_empty_data_volume_zeros_check(self, empty_df):
        """【边界测试】空数据的成交量处理"""
        from analysis_v2.factors.expression.evaluator import evaluate_expression

        result = evaluate_expression("VOLUME", empty_df)
        assert len(result) == 0

    def test_one_row_data_division_by_volume(self, one_row_df):
        """【边界测试】单行数据时除以成交量的表达式"""
        from analysis_v2.factors.expression.evaluator import evaluate_expression

        result = evaluate_expression("CLOSE / VOLUME", one_row_df)
        assert len(result) == 1
        assert not np.isinf(result.iloc[0]), "Should not be inf"


# ============================================================================
# 测试角度 2：数值溢出场景（连续涨跌停）
# ============================================================================

class TestNumericalOverflow:
    """数值溢出场景测试 - 连续涨跌停后的因子计算"""

    @pytest.fixture
    def limit_up_data(self):
        """模拟连续涨停 10 天的数据"""
        dates = pd.date_range("2024-01-01", periods=15, freq="D")
        prices = [10.0]
        for i in range(14):
            if i < 10:
                prices.append(prices[-1] * 1.1)
            else:
                prices.append(prices[-1] * 1.001)
        return pd.DataFrame({
            "open": prices,
            "high": [p * 1.01 for p in prices],
            "low": [p * 0.99 for p in prices],
            "close": prices,
            "volume": [1000000] * 15,
        }, index=dates)

    def test_limit_up_volume_ratio_calculation(self, limit_up_data):
        """【边界测试】连续涨停后计算 (close - open) / volume"""
        from analysis_v2.factors.expression.evaluator import evaluate_expression

        result = evaluate_expression("(CLOSE - OPEN) / VOLUME", limit_up_data)
        
        has_inf = np.isinf(result).any()
        if has_inf:
            pytest.fail(f"BUG: Numerical overflow - inf values: {result[~result.isna()].tail(5).values}")

    def test_zero_volume_division(self):
        """【BUG TEST】成交为 0 时的除法处理"""
        dates = pd.date_range("2024-01-01", periods=5, freq="D")
        df = pd.DataFrame({
            "open": [100.0, 101.0, 102.0, 103.0, 104.0],
            "high": [101.0, 102.0, 103.0, 104.0, 105.0],
            "low": [99.0, 100.0, 101.0, 102.0, 103.0],
            "close": [100.5, 101.5, 102.5, 103.5, 104.5],
            "volume": [0, 0, 0, 1000, 1000],
        }, index=dates)

        from analysis_v2.factors.expression.evaluator import evaluate_expression

        result = evaluate_expression("CLOSE / VOLUME", df)
        inf_count = np.isinf(result).sum()
        if inf_count > 0:
            pytest.fail(f"BUG: Division by zero produced inf values: {result.values}")

    def test_negative_close_price_edge_case(self):
        """【边界测试】负价格处理"""
        dates = pd.date_range("2024-01-01", periods=5, freq="D")
        df = pd.DataFrame({
            "open": [100.0, -50.0, 50.0, -1.0, 1.0],
            "high": [101.0, 0.0, 51.0, 0.0, 2.0],
            "low": [99.0, -51.0, 49.0, -2.0, 0.5],
            "close": [100.5, -49.0, 50.5, -0.5, 1.5],
            "volume": [1000, 1000, 1000, 1000, 1000],
        }, index=dates)

        from analysis_v2.factors.expression.evaluator import evaluate_expression

        result = evaluate_expression("CLOSE", df)
        assert len(result) == 5


# ============================================================================
# 测试角度 3：数据类型污染
# ============================================================================

class TestDataTypePollution:
    """数据类型污染场景测试"""

    def test_string_instead_of_numeric(self):
        """【边界测试】传入字符串而非数字列"""
        dates = pd.date_range("2024-01-01", periods=5, freq="D")
        df = pd.DataFrame({
            "open": ["100.0", "101.0", "102.0", "103.0", "104.0"],
            "high": [101.0, 102.0, 103.0, 104.0, 105.0],
            "low": [99.0, 100.0, 101.0, 102.0, 103.0],
            "close": [100.5, 101.5, 102.5, 103.5, 104.5],
            "volume": [1000, 1000, 1000, 1000, 1000],
        }, index=dates)

        from analysis_v2.factors.expression.evaluator import evaluate_expression

        try:
            result = evaluate_expression("CLOSE * 2", df)
            if not pd.api.types.is_numeric_dtype(result):
                pytest.fail(f"BUG: String column produced non-numeric result: {result.dtype}")
        except (TypeError, ValueError):
            pass

    def test_mixed_boolean_in_calculations(self):
        """【边界测试】布尔值混入计算"""
        dates = pd.date_range("2024-01-01", periods=5, freq="D")
        df = pd.DataFrame({
            "open": [100.0, 101.0, 102.0, 103.0, 104.0],
            "high": [101.0, 102.0, 103.0, 104.0, 105.0],
            "low": [99.0, 100.0, 101.0, 102.0, 103.0],
            "close": [100.5, 101.5, 102.5, 103.5, 104.5],
            "volume": [True, False, True, False, True],
        }, index=dates)

        from analysis_v2.factors.expression.evaluator import evaluate_expression

        try:
            result = evaluate_expression("CLOSE * VOLUME", df)
            if result.isna().all():
                pytest.fail("BUG: Boolean column caused all NaN results")
        except Exception as e:
            pytest.fail(f"BUG: Boolean column caused crash: {e}")


# ============================================================================
# 测试角度 4：索引异常场景
# ============================================================================

class TestIndexAnomalies:
    """索引异常场景测试"""

    def test_non_datetime_index(self):
        """【边界测试】使用非日期索引"""
        df = pd.DataFrame({
            "open": [100.0, 101.0, 102.0],
            "high": [101.0, 102.0, 103.0],
            "low": [99.0, 100.0, 101.0],
            "close": [100.5, 101.5, 102.5],
            "volume": [1000, 1000, 1000],
        }, index=[1, 2, 3])

        from analysis_v2.factors.expression.evaluator import evaluate_expression

        try:
            result = evaluate_expression("CLOSE", df)
        except Exception as e:
            pytest.fail(f"BUG: Non-DatetimeIndex caused crash: {e}")

    def test_duplicate_index(self):
        """【边界测试】重复的索引值"""
        dates = pd.date_range("2024-01-01", periods=3, freq="D")
        df = pd.DataFrame({
            "open": [100.0, 101.0, 102.0],
            "high": [101.0, 102.0, 103.0],
            "low": [99.0, 100.0, 101.0],
            "close": [100.5, 101.5, 102.5],
            "volume": [1000, 1000, 1000],
        }, index=[dates[0], dates[0], dates[1]])

        from analysis_v2.factors.expression.evaluator import evaluate_expression

        result = evaluate_expression("CLOSE", df)
        assert len(result) == 3
        assert result.index[0] == result.index[1]

    def test_misordered_index(self):
        """【边界测试】乱序索引"""
        dates = pd.date_range("2024-01-01", periods=5, freq="D")
        df = pd.DataFrame({
            "open": [100.0, 101.0, 102.0, 103.0, 104.0],
            "high": [101.0, 102.0, 103.0, 104.0, 105.0],
            "low": [99.0, 100.0, 101.0, 102.0, 103.0],
            "close": [100.5, 101.5, 102.5, 103.5, 104.5],
            "volume": [1000, 1000, 1000, 1000, 1000],
        }, index=[dates[2], dates[0], dates[4], dates[1], dates[3]])

        from analysis_v2.factors.expression.evaluator import evaluate_expression

        result = evaluate_expression("CLOSE", df)
        assert len(result) == 5
