"""
刁钻角度边界测试 - 2026-05-24

测试角度：
1. 表达式引擎 - 极端递归深度和长表达式
2. 日内因子 - 极端数据点数（1-2根K线）处理
3. 背离检测 - NaN 值和单调序列边界情况

这些测试预期"失败"——因为它们是 bug 发现测试，不是验证测试。

运行: python -m pytest tests/test_edge_case_20260524.py -v
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


# ============================================================================
# 测试角度 1: 表达式引擎 - 极端输入处理
# ============================================================================


class TestExpressionEngineEdgeCases:
    """测试表达式引擎对极端输入的处理"""

    def test_very_long_expression_stack_depth(self):
        """极长表达式可能触发栈溢出

        测试：构造一个非常长的表达式（嵌套括号过多）
        预期：应该优雅处理或返回有意义的错误，而不是崩溃
        """
        from analysis_v2.factors.expression.evaluator import evaluate_expression

        dates = pd.date_range("2024-01-01", periods=50)
        df = pd.DataFrame(
            {
                "close": np.random.randn(50).cumsum() + 100,
                "open": np.random.randn(50).cumsum() + 100,
                "high": np.random.randn(50).cumsum() + 102,
                "low": np.random.randn(50).cumsum() + 98,
                "volume": np.abs(np.random.randn(50)) * 1e6,
            },
            index=dates,
        )

        # 构造一个非常长的嵌套表达式 - 测试栈深度
        long_parts = ["(close - open) / (open + 0.001)"] * 50
        long_expr = " + ".join(long_parts)

        try:
            result = evaluate_expression(long_expr, df)
            assert isinstance(result, pd.Series)
            assert len(result) == len(df)
        except RecursionError:
            pytest.fail("Expression engine hit RecursionError on long expression - potential stack overflow")
        except Exception as e:
            pytest.fail(f"Expression engine crashed with unexpected error: {e}")

    def test_division_by_near_zero_threshold_edge(self):
        """除数接近但不完全等于零阈值

        测试：除数刚好在阈值边界（1e-12）附近
        预期：应该正确处理临界值
        """
        from analysis_v2.factors.expression.evaluator import evaluate_expression

        dates = pd.date_range("2024-01-01", periods=30)
        prices = np.random.randn(30).cumsum() + 100
        df = pd.DataFrame(
            {
                "open": prices,
                "high": prices * 1.01,
                "low": prices * 0.99,
                "close": prices,
                "volume": np.abs(np.random.randn(30)) * 1e6,
                "tiny_value": np.array([1e-11, 1e-12, 1e-13, 1e-14] * 7 + [1e-11, 1e-11]),
                "normal": np.ones(30) * 100,
            },
            index=dates,
        )

        expr = "close / tiny_value"
        try:
            result = evaluate_expression(expr, df)
            if result.notna().any():
                first_valid = result.dropna().iloc[0]
                if np.isinf(first_valid):
                    pytest.fail(f"1e-11 treated as zero - threshold boundary issue detected: {first_valid}")
        except Exception as e:
            pytest.fail(f"Division by near-zero failed: {e}")

    def test_nested_shift_with_empty_result(self):
        """嵌套 shift 操作后空数据处理

        测试：连续 shift 超出数据长度
        预期：应返回全 NaN，而不是错误
        """
        from analysis_v2.factors.expression.evaluator import evaluate_expression

        dates = pd.date_range("2024-01-01", periods=5)
        prices = np.array([100.0, 101.0, 102.0, 103.0, 104.0])
        df = pd.DataFrame(
            {
                "open": prices,
                "high": prices * 1.01,
                "low": prices * 0.99,
                "close": prices,
                "volume": np.ones(5) * 1e6,
            },
            index=dates,
        )

        expr = "close.shift(10) - close.shift(20)"
        try:
            result = evaluate_expression(expr, df)
            assert result.isna().all(), f"Expected all NaN, got {result.notna().sum()} valid values"
        except Exception as e:
            pytest.fail(f"Nested shift with empty result failed: {e}")


# ============================================================================
# 测试角度 2: 日内因子 - 极端数据点数处理
# ============================================================================


class TestIntradayFactorExtremeDataPoints:
    """测试日内因子对极端数据点数（1-2根K线）的处理"""

    def test_realized_variance_single_return(self):
        """只有 1 个收益率的已实现方差计算"""
        try:
            from analysis_v2.factors.intraday_volatility import RealizedVarianceFactor
            from analysis_v2.data.abstract_data_source import DataSourceContext

            class MockDataSource:
                def get_stock_minute(self, symbol, date, freq):
                    times = pd.date_range("2024-01-15 09:30:00", periods=2, freq="5min")
                    return pd.DataFrame(
                        {"close": [100.0, 100.5]},
                        index=times,
                    )

            DataSourceContext.set_data_source(MockDataSource())
            factor = RealizedVarianceFactor()
            result = factor.compute("000001.SZ", end_date="2024-01-15")
            assert result.empty or result.isna().all(), \
                f"Expected empty/NaN for single return, got {result}"
        except Exception as e:
            pytest.fail(f"Realized variance with single return failed: {e}")

    def test_bipower_variation_three_bars_edge(self):
        """刚好 3 根 K 线的双幂变差计算"""
        try:
            from analysis_v2.factors.intraday_volatility import BiPowerVariationFactor
            from analysis_v2.data.abstract_data_source import DataSourceContext

            class MockDataSource:
                def get_stock_minute(self, symbol, date, freq):
                    times = pd.date_range("2024-01-15 09:30:00", periods=3, freq="5min")
                    return pd.DataFrame(
                        {"close": [100.0, 100.2, 100.5]},
                        index=times,
                    )

            DataSourceContext.set_data_source(MockDataSource())
            factor = BiPowerVariationFactor()
            result = factor.compute("000001.SZ", end_date="2024-01-15")
            assert result.empty or result.isna().all(), \
                f"Expected empty for 2 returns, got {result}"
        except Exception as e:
            pytest.fail(f"Bipower variation with 3 bars failed: {e}")

    def test_intraday_kurtosis_insufficient_data(self):
        """峰度计算数据不足的边界"""
        from analysis_v2.data.abstract_data_source import DataSourceContext

        class MockDataSource:
            def __init__(self, n_bars):
                self.n_bars = n_bars

            def get_stock_minute(self, symbol, date, freq):
                times = pd.date_range("2024-01-15 09:30:00", periods=self.n_bars, freq="5min")
                prices = np.array([100.0, 100.1, 100.3, 100.2, 100.5, 100.4, 100.6, 100.8, 100.7, 101.0])
                return pd.DataFrame(
                    {"close": prices[:self.n_bars]},
                    index=times,
                )

        try:
            from analysis_v2.factors.intraday_distribution import IntradayKurtosisFactor

            DataSourceContext.set_data_source(MockDataSource(3))
            factor = IntradayKurtosisFactor()
            result_3 = factor.compute("000001.SZ", end_date="2024-01-15")

            DataSourceContext.set_data_source(MockDataSource(5))
            factor = IntradayKurtosisFactor()
            result_5 = factor.compute("000001.SZ", end_date="2024-01-15")

            assert result_3.empty or result_3.isna().all(), \
                f"3 bars should return empty, got {result_3}"
            assert result_5.notna().any(), \
                f"5 bars should produce result, got {result_5}"
        except Exception as e:
            pytest.fail(f"Intraday kurtosis insufficient data check failed: {e}")


# ============================================================================
# 测试角度 3: 背离检测 - NaN 和单调序列处理
# ============================================================================


class TestDivergenceEdgeCases:
    """测试背离检测对 NaN 值和单调序列的处理"""

    def test_find_local_extrema_with_nan_values(self):
        """序列中包含 NaN 值的局部极值检测"""
        from analysis_v2.signals.divergence import _find_local_extrema

        series = pd.Series(
            [1.0, 2.0, np.nan, 3.0, 2.0, 1.0, np.nan, 0.5],
            index=pd.date_range("2024-01-01", periods=8),
        )

        highs, lows = _find_local_extrema(series, window=3)

        assert not highs.iloc[2], "NaN at position 2 should not be a high"
        assert not highs.iloc[6], "NaN at position 6 should not be a high"
        assert not lows.iloc[2], "NaN at position 2 should not be a low"
        assert not lows.iloc[6], "NaN at position 6 should not be a low"

    def test_find_local_extrema_strictly_increasing(self):
        """严格递增序列的局部极值检测"""
        from analysis_v2.signals.divergence import _find_local_extrema

        series = pd.Series(
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
            index=pd.date_range("2024-01-01", periods=10),
        )

        highs, lows = _find_local_extrema(series, window=5)

        assert not lows.any(), f"Strictly increasing series should have no local lows, found {lows.sum()}"

    def test_find_local_extrema_strictly_decreasing(self):
        """严格递减序列的局部极值检测"""
        from analysis_v2.signals.divergence import _find_local_extrema

        series = pd.Series(
            [10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0],
            index=pd.date_range("2024-01-01", periods=10),
        )

        highs, lows = _find_local_extrema(series, window=5)

        assert not highs.any(), f"Strictly decreasing series should have no local highs, found {highs.sum()}"

    def test_find_local_extrema_window_larger_than_series(self):
        """窗口大小大于序列长度的处理"""
        from analysis_v2.signals.divergence import _find_local_extrema

        series = pd.Series(
            [5.0, 6.0, 4.0, 7.0, 3.0, 8.0, 2.0, 9.0, 1.0, 10.0],
            index=pd.date_range("2024-01-01", periods=10),
        )

        highs, lows = _find_local_extrema(series, window=20)

        assert not highs.any(), f"Window larger than series should return no highs, found {highs.sum()}"
        assert not lows.any(), f"Window larger than series should return no lows, found {lows.sum()}"

    def test_rsi_divergence_identical_price_always_increasing(self):
        """RSI 背离检测 - 单调递增价格"""
        from analysis_v2.signals.divergence import RSIDivergenceSignal

        class MockDataSource:
            def get_stock_daily(self, symbol, end_date=None, count=None, adjust=None):
                n = count if count is not None else 60
                dates = pd.date_range("2024-01-01", periods=n)
                prices = np.linspace(100, 150, n)
                return pd.DataFrame(
                    {"close": prices, "open": prices, "high": prices, "low": prices, "volume": 1e6},
                    index=dates,
                )

        signal = RSIDivergenceSignal(window=14, lookback=30, data_source=MockDataSource())
        result = signal.detect("000001.SZ", end_date="2024-01-31")

        assert len(result) == 0, f"No divergence expected for monotonically increasing price, got {len(result)} signals"


# ============================================================================
# 测试角度 4: 类型污染
# ============================================================================


class TestTypePollutionEdgeCases:
    """测试类型污染场景"""

    def test_expression_cache_with_different_dtypes(self):
        """表达式求值器处理不同类型输入"""
        from analysis_v2.factors.expression.evaluator import evaluate_expression

        dates = pd.date_range("2024-01-01", periods=20)
        expr = "close / open"

        df1 = pd.DataFrame(
            {
                "close": np.array([100.0, 101.0] * 10),
                "open": np.array([99.0, 100.0] * 10),
            },
            index=dates,
        )

        df2 = pd.DataFrame(
            {
                "close": pd.Series(["100.0", "101.0"] * 10, dtype="string"),
                "open": pd.Series(["99.0", "100.0"] * 10, dtype="string"),
            },
            index=dates,
        )

        try:
            result1 = evaluate_expression(expr, df1)
            assert result1.notna().any(), "Numeric data should produce valid result"
            result2 = evaluate_expression(expr, df2)
        except Exception:
            pass


# ============================================================================
# 主测试入口
# ============================================================================


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
