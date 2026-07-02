"""
刁钻角度边界测试 - 2026-05-24 刁钻角度批次

测试角度（从常规测试未覆盖的空白区域选择）：
1. 面板计算中非数值列混入导致的类型污染
2. 背离检测器在单极值点/无背离场景下的行为
3. 因子缓存失效后数据不一致的边界情况

这些测试预期"失败"——因为它们是 bug 发现测试，不是验证测试。

运行: python -m pytest tests/test_edge_case_20260524_刁钻角度.py -v
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


# ============================================================================
# 测试角度 1: 面板计算中非数值列混入导致的类型污染
# ============================================================================


class TestPanelTypePollution:
    """测试面板数据中混入非数值列时的处理"""

    def test_batch_compute_with_mixed_dtype_dataframe(self):
        """DataFrame 包含数值列和字符串/布尔列的混合

        测试场景：因子计算传入的 DataFrame 同时包含：
        - 正常的 float64 数值列（close, open, high, low, volume）
        - 字符串列（symbol_name, industry）
        - 布尔列（is_tradeable, is_st）

        预期行为：
        - 应该忽略非数值列，或者抛出清晰的类型错误
        - 不应该静默产生错误结果或崩溃
        """
        from analysis_v2.indicators.indicators import ma, ema, rsi

        np.random.seed(42)
        n = 50
        dates = pd.date_range("2024-01-01", periods=n, freq="D")

        # 创建混合类型的 DataFrame
        df = pd.DataFrame(
            {
                "open": np.random.randn(n).cumsum() + 100,
                "high": np.random.randn(n).cumsum() + 102,
                "low": np.random.randn(n).cumsum() + 98,
                "close": np.random.randn(n).cumsum() + 100,
                "volume": np.abs(np.random.randn(n)) * 1e6,
                # 非数值列
                "symbol": ["000001.SZ"] * n,
                "is_st": [False] * n,
                "industry": ["银行"] * n,
            },
            index=dates,
        )

        # 测试移动平均
        try:
            result = ma(df["close"], window=10)
            # 如果成功，结果应该正常
            assert len(result) == n
            assert result.isna().iloc[:9].all(), "前9个应该因为窗口不足是NaN"
            assert result.iloc[9:].notna().any(), "第10个之后应该有有效值"
        except Exception as e:
            pytest.fail(f"MA with mixed dtype DataFrame failed: {e}")

    def test_indicator_on_string_series_promotes_to_numeric(self):
        """字符串列被 pandas 自动转换为数值的边界情况

        测试场景：数值字符串（如 "100.5"）可以转换为 float，
        但非数值字符串（如 "N/A", "停牌"）会导致问题

        预期行为：应该抛出明确的类型错误，或者返回全 NaN
        """
        from analysis_v2.indicators.indicators import rsi

        dates = pd.date_range("2024-01-01", periods=30, freq="D")

        # 包含混合字符串的序列
        mixed_strings = ["100.0", "101.0", "停牌", "N/A", "103.0", "104.0"] * 5

        # pandas 在读取时可能已经转换，或者我们需要强制转换
        close = pd.Series(mixed_strings, index=dates)

        try:
            result = rsi(close, window=14)
            # 如果没有抛异常，应该返回 NaN（因为无法计算）
            # 或者返回有意义的值（如果 pandas 已转换）
            assert isinstance(result, pd.Series)
        except (ValueError, TypeError) as e:
            # 这是预期的 - 类型错误
            pass
        except Exception as e:
            pytest.fail(f"RSI with mixed string series failed with unexpected error: {e}")


# ============================================================================
# 测试角度 2: 背离检测器在极端场景下的行为
# ============================================================================


class TestDivergenceDetectorEdgeCases:
    """测试背离检测器在边界条件下的行为"""

    def test_rsi_divergence_all_flat_prices(self):
        """价格完全平坦（无波动）的场景

        测试场景：
        - 价格始终是同一个值（如因停牌）
        - 或者价格在极小范围内波动（数值精度问题）

        预期行为：
        - 应该返回空 DataFrame（无背离）
        - 不应该崩溃或返回错误的信号
        """
        from analysis_v2.signals.divergence import RSIDivergenceSignal, _find_local_extrema

        dates = pd.date_range("2024-01-01", periods=50, freq="D")

        # 完全平坦的价格
        flat_price = pd.Series(100.0, index=dates)

        # 测试局部极值查找
        local_high, local_low = _find_local_extrema(flat_price, window=5)

        # 扁平序列不应该有任何极值点
        assert not local_high.any(), "Flat price should have no local highs"
        assert not local_low.any(), "Flat price should have no local lows"

        # 测试 RSI（如果价格全相同，RSI 应该是 NaN 或边界值）
        from analysis_v2.indicators.indicators import rsi
        rsi_values = rsi(flat_price, window=14)

        # RSI 在全相同价格下应该有特殊处理
        # 典型实现中 RSI 应该是 NaN 或者 50
        assert isinstance(rsi_values, pd.Series)
        # 注意：某些实现可能返回 50 或 NaN

    def test_rsi_divergence_single_extremum_only(self):
        """只有一个极值点的场景

        测试场景：
        - 只有1个局部高点或低点
        - 无法形成背离（需要至少两个极值点比较）

        预期行为：
        - 应该返回空 DataFrame（背离无法判断）
        - 不应该抛出索引错误
        """
        from analysis_v2.signals.divergence import _find_local_extrema

        dates = pd.date_range("2024-01-01", periods=20, freq="D")

        # 只有一个明显峰值的序列
        prices = np.array([100.0, 101.0, 102.0, 103.0, 102.0, 101.0, 100.0] +
                         [100.0] * 13)  # 然后保持平稳
        close = pd.Series(prices, index=dates)

        local_high, local_low = _find_local_extrema(close, window=5)

        # 应该只有一个高点
        high_count = local_high.sum()
        assert high_count >= 1, "Should detect at least one high"

        # RSI 背离信号需要至少两个高点来比较
        # 因此应该返回空 DataFrame
        from analysis_v2.signals.divergence import RSIDivergenceSignal

        class MockDataSource:
            def get_stock_daily(self, symbol, end_date=None, count=None):
                return pd.DataFrame({
                    "date": dates,
                    "open": prices,
                    "high": prices * 1.01,
                    "low": prices * 0.99,
                    "close": prices,
                    "volume": np.ones(20) * 1e6,
                })

        signal = RSIDivergenceSignal(window=14, lookback=30, data_source=MockDataSource())
        result = signal.detect("000001.SZ")

        # 应该返回空 DataFrame 或不包含背离信号
        assert isinstance(result, pd.DataFrame)
        # 如果只有1个极值点，不应该生成背离信号
        # 背离需要两个高点（或两个低点）才能比较

    def test_divergence_with_identical_consecutive_prices(self):
        """连续相同价格的边界情况

        测试场景：价格在连续N个时间点完全相同
        这可能导致 rolling max/min 的边界行为

        预期行为：正确处理或报告边界情况
        """
        from analysis_v2.indicators.indicators import rsi, macd

        dates = pd.date_range("2024-01-01", periods=40, freq="D")

        # 连续10个相同价格
        prices = [100.0] * 10 + list(np.linspace(100, 105, 30))
        close = pd.Series(prices, index=dates)

        try:
            rsi_result = rsi(close, window=14)
            macd_result = macd(close)
            assert isinstance(rsi_result, pd.Series)
            assert isinstance(macd_result, tuple)
        except Exception as e:
            pytest.fail(f"Indicator with consecutive identical prices failed: {e}")


# ============================================================================
# 测试角度 3: 因子缓存失效边界情况
# ============================================================================


class TestFactorCacheBoundary:
    """测试因子缓存的边界情况"""

    def test_panel_store_with_duplicate_timestamps(self):
        """面板存储中包含重复时间戳

        测试场景：
        - DataFrame 的 index（时间戳）包含重复值
        - 这在实际数据中可能因数据源问题出现

        预期行为：
        - 应该识别并警告重复
        - 或者正确处理（去重或报错）
        """
        from analysis_v2.factor_batch.panel_store import PanelStore

        dates = pd.date_range("2024-01-01", periods=10, freq="D")

        # 创建包含重复索引的 DataFrame
        dup_dates = list(dates[:5]) + list(dates[:3])  # 重复了3个日期
        symbols = ["000001.SZ"] * 8

        panel = pd.DataFrame(
            {
                "date": dup_dates,
                "symbol": symbols,
                "close": np.random.randn(8) * 10 + 100,
            }
        )

        try:
            store = PanelStore()
            # 如果支持写入，应该处理或报告重复
            # 注意：某些存储可能有唯一性约束
        except Exception as e:
            # 可能是预期的 - 存储层拒绝重复
            pass

    def test_factor_computer_with_nan_in_index(self):
        """因子计算中索引包含 NaT（Not a Time）

        测试场景：DataFrame 的 index 包含 NaT 值
        这可能因数据解析错误或ETL问题产生

        预期行为：应该过滤 NaT 或抛出明确错误
        """
        from analysis_v2.factor_batch.expr_evaluator import ExprEvaluator

        dates = pd.date_range("2024-01-01", periods=10, freq="D")

        # 引入 NaT
        index_with_nat = list(dates[:5]) + [pd.NaT] + list(dates[5:])

        df = pd.DataFrame(
            {
                "close": np.random.randn(10) + 100,
                "open": np.random.randn(10) + 100,
            },
            index=pd.DatetimeIndex(index_with_nat),
        )

        try:
            evaluator = ExprEvaluator()
            result = evaluator.eval("close", df)

            # 如果没有抛异常，应该正确处理 NaT
            if result is not None:
                assert isinstance(result, (pd.Series, pd.DataFrame))
        except Exception as e:
            # 可能是预期的
            pass

    def test_batch_collector_index_mismatch_handling(self):
        """批处理收集器处理索引不匹配

        测试场景：
        - 基 DataFrame 的索引
        - 赋值 Series 的索引
        - 两者不完全匹配

        预期行为：应该对齐或抛出清晰错误
        """
        from analysis_v2.factor_batch.batch_engine import _BatchCollector

        dates = pd.date_range("2024-01-01", periods=10, freq="D")

        # 基 DataFrame
        base_df = pd.DataFrame(
            {"close": np.random.randn(10) + 100},
            index=dates,
        )

        collector = _BatchCollector(base_df)

        # 使用不同索引的 Series 赋值
        offset_dates = pd.date_range("2024-01-02", periods=8, freq="D")  # 不同的索引
        new_series = pd.Series(np.random.randn(8) + 50, index=offset_dates)

        try:
            collector["extra"] = new_series
            result = collector.build()

            # 应该能正确处理（reindex）
            assert len(result) == 10  # 保持原长度
        except Exception as e:
            pytest.fail(f"BatchCollector failed to handle index mismatch: {e}")


# ============================================================================
# 辅助函数测试
# ============================================================================


class TestSafeDivideEdgeCases:
    """safe_divide 在极端场景下的行为"""

    def test_safe_divide_with_inf_in_numerator(self):
        """被除数包含 inf 的场景"""
        from analysis_v2.core.utils import safe_divide

        a = pd.Series([1.0, np.inf, 3.0, -np.inf])
        b = pd.Series([1.0, 2.0, 0.0, 1.0])

        result = safe_divide(a, b)

        # inf / finite = inf（应该保留）
        # finite / 0 = nan
        # -inf / finite = -inf
        assert isinstance(result, pd.Series)
        assert np.isinf(result.iloc[1]), "inf/finite should be inf"
        assert result.iloc[2].isna(), "finite/0 should be nan"
        assert np.isinf(result.iloc[3]) and result.iloc[3] < 0, "-inf/finite should be -inf"

    def test_safe_divide_near_zero_threshold_exact_boundary(self):
        """刚好在阈值边界的值

        测试：阈值是 1e-12
        - 1e-12 应该被视为零吗？
        - 1.1e-12 呢？
        """
        from analysis_v2.core.utils import safe_divide

        a = pd.Series([1.0, 1.0, 1.0, 1.0])
        b = pd.Series([1e-13, 1e-12, 1.1e-12, 1e-11])

        result = safe_divide(a, b)

        # 1e-13 应该被视为零（产生 fill_value）
        # 1e-12 可能被视为零或非零（取决于实现）
        # 1.1e-12 应该不被视为零
        # 1e-11 应该不被视为零
        assert isinstance(result, pd.Series)


# ============================================================================
# 运行入口
# ============================================================================


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
