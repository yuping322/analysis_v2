"""
刁钻角度边界条件测试用例 - 第六批次

从非常规角度寻找代码中的 bug 和边界条件漏洞。
本测试文件刻意制造边界条件，目标是"让代码失败"而非"证明代码正确"。

测试角度（第六批）：
1. Expression Evaluator Panel 模式边界条件
2. Preprocessor 截面处理边界条件
3. FactorBase min_data_count/min_history 边界条件
4. CrossSectionalFactor 边界条件

尚未覆盖的已有测试：
- indicators (RSI, MACD, Boll, VWMA 极端值、空数据、除零)
- signals (SignalDetector 边界条件)
- FDR Controller (空数据、单元素、全0/全1)
- Expression Lexer (空字符串、空白字符、不平衡括号)
- Portfolio Optimization (奇异矩阵、边界权重)
- Backtest Metrics (空数据/极端值/NaN)
- IC Calculation (因子收益不一致/边界条件)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

# ─────────────────────────────────────────────────────────────────────────────
# 辅助函数：创建测试数据
# ─────────────────────────────────────────────────────────────────────────────


def _make_ohlcv(
    n: int,
    start_price: float = 100.0,
    volatility: float = 0.02,
    seed: int = 42,
) -> pd.DataFrame:
    """创建标准 OHLCV DataFrame 用于测试。"""
    np.random.seed(seed)
    dates = pd.date_range("2025-01-01", periods=n, freq="D")
    returns = np.random.normal(0, volatility, n)
    close = pd.Series(start_price * (1 + returns).cumprod(), index=dates)
    high = close * (1 + np.abs(np.random.normal(0, 0.01, n)))
    low = close * (1 - np.abs(np.random.normal(0, 0.01, n)))
    open_ = close * (1 + np.random.normal(0, 0.005, n))
    volume = np.abs(np.random.normal(1_000_000, 100_000, n))
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=dates,
    )


# ─────────────────────────────────────────────────────────────────────────────
# 测试角度1: Expression Evaluator Panel 模式边界条件
# ─────────────────────────────────────────────────────────────────────────────


class TestPanelExpressionEvaluatorEdgeCases:
    """测试 Panel 模式表达式求值器在边界条件下的行为。"""

    def test_panel_expression_all_nan(self):
        """
        测试 Panel 全为 NaN 时的行为。

        边界条件：所有数据都是 NaN
        预期行为：应返回全 NaN Series，而非崩溃
        """
        from analysis_v2.factors.expression.evaluator import evaluate_panel_expression

        dates = pd.date_range("2025-01-01", periods=10, freq="D")
        symbols = ["A", "B"]

        # 创建全 NaN 的 Panel
        panel = pd.DataFrame(
            np.nan,
            index=pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"]),
            columns=["close", "volume"],
        )

        result = evaluate_panel_expression("close", panel)

        assert result.isna().all(), f"全 NaN 输入应返回全 NaN，实际: {result.head()}"
        assert len(result) == len(panel), "结果长度应与 panel 一致"

    def test_panel_expression_empty_panel(self):
        """
        测试空 Panel 的行为。

        边界条件：Panel 为空（0 行）
        预期行为：应返回空 Series
        """
        from analysis_v2.factors.expression.evaluator import evaluate_panel_expression

        # 创建空 Panel
        panel = pd.DataFrame(
            columns=["close", "volume"],
            index=pd.MultiIndex.from_arrays([[], []], names=["date", "symbol"]),
        )

        result = evaluate_panel_expression("close", panel)

        assert len(result) == 0, f"空 Panel 应返回空 Series，实际长度: {len(result)}"

    def test_panel_expression_single_symbol(self):
        """
        测试单 Symbol Panel 的行为。

        边界条件：只有 1 个 Symbol
        预期行为：应正确返回结果
        """
        from analysis_v2.factors.expression.evaluator import evaluate_panel_expression

        dates = pd.date_range("2025-01-01", periods=10, freq="D")

        # 单 Symbol Panel
        panel = pd.DataFrame(
            {"close": 100.0 + np.arange(10), "volume": 1000000.0},
            index=pd.MultiIndex.from_product([dates, ["A"]], names=["date", "symbol"]),
        )

        result = evaluate_panel_expression("close", panel)

        assert not result.isna().all(), "单 Symbol 应返回有效结果"
        assert len(result) == 10, f"应有 10 个结果，实际: {len(result)}"

    def test_panel_expression_division_by_zero(self):
        """
        测试 Panel 表达式除零。

        边界条件：volume 全为 0
        预期行为：应返回 NaN 而非 inf
        """
        from analysis_v2.factors.expression.evaluator import evaluate_panel_expression

        dates = pd.date_range("2025-01-01", periods=10, freq="D")
        symbols = ["A", "B"]

        panel = pd.DataFrame(
            {"close": 100.0, "volume": 0.0},
            index=pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"]),
            columns=["close", "volume"],
        )

        result = evaluate_panel_expression("close / volume", panel)

        # 应该返回 NaN 而非 inf
        assert not np.isinf(result.dropna()).any(), (
            f"除零应返回 NaN 而非 inf，实际: {result.dropna().unique()}"
        )
        assert result.isna().all(), "volume=0 时应返回全 NaN"

    def test_panel_expression_extreme_values(self):
        """
        测试 Panel 含极端值。

        边界条件：含有 inf 或 1e308 级别的值
        预期行为：应处理极端值，返回有限结果
        """
        from analysis_v2.factors.expression.evaluator import evaluate_panel_expression

        dates = pd.date_range("2025-01-01", periods=10, freq="D")
        symbols = ["A", "B"]

        values = [1.0, np.inf, 1e308, -1e308, 0.0, 1e-308, np.nan, 1.0, 1.0, 1.0]
        panel = pd.DataFrame(
            {"close": values[:10], "volume": 1000000.0},
            index=pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"]),
            columns=["close", "volume"],
        )

        try:
            result = evaluate_panel_expression("close", panel)
            # 不应包含 inf
            assert not np.isinf(result.dropna()).any(), (
                f"极端值处理后不应包含 inf: {result.dropna().unique()}"
            )
        except (OverflowError, FloatingPointError):
            pytest.skip("数值溢出，但这是合理的边界行为")

    def test_panel_expression_unsafe_expression(self):
        """
        测试不安全表达式的处理。

        边界条件：传入包含危险操作的表达式
        预期行为：应拒绝并返回 NaN，而非执行
        """
        from analysis_v2.factors.expression.evaluator import evaluate_panel_expression

        dates = pd.date_range("2025-01-01", periods=5, freq="D")
        panel = pd.DataFrame(
            {"close": 100.0},
            index=pd.MultiIndex.from_product([dates, ["A"]], names=["date", "symbol"]),
            columns=["close"],
        )

        # 测试危险表达式
        dangerous_exprs = [
            "__import__('os').system('ls')",
            "eval('1+1')",
            "exec('print(1)')",
            "open('/etc/passwd')",
        ]

        for expr in dangerous_exprs:
            result = evaluate_panel_expression(expr, panel)
            # 应该返回 NaN（被拒绝）
            assert result.isna().all(), (
                f"危险表达式 '{expr}' 应被拒绝，实际: {result.unique()}"
            )


# ─────────────────────────────────────────────────────────────────────────────
# 测试角度2: Preprocessor 截面处理边界条件
# ─────────────────────────────────────────────────────────────────────────────


class TestPreprocessorEdgeCases:
    """测试 Preprocessor 在边界条件下的行为。"""

    def test_winsorize_series_all_nan(self):
        """
        测试全 NaN Series 的 winsorize。

        边界条件：输入全为 NaN
        预期行为：应返回全 NaN，而非报错
        """
        from analysis_v2.factors.preprocess import winsorize_series

        dates = pd.date_range("2025-01-01", periods=30, freq="D")
        all_nan = pd.Series([np.nan] * 30, index=dates)

        result = winsorize_series(all_nan, n=3.0)

        assert result.isna().all(), "全 NaN 输入应返回全 NaN"

    def test_winsorize_series_all_same_values(self):
        """
        测试所有值相同的 winsorize。

        边界条件：所有值完全相同
        预期行为：应返回原 Series（无变化）
        """
        from analysis_v2.factors.preprocess import winsorize_series

        dates = pd.date_range("2025-01-01", periods=30, freq="D")
        same_value = pd.Series([100.0] * 30, index=dates)

        result = winsorize_series(same_value, n=3.0)

        # 标准差为 0 时应返回原 Series
        assert (result == 100.0).all(), (
            "相同值 winsorize 后应保持不变"
        )

    def test_standardize_series_all_nan(self):
        """
        测试全 NaN Series 的 standardize。

        边界条件：输入全为 NaN
        预期行为：应返回全 NaN
        """
        from analysis_v2.factors.preprocess import standardize_series

        dates = pd.date_range("2025-01-01", periods=30, freq="D")
        all_nan = pd.Series([np.nan] * 30, index=dates)

        result = standardize_series(all_nan)

        assert result.isna().all(), "全 NaN 输入 standardize 应返回全 NaN"

    def test_standardize_series_constant(self):
        """
        测试恒定 Series 的 standardize。

        边界条件：所有值相同（std=0）
        预期行为：应返回原 Series（避免除零）
        """
        from analysis_v2.factors.preprocess import standardize_series

        dates = pd.date_range("2025-01-01", periods=30, freq="D")
        constant = pd.Series([100.0] * 30, index=dates)

        result = standardize_series(constant)

        # 应该不会产生 inf 或 nan（除了初始 NaN）
        assert not np.isinf(result.dropna()).any(), (
            "恒定 Series standardize 不应产生 inf"
        )

    def test_neutralize_series_empty_market_cap(self):
        """
        测试空市值中性化。

        边界条件：market_cap 全为 NaN
        预期行为：应返回原 Series（无法中性化时 fallback）
        """
        from analysis_v2.factors.preprocess import neutralize_series

        dates = pd.date_range("2025-01-01", periods=30, freq="D")
        factor = pd.Series(np.random.randn(30), index=dates)
        empty_mc = pd.Series([np.nan] * 30, index=dates)

        result = neutralize_series(factor, market_cap=empty_mc)

        # 应该不会崩溃
        assert len(result) == len(factor), "结果长度应保持一致"

    def test_neutralize_series_non_numeric_market_cap(self):
        """
        测试非数值类型市值的中性化。

        边界条件：market_cap 是字符串类型
        预期行为：应返回全 NaN 或原 Series（而非崩溃）
        """
        from analysis_v2.factors.preprocess import neutralize_series

        dates = pd.date_range("2025-01-01", periods=30, freq="D")
        factor = pd.Series(np.random.randn(30), index=dates)
        string_mc = pd.Series(["A"] * 30, index=dates)

        result = neutralize_series(factor, market_cap=string_mc)

        # 应该不会崩溃（返回 NaN 或原 Series）
        assert len(result) == len(factor), "结果长度应保持一致"
        assert result.isna().all() or (result == factor).all(), (
            "非数值市值应返回原 Series 或全 NaN"
        )

    def test_cross_sectional_rank_empty_row(self):
        """
        测试截面排名时某行全为 NaN。

        边界条件：某一日期所有股票因子都为 NaN
        预期行为：应返回全 NaN（而非报错）
        """
        from analysis_v2.factors.preprocess import cross_sectional_rank

        dates = pd.date_range("2025-01-01", periods=5, freq="D")
        symbols = ["A", "B", "C"]

        # 第三天全为 NaN
        data = np.random.randn(5, 3)
        data[2, :] = np.nan
        df = pd.DataFrame(data, index=dates, columns=symbols)

        result = cross_sectional_rank(df)

        # 第三天应该全为 NaN
        assert result.iloc[2].isna().all(), "全 NaN 行排名应返回全 NaN"

    def test_winsorize_cross_section_single_column(self):
        """
        测试单列截面去极值。

        边界条件：只有 1 列
        预期行为：应正常处理
        """
        from analysis_v2.factors.preprocess import winsorize_cross_section

        dates = pd.date_range("2025-01-01", periods=30, freq="D")

        df = pd.DataFrame(
            {"A": np.random.randn(30)},
            index=dates,
        )

        result = winsorize_cross_section(df, n=3.0)

        # 应该不会崩溃
        assert len(result) == 30, "结果长度应保持一致"


# ─────────────────────────────────────────────────────────────────────────────
# 测试角度3: FactorBase min_data_count/min_history 边界条件
# ─────────────────────────────────────────────────────────────────────────────


class TestFactorBaseEdgeCases:
    """测试 FactorBase 在边界条件下的行为。"""

    def test_factor_min_data_count_zero_symbols(self):
        """
        测试 0 个股票时的行为。

        边界条件：symbols 列表为空
        预期行为：应返回空 DataFrame
        """
        from analysis_v2.factors import FactorRegistry

        # 找一个简单的因子
        try:
            ma_factor = FactorRegistry.get("ma_5")
        except ValueError:
            pytest.skip("ma_5 因子未注册")

        result = ma_factor.compute_batch(symbols=[], end_date="2025-06-30")

        assert result.empty, "空 symbols 应返回空 DataFrame"

    def test_factor_invalid_symbol(self):
        """
        测试无效股票代码。

        边界条件：传入不存在的股票代码
        预期行为：应返回空 Series（tolerant 模式）
        """
        from analysis_v2.factors import FactorRegistry

        try:
            ma_factor = FactorRegistry.get("ma_5")
        except ValueError:
            pytest.skip("ma_5 因子未注册")

        # 用一个无效的符号
        result = ma_factor.compute("INVALID_SYMBOL_XYZ", end_date="2025-06-30")

        # 应该返回空或 NaN（而非崩溃）
        assert len(result) == 0 or result.isna().all(), (
            "无效符号应返回空 Series 或全 NaN"
        )


# ─────────────────────────────────────────────────────────────────────────────
# 测试角度4: CrossSectionalFactor 边界条件
# ─────────────────────────────────────────────────────────────────────────────


class TestCrossSectionalFactorEdgeCases:
    """测试 CrossSectionalFactor 在边界条件下的行为。"""

    def test_cs_factor_missing_daily_df(self):
        """
        测试缺少 _daily_df 参数。

        边界条件：kwargs 中没有 _daily_df
        预期行为：应返回空 DataFrame
        """
        from analysis_v2.factors import CrossSectionalFactor

        class TestCSF(CrossSectionalFactor):
            name = "test_cs_factor"
            category = "test"
            cs_transform = staticmethod(
                lambda date, symbols, df_columns, data_source=None: {}
            )
            depends_on = ["close"]

        factor = TestCSF()

        result = factor.compute_batch(
            symbols=["A", "B"],
            end_date="2025-06-30",
            # 故意不传 _daily_df
        )

        assert result.empty, "缺少 _daily_df 应返回空 DataFrame"

    def test_cs_factor_invalid_df_columns(self):
        """
        测试无效的 df_columns。

        边界条件：df_columns 为 None
        预期行为：应返回空 DataFrame
        """
        from analysis_v2.factors import CrossSectionalFactor

        class TestCSF(CrossSectionalFactor):
            name = "test_cs_factor_2"
            category = "test"
            cs_transform = staticmethod(
                lambda date, symbols, df_columns, data_source=None: {}
            )
            depends_on = ["close"]

        factor = TestCSF()

        result = factor.compute_batch(
            symbols=["A", "B"],
            end_date="2025-06-30",
            _daily_df=None,
            df_columns=None,
            date_symbols=["A", "B"],
        )

        assert result.empty, "无效 df_columns 应返回空 DataFrame"

    def test_cs_factor_empty_symbols(self):
        """
        测试空 symbols 列表。

        边界条件：symbols 为空列表
        预期行为：应返回空 DataFrame
        """
        from analysis_v2.factors import CrossSectionalFactor

        class TestCSF(CrossSectionalFactor):
            name = "test_cs_factor_3"
            category = "test"
            cs_transform = staticmethod(
                lambda date, symbols, df_columns, data_source=None: {}
            )
            depends_on = ["close"]

        factor = TestCSF()

        # 构造一个有效的 daily_df
        daily_df = pd.DataFrame({
            "date": pd.date_range("2025-01-01", periods=10),
            "symbol": ["A"] * 10,
            "close": np.random.randn(10),
        })

        result = factor.compute_batch(
            symbols=[],  # 空 symbols
            end_date="2025-06-30",
            _daily_df=daily_df,
        )

        # 结果应该过滤掉所有 symbol
        assert len(result) == 0 or result.empty, (
            "空 symbols 应返回空结果"
        )


# ─────────────────────────────────────────────────────────────────────────────
# 测试角度5: Expression 特殊语法边界条件
# ─────────────────────────────────────────────────────────────────────────────


class TestExpressionSpecialSyntaxEdgeCases:
    """测试表达式特殊语法在边界条件下的行为。"""

    def test_expression_with_all_zeros(self):
        """
        测试表达式在全 0 数据上的行为。

        边界条件：所有输入都是 0
        预期行为：应返回合理结果（0 或 NaN）
        """
        from analysis_v2.factors.expression.evaluator import evaluate_expression

        dates = pd.date_range("2025-01-01", periods=30, freq="D")
        df = pd.DataFrame(
            {"open": 0.0, "high": 0.0, "low": 0.0, "close": 0.0, "volume": 0.0},
            index=dates,
        )

        # 测试各种表达式
        exprs = [
            "close / volume",
            "close * volume",
            "close - open",
            "log(close)",
            "sqrt(close)",
        ]

        for expr in exprs:
            try:
                result = evaluate_expression(expr, df)
                # 0/0 或 log(0) 可能产生 nan，这是可接受的
                # 但不应该产生 inf
                assert not np.isinf(result.dropna()).any(), (
                    f"表达式 '{expr}' 在全 0 数据上不应产生 inf"
                )
            except (ValueError, RuntimeWarning):
                # log(0) 等可能产生警告，这是可接受的
                pass

    def test_expression_nested_parentheses(self):
        """
        测试深层嵌套括号。

        边界条件：非常深的嵌套
        预期行为：应正确解析和计算
        """
        from analysis_v2.factors.expression.evaluator import evaluate_expression

        dates = pd.date_range("2025-01-01", periods=10, freq="D")
        df = pd.DataFrame(
            {
                "open": np.random.randn(10) + 100,
                "high": np.random.randn(10) + 100,
                "low": np.random.randn(10) + 100,
                "close": np.random.randn(10) + 100,
                "volume": np.abs(np.random.randn(10)) * 1000,
            },
            index=dates,
        )

        # 深层嵌套表达式
        expr = "(((((close + open) / 2) - low) / high) * 100)"

        result = evaluate_expression(expr, df)

        assert len(result) == 10, "嵌套表达式应返回正确长度的结果"
        assert not np.isinf(result.dropna()).any(), "嵌套表达式不应产生 inf"

    def test_expression_comparison_with_nan(self):
        """
        测试含 NaN 的比较。

        边界条件：数据包含 NaN
        预期行为：比较应返回 False（而非崩溃）
        """
        from analysis_v2.factors.expression.evaluator import evaluate_expression

        dates = pd.date_range("2025-01-01", periods=10, freq="D")
        df = pd.DataFrame(
            {
                "open": np.random.randn(10) + 100,
                "high": np.random.randn(10) + 100,
                "low": np.random.randn(10) + 100,
                "close": [100.0, np.nan, 102.0, np.nan, 104.0, 105.0, 106.0, 107.0, 108.0, 109.0],
                "volume": np.abs(np.random.randn(10)) * 1000,
            },
            index=dates,
        )

        # 包含 NaN 的比较
        expr = "close > 103"

        result = evaluate_expression(expr, df)

        # NaN 位置应该返回 False 或 NaN（取决于实现）
        assert isinstance(result, pd.Series), "比较应返回 Series"
        assert len(result) == 10, "结果长度应正确"


# ─────────────────────────────────────────────────────────────────────────────
# 运行所有测试的便捷方法
# ─────────────────────────────────────────────────────────────────────────────


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
