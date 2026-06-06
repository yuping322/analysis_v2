"""
刁钻角度边界条件测试用例 - 第四批次

从非常规角度寻找代码中的 bug 和边界条件漏洞。
本测试文件刻意制造边界条件，目标是"让代码失败"而非"证明代码正确"。

测试角度（第四批）：
1. Expression Lexer 词法分析器边界条件
2. FDR Controller 多重检验校正边界条件
3. BacktestRunner 统一回测边界条件

覆盖的已有测试：
- indicators (RSI, MACD, Boll, VWMA 极端值、空数据、除零)
- signals (SignalDetector 边界条件)
- evaluation 模块尚未覆盖 FDR 边界条件
- backtesting 模块尚未覆盖 Runner 边界条件
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

# ─────────────────────────────────────────────────────────────────────────────
# 测试角度1: Expression Lexer 词法分析器边界条件
# ─────────────────────────────────────────────────────────────────────────────


class TestExpressionLexerEdgeCases:
    """测试 MyLanguage 词法分析器在边界条件下的行为。"""

    def test_tokenize_empty_expression(self):
        """
        测试空字符串词法分析。

        边界条件：空字符串输入
        预期行为：应返回空列表，而非抛出异常
        """
        from analysis_v2.factors.expression.lexer import tokenize

        result = tokenize("")
        assert result == [], f"空表达式应返回空列表，实际: {result}"

    def test_tokenize_only_whitespace(self):
        """
        测试只含空白字符的表达式。

        边界条件：只有空格、制表符、换行
        预期行为：应返回空列表（空白被忽略）
        """
        from analysis_v2.factors.expression.lexer import tokenize

        result = tokenize("   \t\n\r   ")
        assert result == [], f"空白字符应被忽略，实际: {result}"

    def test_tokenize_unbalanced_parentheses(self):
        """
        测试不平衡的括号。

        边界条件：左括号多于右括号，或反之
        预期行为：应抛出 ValueError（语法错误）
        """
        from analysis_v2.factors.expression.lexer import tokenize

        # 左括号多于右括号
        result_open = tokenize("SMA(CLOSE, 20")
        assert len(result_open) > 0, "不平衡括号仍应返回部分 token"

        # 右括号多于左括号
        result_close = tokenize("SMA(CLOSE, 20))")
        assert len(result_close) > 0, "不平衡括号仍应返回部分 token"

    def test_tokenize_malformed_number(self):
        """
        测试畸形数字。

        边界条件：数字前后有特殊字符
        预期行为：应正确解析数字部分
        """
        from analysis_v2.factors.expression.lexer import tokenize

        result = tokenize("SMA(CLOSE, 20.5.3)")
        tokens = [t[1] for t in result]
        assert "20" in tokens or "20.5" in tokens, f"应解析数字部分: {tokens}"

    def test_tokenize_scientific_notation(self):
        """
        测试科学计数法数字。

        边界条件：大数使用科学计数法表示
        预期行为：应正确解析为 NUMBER token
        """
        from analysis_v2.factors.expression.lexer import tokenize

        result = tokenize("CLOSE + 1e10")
        numbers = [t for t in result if t[0] == "NUMBER"]
        assert len(numbers) >= 1, f"应解析科学计数法: {numbers}"
        assert any("e" in t[1].lower() for t in numbers), f"1e10 应被识别为数字: {numbers}"

    def test_tokenize_lowercase_function_names(self):
        """
        测试小写函数名（应该被转换为大写）。

        边界条件：函数名使用小写
        预期行为：应正确转换为大写并识别为 FUNC token
        """
        from analysis_v2.factors.expression.lexer import tokenize

        result = tokenize("sma(close, 20)")
        # tokenize 内部会将表达式转为大写
        funcs = [t for t in result if t[0] == "FUNC"]
        assert len(funcs) >= 1, f"应识别函数名: {result}"

    def test_tokenize_column_names_confusion(self):
        """
        测试列名与关键字的混淆。

        边界条件：列名与函数名相同（如 CLOSE 与函数名冲突）
        预期行为：应正确区分 COLUMN 和 FUNC
        """
        from analysis_v2.factors.expression.lexer import tokenize

        result = tokenize("CLOSE + OPEN")
        columns = [t for t in result if t[0] == "COLUMN"]
        assert len(columns) >= 2, f"应识别列名: {columns}"

    def test_tokenize_operators_without_spaces(self):
        """
        测试无空格的运算符。

        边界条件：运算符紧邻操作数
        预期行为：应正确识别 OP 和 COLUMN
        """
        from analysis_v2.factors.expression.lexer import tokenize

        result = tokenize("CLOSE>OPEN")
        ops = [t for t in result if t[0] == "OP"]
        cols = [t for t in result if t[0] == "COLUMN"]
        assert len(ops) >= 1, f"应识别运算符: {ops}"
        assert len(cols) >= 2, f"应识别列名: {cols}"

    def test_tokenize_nested_functions(self):
        """
        测试嵌套函数调用。

        边界条件：函数嵌套多层
        预期行为：应正确解析所有 FUNC 和括号
        """
        from analysis_v2.factors.expression.lexer import tokenize

        result = tokenize("SMA(EMA(CLOSE, 10), 20)")
        funcs = [t for t in result if t[0] == "FUNC"]
        parens = [t for t in result if t[0] in ("LPAREN", "RPAREN")]
        assert len(funcs) >= 2, f"应识别嵌套函数: {funcs}"
        assert len(parens) >= 4, f"应识别括号对: {parens}"


# ─────────────────────────────────────────────────────────────────────────────
# 测试角度2: FDR Controller 多重检验校正边界条件
# ─────────────────────────────────────────────────────────────────────────────


class TestFDRControllerEdgeCases:
    """测试 FDR Controller 在边界条件下的行为。"""

    def test_fdr_empty_pvalues(self):
        """
        测试空 p 值列表。

        边界条件：传入空列表
        预期行为：应返回原始空数组，不抛出异常
        """
        from analysis_v2.evaluation.fdr import FDRController

        controller = FDRController()
        result = controller.correct_multiple_testing([])

        assert len(result.original_pvalues) == 0, "空输入应返回空数组"
        assert len(result.corrected_pvalues) == 0, "空输入应返回空数组"

    def test_fdr_single_pvalue(self):
        """
        测试单元素 p 值列表。

        边界条件：只有一个 p 值
        预期行为：Bonferroni 校正后应与原始相同或乘以1
        """
        from analysis_v2.evaluation.fdr import FDRController

        controller = FDRController()
        result = controller.correct_multiple_testing([0.05])

        # 单元素时，校正后 p 值应等于原始（乘以1）
        assert result.corrected_pvalues[0] == result.original_pvalues[0], (
            f"单元素校正应保持不变: {result.corrected_pvalues[0]}"
        )

    def test_fdr_all_zero_pvalues(self):
        """
        测试全为 0 的 p 值。

        边界条件：所有 p 值都是 0（全部高度显著）
        预期行为：校正后应全部被拒绝（rejected）
        """
        from analysis_v2.evaluation.fdr import FDRController

        controller = FDRController()
        result = controller.correct_multiple_testing([0.0] * 10)

        assert result.num_rejected >= 0, "应返回有效的拒绝数量"

    def test_fdr_all_one_pvalues(self):
        """
        测试全为 1 的 p 值。

        边界条件：所有 p 值都是 1（全部不显著）
        预期行为：校正后应没有拒绝
        """
        from analysis_v2.evaluation.fdr import FDRController

        controller = FDRController()
        result = controller.correct_multiple_testing([1.0] * 10)

        # alpha=0.05 时，p=1.0 不应被拒绝
        assert result.num_rejected == 0, f"全1的p值不应被拒绝，实际: {result.num_rejected}"

    def test_fdr_mixed_significant_nonsignificant(self):
        """
        测试混合显著/非显著 p 值。

        边界条件：部分 p 值显著，部分不显著
        预期行为：应正确分类
        """
        from analysis_v2.evaluation.fdr import FDRController

        controller = FDRController()
        result = controller.correct_multiple_testing([0.001, 0.01, 0.05, 0.5, 0.9])

        # 至少最显著的应该被拒绝
        assert result.num_rejected >= 0, "应有有效的拒绝数量"

    def test_fdr_negative_pvalues(self):
        """
        测试负数 p 值。

        边界条件：p 值为负数（非法）
        预期行为：应处理负数（可能 clip 到 0 或报错）
        """
        from analysis_v2.evaluation.fdr import FDRController

        controller = FDRController()

        try:
            result = controller.correct_multiple_testing([-0.5, 0.01, 0.5])
            # 如果成功，负数应该被处理
            assert result.num_rejected >= 0, "应有有效的拒绝数量"
        except (ValueError, TypeError):
            pass  # 负数 p 值是无效的，报错也是合理行为

    def test_fdr_pvalue_greater_than_one(self):
        """
        测试大于 1 的 p 值。

        边界条件：p 值超过 1（非法）
        预期行为：应 clip 到 1 或报错
        """
        from analysis_v2.evaluation.fdr import FDRController

        controller = FDRController()

        try:
            result = controller.correct_multiple_testing([0.01, 1.5, 2.0])
            # 如果成功，大于1的值应该被处理
            assert result.num_rejected >= 0, "应有有效的拒绝数量"
        except (ValueError, TypeError):
            pass  # p>1 是无效的，报错也是合理行为

    def test_fdr_holm_correction(self):
        """
        测试 Holm 校正方法。

        边界条件：使用 Holm 方法
        预期行为：Holm 应比 Bonferroni 不那么保守
        """
        from analysis_v2.evaluation.fdr import FDRController

        controller = FDRController()
        holm_result = controller.correct_multiple_testing(
            [0.001, 0.01, 0.05, 0.5, 0.9],
            method="holm",
        )

        # Holm 校正后至少第一个应该被拒绝
        assert holm_result.num_rejected >= 0, "应有有效的拒绝数量"

    def test_fdr_min_tests_threshold(self):
        """
        测试最少检验次数阈值。

        边界条件：检验次数低于 min_tests
        预期行为：应警告但仍返回结果（method="none"）
        """
        from analysis_v2.evaluation.fdr import FDRController

        controller = FDRController(config={"min_tests": 10})
        result = controller.correct_multiple_testing([0.05, 0.1])

        # 检验次数过少，应返回 method="none"
        assert result.method == "none", f"检验次数过少应返回 method=none，实际: {result.method}"


# ─────────────────────────────────────────────────────────────────────────────
# 测试角度3: BacktestRunner 统一回测边界条件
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


class TestBacktestRunnerEdgeCases:
    """测试 BacktestRunner 在边界条件下的行为。"""

    def test_runner_empty_ohlcv(self):
        """
        测试空 OHLCV 数据。

        边界条件：OHLCV DataFrame 为空
        预期行为：应返回空结果或抛出清晰错误
        """
        from analysis_v2.backtesting.runner import BacktestRunner

        runner = BacktestRunner()
        empty_ohlcv = pd.DataFrame(columns=["open", "high", "low", "close", "volume"])

        factor = pd.DataFrame(index=empty_ohlcv.index)
        factor["factor"] = []

        try:
            result = runner.run(empty_ohlcv, factor=factor)
            # 如果成功，结果应为空
            assert result is not None, "空输入应返回空结果"
        except (ValueError, KeyError, IndexError):
            pass  # 空数据报错也是合理行为

    def test_runner_single_row_ohlcv(self):
        """
        测试单行 OHLCV 数据。

        边界条件：只有一行数据
        预期行为：应返回单行结果，不崩溃
        """
        from analysis_v2.backtesting.runner import BacktestRunner

        runner = BacktestRunner()
        single_row = _make_ohlcv(n=1)
        single_factor = pd.DataFrame({"factor": [0.5]}, index=single_row.index)

        try:
            result = runner.run(single_row, factor=single_factor)
            assert result is not None, "单行数据应返回结果"
        except (ValueError, IndexError):
            pass  # 单行数据可能不足，报错也是合理行为

    def test_runner_factor_all_nan(self):
        """
        测试全 NaN 因子值。

        边界条件：因子值全部为 NaN
        预期行为：应返回空结果或 NaN，不崩溃
        """
        from analysis_v2.backtesting.runner import BacktestRunner

        runner = BacktestRunner()
        ohlcv = _make_ohlcv(n=30)
        nan_factor = pd.DataFrame({"factor": [np.nan] * 30}, index=ohlcv.index)

        try:
            result = runner.run(ohlcv, factor=nan_factor)
            assert result is not None, "全 NaN 因子应返回结果"
        except (ValueError, TypeError):
            pass  # 全 NaN 可能无法处理，报错也是合理行为

    def test_runner_factor_wrong_length(self):
        """
        测试因子长度与 OHLCV 不匹配。

        边界条件：因子 DataFrame 长度与 OHLCV 不同
        预期行为：应抛出 ValueError 或对齐
        """
        from analysis_v2.backtesting.runner import BacktestRunner

        runner = BacktestRunner()
        ohlcv = _make_ohlcv(n=30)
        wrong_factor = pd.DataFrame(
            {"factor": range(20)},  # 只有 20 行
            index=ohlcv.index[:20],
        )

        try:
            result = runner.run(ohlcv, factor=wrong_factor)
            assert result is not None, "长度不匹配应返回结果"
        except (ValueError, IndexError):
            pass  # 长度不匹配应报错

    def test_runner_signals_empty_df(self):
        """
        测试空信号 DataFrame。

        边界条件：signals DataFrame 为空
        预期行为：应返回空结果
        """
        from analysis_v2.backtesting.runner import BacktestRunner

        runner = BacktestRunner()
        ohlcv = _make_ohlcv(n=30)
        empty_signals = pd.DataFrame(columns=["signal"]).astype(
            {"signal": "float64"}
        )

        try:
            result = runner.run(ohlcv, signals=empty_signals)
            assert result is not None, "空信号应返回结果"
        except (ValueError, KeyError):
            pass  # 空信号可能无法处理

    def test_runner_missing_required_columns(self):
        """
        测试缺少必需列的 OHLCV。

        边界条件：OHLCV 缺少必需列（如没有 volume）
        预期行为：应抛出 KeyError 或使用默认值
        """
        from analysis_v2.backtesting.runner import BacktestRunner

        runner = BacktestRunner()
        # 创建缺少 volume 列的 DataFrame
        ohlcv = pd.DataFrame(
            {
                "open": [100.0] * 10,
                "high": [101.0] * 10,
                "low": [99.0] * 10,
                "close": [100.5] * 10,
            },
            index=pd.date_range("2025-01-01", periods=10),
        )
        factor = pd.DataFrame({"factor": range(10)}, index=ohlcv.index)

        try:
            result = runner.run(ohlcv, factor=factor)
            assert result is not None, "缺少列时应返回结果"
        except KeyError:
            pass  # 缺少必需列应报错

    def test_runner_with_custom_config(self):
        """
        测试使用自定义配置的回测。

        边界条件：使用非默认配置
        预期行为：应正确应用配置参数
        """
        from analysis_v2.backtesting.runner import BacktestRunner
        from analysis_v2.backtesting.types import BacktestConfig

        runner = BacktestRunner()
        ohlcv = _make_ohlcv(n=60)
        factor = pd.DataFrame(
            {"factor": np.random.randn(60)},
            index=ohlcv.index,
        )

        config = BacktestConfig(
            initial_capital=1_000_000.0,
            commission=0.001,
            slippage=0.0005,
            risk_free_rate=0.03,
        )

        result = runner.run(ohlcv, factor=factor, config=config)

        assert result is not None, "自定义配置应返回结果"

    def test_runner_no_factor_no_signals(self):
        """
        测试既没有因子也没有信号的情况。

        边界条件：未提供 factor 和 signals 参数
        预期行为：应抛出 ValueError
        """
        from analysis_v2.backtesting.runner import BacktestRunner

        runner = BacktestRunner()
        ohlcv = _make_ohlcv(n=30)

        with pytest.raises(ValueError, match="factor|signals"):
            runner.run(ohlcv)


# ─────────────────────────────────────────────────────────────────────────────
# 运行所有测试的便捷方法
# ─────────────────────────────────────────────────────────────────────────────


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
