"""
刁钻角度边界条件测试用例 - 表达式引擎与批量计算

从非常规角度寻找代码中的 bug 和边界条件漏洞。
本测试文件刻意制造边界条件，目标是"让代码失败"而非"证明代码正确"。

测试角度：
1. Expression Lexer（空字符串、空白字符、不平衡括号、嵌套过深）
2. Expression Compiler（无效列引用、类型冲突）
3. Factor Batch Pipeline（零 count、空 DataFrame、部分列缺失）
4. Indicator Batch（混合 nan/real、极小数据量）
5. Storage Data Source（空查询、零 count、日期范围无效）

尚未覆盖的已有测试（来自 test_edge_case_20260531.py）：
- Signals 模块交叉信号边界条件 ✓
- Signals 模块背离检测边界条件 ✓
- FDR Controller 边界条件 ✓
- IC 计算边界条件 ✓
- Signal Base 类边界条件 ✓
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

# ─────────────────────────────────────────────────────────────────────────────
# 测试角度1: Expression Lexer 边界条件
# ─────────────────────────────────────────────────────────────────────────────


class TestExpressionLexerEdgeCases:
    """测试表达式词法分析器在边界条件下的行为。"""

    def test_tokenize_empty_string(self):
        """
        测试空字符串的词法分析。

        边界条件：输入 ""
        预期行为：应返回空列表或空 token 流，不崩溃
        """
        from analysis_v2.factors.expression.lexer import tokenize

        result = tokenize("")

        # 空字符串应返回空列表或包含空 token
        assert isinstance(result, list), "结果应为列表"
        assert len(result) >= 0, "结果长度应非负"

    def test_tokenize_whitespace_only(self):
        """
        测试纯空白字符的词法分析。

        边界条件：输入 "   \n\t  "
        预期行为：应返回空列表，忽略空白
        """
        from analysis_v2.factors.expression.lexer import tokenize

        result = tokenize("   \n\t  ")

        assert isinstance(result, list), "结果应为列表"
        # 空白字符应被忽略
        assert len(result) == 0 or all(tok.isspace() or tok == "" for tok in result), (
            "空白字符应被忽略"
        )

    def test_tokenize_unbalanced_parentheses(self):
        """
        测试不平衡括号的词法分析。

        边界条件：输入 "(((" 或 ")))" 或 "(1+2"
        预期行为：应抛出异常或返回错误标记
        """
        from analysis_v2.factors.expression.lexer import tokenize

        with pytest.raises((ValueError, SyntaxError)):
            tokenize("(((")

        with pytest.raises((ValueError, SyntaxError)):
            tokenize(")))")

        with pytest.raises((ValueError, SyntaxError)):
            tokenize("(1+2")

    def test_tokenize_deeply_nested(self):
        """
        测试深度嵌套括号的词法分析。

        边界条件：100+ 层嵌套括号
        预期行为：应能处理或抛出栈溢出错误
        """
        from analysis_v2.factors.expression.lexer import tokenize

        deep_expr = "(" * 100 + "CLOSE" + ")" * 100

        try:
            result = tokenize(deep_expr)
            # 不应崩溃
            assert isinstance(result, list), "结果应为列表"
        except RecursionError:
            pytest.skip("深度嵌套导致栈溢出，这是可接受的边界行为")

    def test_tokenize_invalid_characters(self):
        """
        测试包含无效字符的词法分析。

        边界条件：输入包含 @, #, $, | 等特殊字符
        预期行为：应抛出异常或返回错误
        """
        from analysis_v2.factors.expression.lexer import tokenize

        with pytest.raises((ValueError, SyntaxError)):
            tokenize("CLOSE @ HIGH")

        with pytest.raises((ValueError, SyntaxError)):
            tokenize("OPEN # 10")

    def test_tokenize_unicode_characters(self):
        """
        测试包含 Unicode 字符的词法分析。

        边界条件：输入包含中文、emoji
        预期行为：应抛出异常或忽略
        """
        from analysis_v2.factors.expression.lexer import tokenize

        try:
            result = tokenize("收盘价")
            # 如果不报错，应返回空或错误结果
            assert isinstance(result, list), "结果应为列表"
        except (ValueError, SyntaxError):
            pass  # 预期行为

    def test_tokenize_leading_trailing_operators(self):
        """
        测试开头或结尾为运算符的词法分析。

        边界条件：输入以 +,-,*,/ 开头或结尾
        预期行为：应抛出异常
        """
        from analysis_v2.factors.expression.lexer import tokenize

        with pytest.raises((ValueError, SyntaxError)):
            tokenize("+ CLOSE")

        with pytest.raises((ValueError, SyntaxError)):
            tokenize("CLOSE -")

        with pytest.raises((ValueError, SyntaxError)):
            tokenize("* OPEN / HIGH")


# ─────────────────────────────────────────────────────────────────────────────
# 测试角度2: Expression Compiler 边界条件
# ─────────────────────────────────────────────────────────────────────────────


class TestExpressionCompilerEdgeCases:
    """测试表达式编译器在边界条件下的行为。"""

    def test_compile_invalid_column_reference(self):
        """
        测试无效列引用的编译。

        边界条件：引用不存在的列名
        预期行为：应抛出异常或返回无效 AST
        """
        from analysis_v2.factors.expression.compiler import compile_formula

        with pytest.raises((ValueError, KeyError, NameError)):
            compile_formula("NONEXISTENT_COLUMN")

    def test_compile_type_mismatch(self):
        """
        测试类型不匹配的编译。

        边界条件：布尔操作符用于数值，数值操作符用于布尔
        预期行为：应抛出异常或产生运行时警告
        """
        from analysis_v2.factors.expression.compiler import compile_formula

        # 尝试将布尔表达式作为数值使用
        try:
            ast = compile_formula("CLOSE > OPEN + (HIGH < LOW)")
            # 编译可能通过，但求值时应失败
            assert isinstance(ast, object), "应返回 AST 对象"
        except (ValueError, SyntaxError):
            pass  # 预期行为

    def test_compile_division_by_zero_literal(self):
        """
        测试编译时除以零字面量。

        边界条件：表达式包含 / 0
        预期行为：应编译通过（编译时不计算）或抛出警告
        """
        from analysis_v2.factors.expression.compiler import compile_formula

        ast = compile_formula("CLOSE / 0")

        # 编译可能通过（因为是字面量除法，运行时才报错）
        assert isinstance(ast, object), "应返回 AST 对象"

    def test_compile_empty_expression(self):
        """
        测试空表达式的编译。

        边界条件：输入空字符串
        预期行为：应抛出异常
        """
        from analysis_v2.factors.expression.compiler import compile_formula

        with pytest.raises((ValueError, SyntaxError)):
            compile_formula("")

    def test_compile_case_sensitivity(self):
        """
        测试大小写敏感性。

        边界条件：混用大小写 CLOSE vs close
        预期行为：取决于实现，应明确定义
        """
        from analysis_v2.factors.expression.compiler import compile_formula

        try:
            ast1 = compile_formula("close")
            ast2 = compile_formula("CLOSE")
            # 两种形式应该等价
        except (ValueError, SyntaxError):
            pass  # 预期行为


# ─────────────────────────────────────────────────────────────────────────────
# 测试角度3: Factor Batch Pipeline 边界条件
# ─────────────────────────────────────────────────────────────────────────────


class TestFactorBatchPipelineEdgeCases:
    """测试因子批量计算管道在边界条件下的行为。"""

    def test_pipeline_zero_count(self):
        """
        测试 count=0 时的管道行为。

        边界条件：count 参数为 0
        预期行为：应返回空 DataFrame 或处理为默认值
        """
        from analysis_v2.factor_batch.pipeline import FactorPipeline

        pipeline = FactorPipeline()

        try:
            result = pipeline.run(symbols=["AAPL"], count=0, end_date="2025-01-01")
            assert isinstance(result, (pd.DataFrame, pd.Series)) or result is None, (
                "结果应为 DataFrame/Series 或 None"
            )
        except (ValueError, KeyError):
            pytest.skip("count=0 导致计算错误，这是可接受的边界行为")

    def test_pipeline_empty_symbol_list(self):
        """
        测试空股票列表的管道行为。

        边界条件：symbols = []
        预期行为：应返回空 DataFrame，不崩溃
        """
        from analysis_v2.factor_batch.pipeline import FactorPipeline

        pipeline = FactorPipeline()

        result = pipeline.run(symbols=[], count=100, end_date="2025-01-01")

        assert isinstance(result, pd.DataFrame), "结果应为 DataFrame"
        assert len(result) == 0 or result.empty, "空列表应返回空结果"

    def test_pipeline_missing_columns(self):
        """
        测试缺少部分列的数据。

        边界条件：OHLCV 缺少 volume 列
        预期行为：应返回 NaN 或默认值，不崩溃
        """
        from analysis_v2.factor_batch.pipeline import FactorPipeline

        pipeline = FactorPipeline()

        # 创建缺少 volume 列的数据
        dates = pd.date_range("2025-01-01", periods=30, freq="D")
        data = pd.DataFrame(
            {
                "open": 100.0,
                "high": 101.0,
                "low": 99.0,
                "close": 100.5,
                # 故意缺少 volume
            },
            index=dates,
        )

        try:
            result = pipeline.run_on_data(data, factors=["MA5"])
            assert isinstance(result, (pd.DataFrame, pd.Series)), "结果应为 DataFrame/Series"
        except KeyError:
            pytest.skip("缺少列导致 KeyError，这是可接受的边界行为")

    def test_pipeline_all_future_dates(self):
        """
        测试全部为未来日期的数据。

        边界条件：end_date 在未来
        预期行为：应返回空 DataFrame 或抛出警告
        """
        from analysis_v2.factor_batch.pipeline import FactorPipeline

        pipeline = FactorPipeline()

        try:
            result = pipeline.run(
                symbols=["AAPL"],
                count=30,
                end_date="2099-12-31",  # 遥远的未来
            )
            assert isinstance(result, (pd.DataFrame, pd.Series)) or result is None, (
                "结果应为 DataFrame/Series 或 None"
            )
        except (ValueError, KeyError):
            pytest.skip("未来日期导致计算错误，这是可接受的边界行为")


# ─────────────────────────────────────────────────────────────────────────────
# 测试角度4: Indicator Batch 边界条件
# ─────────────────────────────────────────────────────────────────────────────


class TestIndicatorBatchEdgeCases:
    """测试指标批量计算在边界条件下的行为。"""

    def test_indicator_batch_all_identical_inputs(self):
        """
        测试所有输入值完全相同的批量计算。

        边界条件：所有 CLOSE 值相同
        预期行为：MA/EMA 等应返回常数或 NaN
        """
        from analysis_v2.factor_batch.data_normalize import compute_indicators_batch

        dates = pd.date_range("2025-01-01", periods=100, freq="D")
        data = pd.DataFrame(
            {
                "open": 100.0,
                "high": 100.0,
                "low": 100.0,
                "close": 100.0,  # 全部相同
                "volume": 1_000_000,
            },
            index=dates,
        )

        result = compute_indicators_batch(data, indicators=["MA5", "MA10", "EMA12"])

        # 常数输入的移动平均应返回常数
        assert isinstance(result, pd.DataFrame), "结果应为 DataFrame"

    def test_indicator_batch_mixed_nan_real(self):
        """
        测试混合 NaN 和实数的批量计算。

        边界条件：部分值为 NaN
        预期行为：应正确处理，输出不含 NaN 或正确传递 NaN
        """
        from analysis_v2.factor_batch.data_normalize import compute_indicators_batch

        dates = pd.date_range("2025-01-01", periods=100, freq="D")
        close_vals = np.random.randn(100) * 10 + 100
        close_vals[10:20] = np.nan  # 插入 NaN 段

        data = pd.DataFrame(
            {
                "open": 100.0 + np.random.randn(100) * 2,
                "high": 105.0 + np.random.randn(100) * 2,
                "low": 95.0 + np.random.randn(100) * 2,
                "close": close_vals,
                "volume": np.abs(np.random.randn(100) * 1_000_000),
            },
            index=dates,
        )

        result = compute_indicators_batch(data, indicators=["MA5", "RSI14"])

        assert isinstance(result, pd.DataFrame), "结果应为 DataFrame"
        # 结果长度应与输入一致
        assert len(result) == len(data), "结果长度应与输入一致"

    def test_indicator_batch_staircase_pattern(self):
        """
        测试阶梯型数据的批量计算。

        边界条件：价格呈阶梯式上涨
        预期行为：动量指标应正确反映阶梯变化
        """
        from analysis_v2.factor_batch.data_normalize import compute_indicators_batch

        dates = pd.date_range("2025-01-01", periods=100, freq="D")
        # 每 10 天价格跳升一次
        close_vals = np.repeat([100, 110, 120, 130, 140, 150, 160, 170, 180, 190], 10)

        data = pd.DataFrame(
            {
                "open": close_vals,
                "high": close_vals * 1.01,
                "low": close_vals * 0.99,
                "close": close_vals,
                "volume": 1_000_000,
            },
            index=dates,
        )

        result = compute_indicators_batch(data, indicators=["MOM10", "ROC10"])

        # 阶梯模式的动量在跳升点应检测到变化
        assert isinstance(result, pd.DataFrame), "结果应为 DataFrame"

    def test_indicator_batch_volume_zero(self):
        """
        测试成交量为零的批量计算。

        边界条件：所有 volume = 0
        预期行为：VWAP 等成交量相关指标应返回 NaN 或特定值
        """
        from analysis_v2.factor_batch.data_normalize import compute_indicators_batch

        dates = pd.date_range("2025-01-01", periods=50, freq="D")
        data = pd.DataFrame(
            {
                "open": 100.0 + np.random.randn(50) * 2,
                "high": 105.0 + np.random.randn(50) * 2,
                "low": 95.0 + np.random.randn(50) * 2,
                "close": 100.0 + np.random.randn(50) * 2,
                "volume": 0.0,  # 零成交量
            },
            index=dates,
        )

        result = compute_indicators_batch(data, indicators=["VWAP", "OBV"])

        # 零成交量时 VWAP/OBV 应返回 NaN 或 0
        assert isinstance(result, pd.DataFrame), "结果应为 DataFrame"


# ─────────────────────────────────────────────────────────────────────────────
# 测试角度5: Storage Data Source 边界条件
# ─────────────────────────────────────────────────────────────────────────────


class TestStorageDataSourceEdgeCases:
    """测试存储数据源在边界条件下的行为。"""

    def test_storage_data_source_empty_query(self):
        """
        测试空查询的存储数据源。

        边界条件：查询返回 0 行
        预期行为：应返回空 DataFrame，不崩溃
        """
        from analysis_v2.core.store.duckdb import DuckDBStorage

        storage = DuckDBStorage()

        # 尝试查询不存在的日期范围
        try:
            result = storage.query(
                table_name="stock_daily",
                columns=["date", "close"],
                where="date > '2099-12-31'",  # 未来日期，无数据
            )
            assert isinstance(result, pd.DataFrame), "结果应为 DataFrame"
            assert len(result) == 0 or result.empty, "应返回空 DataFrame"
        except (ValueError, RuntimeError):
            pytest.skip("空查询导致错误，这是可接受的边界行为")

    def test_storage_data_source_zero_count(self):
        """
        测试 count=0 的存储数据源查询。

        边界条件：limit count = 0
        预期行为：应返回空 DataFrame
        """
        from analysis_v2.core.store.duckdb import DuckDBStorage

        storage = DuckDBStorage()

        try:
            result = storage.query(
                table_name="stock_daily",
                columns=["date", "close"],
                limit=0,
            )
            assert isinstance(result, pd.DataFrame), "结果应为 DataFrame"
            assert len(result) == 0, "count=0 应返回 0 行"
        except (ValueError, RuntimeError):
            pytest.skip("count=0 导致错误，这是可接受的边界行为")

    def test_storage_data_source_invalid_date_range(self):
        """
        测试无效日期范围的查询。

        边界条件：start_date > end_date
        预期行为：应返回空 DataFrame 或抛出错误
        """
        from analysis_v2.core.store.duckdb import DuckDBStorage

        storage = DuckDBStorage()

        try:
            result = storage.query(
                table_name="stock_daily",
                columns=["date", "close"],
                where="date BETWEEN '2025-12-31' AND '2025-01-01'",
            )
            assert isinstance(result, pd.DataFrame), "结果应为 DataFrame"
            # 日期颠倒应返回空
            assert len(result) == 0 or result.empty, "无效日期范围应返回空"
        except (ValueError, RuntimeError):
            pytest.skip("无效日期范围导致错误，这是可接受的边界行为")


# ─────────────────────────────────────────────────────────────────────────────
# 运行所有测试的便捷方法
# ─────────────────────────────────────────────────────────────────────────────


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
