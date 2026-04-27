"""get_stock_daily 接口校验器测试

测试覆盖：
1. 股票代码格式兼容性测试
2. 参数校验测试
3. 返回值校验测试
4. NaN/空值处理测试
5. 边界条件测试
"""

import pytest
import pandas as pd
from datetime import datetime
from typing import List

from common import (
    ParameterTypeError,
    ParameterFormatError,
    ParameterValueError,
    ParameterConstraintError,
    ReturnTypeError,
    ReturnStructureError,
    normalize_stock_code,
    parse_stock_code,
)

from validator import (
    validate_params,
    validate_result,
    validate_result_with_ranges,
    validate_params_and_result,
    parse_symbol,
)


# =============================================================================
# 股票代码格式兼容性测试
# =============================================================================

class TestStockCodeFormatCompatibility:
    """股票代码格式兼容性测试

    支持的格式：
    1. 纯数字: "600519" → "600519"
    2. Sina格式: "sh600519" → "600519"
    3. 大写后缀: "600519.SH" → "600519"
    4. 标准后缀: "600519.XSHG" → "600519"
    5. 东方财富格式: "1.600519" → "600519"
    """

    @pytest.mark.parametrize("symbol,expected_code,expected_exchange", [
        # 纯数字格式（上海）
        ("600519", "600519", ".XSHG"),
        ("600000", "600000", ".XSHG"),
        ("688001", "688001", ".XSHG"),  # 科创板
        # 纯数字格式（深圳）
        ("000001", "000001", ".XSHE"),
        ("000002", "000002", ".XSHE"),
        ("300001", "300001", ".XSHE"),  # 创业板
        # 北京
        ("430001", "430001", ".BJ"),
        ("870001", "870001", ".BJ"),
        # Sina格式（上海）
        ("sh600519", "600519", ".XSHG"),
        ("sh600000", "600000", ".XSHG"),
        ("SH600519", "600519", ".XSHG"),  # 大写
        # Sina格式（深圳）
        ("sz000001", "000001", ".XSHE"),
        ("SZ000001", "000001", ".XSHE"),  # 大写
        # Sina格式（北京）
        ("bj430001", "430001", ".BJ"),
        ("BJ430001", "430001", ".BJ"),  # 大写
        # 大写后缀格式（上海）
        ("600519.SH", "600519", ".XSHG"),
        ("600000.SH", "600000", ".XSHG"),
        # 大写后缀格式（深圳）
        ("000001.SZ", "000001", ".XSHE"),
        ("300001.SZ", "300001", ".XSHE"),
        # 大写后缀格式（北京）
        ("430001.BJ", "430001", ".BJ"),
        # 标准后缀格式（上海）
        ("600519.XSHG", "600519", ".XSHG"),
        ("600000.XSHG", "600000", ".XSHG"),
        # 标准后缀格式（深圳）
        ("000001.XSHE", "000001", ".XSHE"),
        ("300001.XSHE", "300001", ".XSHE"),
        # 标准后缀格式（北京）
        ("430001.BJ", "430001", ".BJ"),
        # 东方财富格式（上海）
        ("1.600519", "600519", ".XSHG"),
        ("1.600000", "600000", ".XSHG"),
        # 东方财富格式（深圳）
        ("0.000001", "000001", ".XSHE"),
        ("0.300001", "300001", ".XSHE"),
    ])
    def test_parse_symbol_variants(self, symbol, expected_code, expected_exchange):
        """测试股票代码各种合法格式的解析"""
        code, exchange = parse_symbol(symbol)
        assert code == expected_code, f"代码不匹配: {code} != {expected_code}"
        assert exchange == expected_exchange, f"交易所不匹配: {exchange} != {expected_exchange}"

    @pytest.mark.parametrize("symbol,expected", [
        # 纯数字
        ("600519", "600519"),
        ("000001", "000001"),
        # Sina格式
        ("sh600519", "600519"),
        ("sz000001", "000001"),
        ("bj430001", "430001"),
        # 大写后缀
        ("600519.SH", "600519"),
        ("000001.SZ", "000001"),
        ("430001.BJ", "430001"),
        # 标准后缀
        ("600519.XSHG", "600519"),
        ("000001.XSHE", "000001"),
        # 东方财富格式
        ("1.600519", "600519"),
        ("0.000001", "000001"),
        # 带空格（应该被正确处理）
        ("  600519  ", "600519"),
        ("sh600519 ", "600519"),
    ])
    def test_normalize_stock_code_variants(self, symbol, expected):
        """测试标准化股票代码"""
        result = normalize_stock_code(symbol)
        assert result == expected, f"标准化失败: {result} != {expected}"

    @pytest.mark.parametrize("invalid_symbol,expected_error", [
        # 长度错误
        ("12345", ParameterFormatError),      # 不足6位
        ("1234567", ParameterFormatError),     # 超过6位
        ("", ParameterFormatError),            # 空字符串
        # 非数字
        ("abcdef", ParameterFormatError),      # 字母
        ("60051a", ParameterFormatError),      # 混合
        # 非法前缀
        ("712345", ParameterValueError),       # 7开头（不存在）
        ("512345", ParameterValueError),       # 5开头（不存在）
        # 类型错误
        (123456, ParameterTypeError),          # int类型
        (None, ParameterTypeError),            # None
        # 东方财富非法市场码
        ("2.600519", ParameterFormatError),    # 市场码2不存在
        ("99.000001", ParameterFormatError),   # 市场码99不存在
    ])
    def test_invalid_symbol_formats(self, invalid_symbol, expected_error):
        """测试非法股票代码格式"""
        with pytest.raises(expected_error):
            parse_symbol(invalid_symbol)

    def test_invalid_symbol_error_message(self):
        """测试错误信息包含有用信息"""
        with pytest.raises((ParameterFormatError, ParameterValueError)) as exc_info:
            parse_symbol("12345")
        assert "12345" in str(exc_info.value)


# =============================================================================
# 参数校验测试
# =============================================================================

class TestParameterValidation:
    """参数校验测试"""

    @pytest.mark.parametrize("symbol", [
        "600519",
        "sh600519",
        "600519.SH",
        "600519.XSHG",
        "1.600519",
    ])
    def test_valid_symbol_formats(self, symbol):
        """测试合法股票代码格式"""
        result = validate_params(symbol=symbol)
        assert result["symbol"] == "600519"
        assert result["exchange"] == ".XSHG"

    @pytest.mark.parametrize("start_date,end_date,is_valid", [
        # 合法日期
        ("2024-01-01", "2024-12-31", True),
        ("2024-01-01", "2024-01-01", True),  # 同一天
        (None, None, True),                   # 都为None
        ("2024-01-01", None, True),           # 只有开始日期
        (None, "2024-12-31", True),           # 只有结束日期
        # 非法日期格式
        ("2024-1-1", "2024-12-31", False),    # 缺少前导零
        ("2024/01/01", "2024-12-31", False),   # 斜杠分隔
        ("24-01-01", "2024-12-31", False),     # 两位年份
        ("2024-13-01", "2024-12-31", False),   # 无效月份
        ("2024-02-29", "2024-12-31", False),   # 非闰年2月29
        ("2023-02-29", "2023-12-31", False),   # 2023不是闰年
        # 范围错误
        ("2024-12-31", "2024-01-01", False),   # start > end
    ])
    def test_date_format_validation(self, start_date, end_date, is_valid):
        """测试日期格式校验"""
        if is_valid:
            result = validate_params(
                symbol="600519",
                start_date=start_date,
                end_date=end_date
            )
            assert result["start_date"] == start_date
            assert result["end_date"] == end_date
        else:
            with pytest.raises((ParameterFormatError, ParameterValueError)):
                validate_params(
                    symbol="600519",
                    start_date=start_date,
                    end_date=end_date
                )

    @pytest.mark.parametrize("count,is_valid", [
        # 合法值
        (1, True),
        (100, True),
        (10000, True),      # 最大值
        (None, True),       # None可接受
        # 非法值
        (0, False),          # 必须 > 0
        (-1, False),        # 不能为负
        (-100, False),      # 负数
        (10001, False),     # 超过最大值
    ])
    def test_count_validation(self, count, is_valid):
        """测试 count 参数校验"""
        if is_valid:
            result = validate_params(symbol="600519", count=count)
            assert result["count"] == count
        else:
            with pytest.raises(ParameterValueError):
                validate_params(symbol="600519", count=count)

    def test_count_type_validation(self):
        """测试 count 类型校验"""
        with pytest.raises(ParameterTypeError):
            validate_params(symbol="600519", count="100")

        with pytest.raises(ParameterTypeError):
            validate_params(symbol="600519", count=100.0)

        with pytest.raises(ParameterTypeError):
            validate_params(symbol="600519", count=True)

    @pytest.mark.parametrize("adjust,expected", [
        # 合法值
        ("qfq", "qfq"),
        ("hfq", "hfq"),
        ("none", "none"),
        ("QFQ", "qfq"),      # 大写转小写
        ("None", "none"),    # 大写
        # 默认值
        (None, "qfq"),       # None 默认为 qfq
        ("", "qfq"),         # 空字符串默认为 qfq
        ("  ", "qfq"),       # 空白字符串默认为 qfq
    ])
    def test_adjust_enum_validation(self, adjust, expected):
        """测试 adjust 枚举值校验"""
        result = validate_params(symbol="600519", adjust=adjust)
        assert result["adjust"] == expected

    @pytest.mark.parametrize("invalid_adjust", [
        "qfq1",      # 变体
        "NONE",      # 虽然会转小写，但原值不在集合中
        "front",     # 非标准值
        "back",      # 非标准值
        "invalid",   # 非标准值
    ])
    def test_invalid_adjust_values(self, invalid_adjust):
        """测试非法 adjust 值"""
        with pytest.raises(ParameterValueError):
            validate_params(symbol="600519", adjust=invalid_adjust)

    def test_count_and_date_mutually_exclusive(self):
        """测试 count 与 start_date/end_date 互斥"""
        with pytest.raises(ParameterConstraintError):
            validate_params(
                symbol="600519",
                start_date="2024-01-01",
                end_date="2024-12-31",
                count=100
            )

        with pytest.raises(ParameterConstraintError):
            validate_params(
                symbol="600519",
                start_date="2024-01-01",
                count=100
            )

        with pytest.raises(ParameterConstraintError):
            validate_params(
                symbol="600519",
                end_date="2024-12-31",
                count=100
            )


# =============================================================================
# 返回值校验测试
# =============================================================================

class TestReturnValidation:
    """返回值校验测试"""

    def test_valid_result(self):
        """测试有效返回数据"""
        df = pd.DataFrame({
            "open": [1.0, 2.0],
            "high": [2.0, 3.0],
            "low": [0.5, 1.5],
            "close": [1.5, 2.5],
            "volume": [1000.0, 2000.0],
            "amount": [10000.0, 20000.0],
        }, index=pd.to_datetime(["2024-01-01", "2024-01-02"]))

        result = validate_result(df)
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 2
        assert list(result.columns) == ["open", "high", "low", "close", "volume", "amount"]

    def test_empty_dataframe_acceptable(self):
        """测试空 DataFrame 可接受"""
        df = pd.DataFrame()
        result = validate_result(df)
        assert result.empty

    def test_missing_required_columns(self):
        """测试缺少必需列抛异常"""
        df = pd.DataFrame({
            "open": [1.0],
            "close": [2.0],
            # 缺少 high, low
        }, index=pd.to_datetime(["2024-01-01"]))

        with pytest.raises(ReturnStructureError) as exc_info:
            validate_result(df)

        assert "high" in str(exc_info.value) or "low" in str(exc_info.value)

    def test_wrong_index_type(self):
        """测试错误 index 类型"""
        df = pd.DataFrame({
            "open": [1.0],
            "high": [2.0],
            "low": [0.5],
            "close": [1.5],
        }, index=[0])  # 整数 index，不是 DatetimeIndex

        with pytest.raises(ReturnStructureError) as exc_info:
            validate_result(df)

        assert "DatetimeIndex" in str(exc_info.value)

    def test_return_type_wrong(self):
        """测试返回类型错误"""
        with pytest.raises(ReturnTypeError):
            validate_result([1, 2, 3])  # list instead of DataFrame

        with pytest.raises(ReturnTypeError):
            validate_result(None)

        with pytest.raises(ReturnTypeError):
            validate_result("not a dataframe")

    def test_result_with_optional_columns(self):
        """测试包含可选列的结果"""
        df = pd.DataFrame({
            "open": [1.0],
            "high": [2.0],
            "low": [0.5],
            "close": [1.5],
            "volume": [1000.0],
            "amount": [10000.0],
            "turnover_rate": [5.0],
        }, index=pd.to_datetime(["2024-01-01"]))

        result = validate_result(df)
        assert "turnover_rate" in result.columns

    def test_result_without_optional_columns(self):
        """测试不包含可选列的结果（但必需列完整）"""
        df = pd.DataFrame({
            "open": [1.0],
            "high": [2.0],
            "low": [0.5],
            "close": [1.5],
        }, index=pd.to_datetime(["2024-01-01"]))

        result = validate_result(df)
        assert list(result.columns) == ["open", "high", "low", "close"]


# =============================================================================
# NaN 处理测试
# =============================================================================

class TestNaNHandling:
    """NaN 值处理测试"""

    def test_partial_nan_acceptable(self):
        """测试部分 NaN 可接受"""
        df = pd.DataFrame({
            "open": [1.0, float('nan')],
            "high": [2.0, 3.0],
            "low": [0.5, 1.5],
            "close": [1.5, 2.5],
            "volume": [1000.0, 2000.0],
            "amount": [10000.0, 20000.0],
        }, index=pd.to_datetime(["2024-01-01", "2024-01-02"]))

        result = validate_result(df)
        assert pd.isna(result.loc["2024-01-02", "open"])

    def test_all_core_columns_nan_raises_error(self):
        """测试所有核心列全为 NaN 抛异常"""
        df = pd.DataFrame({
            "open": [float('nan'), float('nan')],
            "high": [float('nan'), float('nan')],
            "low": [float('nan'), float('nan')],
            "close": [float('nan'), float('nan')],
            "volume": [1000.0, 2000.0],
            "amount": [10000.0, 20000.0],
        }, index=pd.to_datetime(["2024-01-01", "2024-01-02"]))

        with pytest.raises(ReturnStructureError):
            validate_result(df)

    def test_single_row_all_nan(self):
        """测试单行数据全为 NaN"""
        df = pd.DataFrame({
            "open": [float('nan')],
            "high": [float('nan')],
            "low": [float('nan')],
            "close": [float('nan')],
        }, index=pd.to_datetime(["2024-01-01"]))

        with pytest.raises(ReturnStructureError):
            validate_result(df)


# =============================================================================
# 数值范围测试
# =============================================================================

class TestValueRanges:
    """数值范围测试"""

    def test_valid_values(self):
        """测试有效数值"""
        df = pd.DataFrame({
            "open": [1.0, 2.0],
            "high": [2.0, 3.0],
            "low": [0.5, 1.5],
            "close": [1.5, 2.5],
            "volume": [1000.0, 2000.0],
            "amount": [10000.0, 20000.0],
            "turnover_rate": [5.0, 10.0],
        }, index=pd.to_datetime(["2024-01-01", "2024-01-02"]))

        result = validate_result_with_ranges(df)
        assert len(result) == 2

    def test_negative_price_raises_error(self):
        """测试负价格抛异常"""
        df = pd.DataFrame({
            "open": [-1.0],
            "high": [2.0],
            "low": [0.5],
            "close": [1.5],
            "volume": [1000.0],
            "amount": [10000.0],
        }, index=pd.to_datetime(["2024-01-01"]))

        with pytest.raises(Exception):  # 具体异常类型取决于实现
            validate_result_with_ranges(df)

    def test_turnover_rate_out_of_range(self):
        """测试换手率超出范围"""
        df = pd.DataFrame({
            "open": [1.0],
            "high": [2.0],
            "low": [0.5],
            "close": [1.5],
            "volume": [1000.0],
            "amount": [10000.0],
            "turnover_rate": [150.0],  # 超出 [0, 100]
        }, index=pd.to_datetime(["2024-01-01"]))

        with pytest.raises(Exception):
            validate_result_with_ranges(df)


# =============================================================================
# 边界条件测试
# =============================================================================

class TestBoundaryConditions:
    """边界条件测试"""

    def test_max_count(self):
        """测试最大 count 值"""
        result = validate_params(symbol="600519", count=10000)
        assert result["count"] == 10000

    def test_count_exceeds_max(self):
        """测试 count 超出最大值"""
        with pytest.raises(ParameterValueError):
            validate_params(symbol="600519", count=10001)

    def test_all_columns_present(self):
        """测试所有可能的列都存在"""
        df = pd.DataFrame({
            "open": [1.0],
            "high": [2.0],
            "low": [0.5],
            "close": [1.5],
            "volume": [1000.0],
            "amount": [10000.0],
            "turnover_rate": [5.0],
        }, index=pd.to_datetime(["2024-01-01"]))

        result = validate_result(df)
        assert len(result.columns) == 7

    def test_underscore_column_names(self):
        """测试下划线条纹名"""
        df = pd.DataFrame({
            "open": [1.0],
            "high": [2.0],
            "low": [0.5],
            "close": [1.5],
        }, index=pd.to_datetime(["2024-01-01"]))
        df.columns = ["open_", "high_", "low_", "close_"]

        with pytest.raises(ReturnStructureError):
            validate_result(df)


# =============================================================================
# 集成测试
# =============================================================================

class TestIntegration:
    """集成测试"""

    def test_complete_validation_flow(self):
        """测试完整校验流程"""
        params = validate_params(
            symbol="sh600519",
            start_date="2024-01-01",
            end_date="2024-12-31",
            adjust="qfq"
        )

        assert params["symbol"] == "600519"
        assert params["exchange"] == ".XSHG"
        assert params["start_date"] == "2024-01-01"
        assert params["end_date"] == "2024-12-31"
        assert params["adjust"] == "qfq"

        df = pd.DataFrame({
            "open": [1.0, 2.0],
            "high": [2.0, 3.0],
            "low": [0.5, 1.5],
            "close": [1.5, 2.5],
            "volume": [1000.0, 2000.0],
            "amount": [10000.0, 20000.0],
        }, index=pd.to_datetime(["2024-01-01", "2024-01-02"]))

        params["validated_result"] = validate_result(df)
        assert len(params["validated_result"]) == 2

    def test_params_and_result_combined(self):
        """测试参数和结果一起校验"""
        df = pd.DataFrame({
            "open": [1.0],
            "high": [2.0],
            "low": [0.5],
            "close": [1.5],
            "volume": [1000.0],
            "amount": [10000.0],
        }, index=pd.to_datetime(["2024-01-01"]))

        result = validate_params_and_result(
            symbol="1.600519",
            start_date="2024-01-01",
            count=None,
            adjust="hfq",
            result=df
        )

        assert result["symbol"] == "600519"
        assert result["adjust"] == "hfq"
        assert result["validated_result"] is not None
        assert len(result["validated_result"]) == 1


# =============================================================================
# 辅助函数
# =============================================================================

def create_valid_dataframe() -> pd.DataFrame:
    """创建有效的测试 DataFrame"""
    return pd.DataFrame({
        "open": [1.0, 2.0],
        "high": [2.0, 3.0],
        "low": [0.5, 1.5],
        "close": [1.5, 2.5],
        "volume": [1000.0, 2000.0],
        "amount": [10000.0, 20000.0],
    }, index=pd.to_datetime(["2024-01-01", "2024-01-02"]))


def create_empty_dataframe() -> pd.DataFrame:
    """创建空的测试 DataFrame"""
    return pd.DataFrame()