"""pytest 配置和 fixtures"""

import pytest
import pandas as pd
from datetime import datetime


@pytest.fixture
def valid_dataframe():
    """创建有效的测试 DataFrame"""
    return pd.DataFrame({
        "open": [1.0, 2.0],
        "high": [2.0, 3.0],
        "low": [0.5, 1.5],
        "close": [1.5, 2.5],
        "volume": [1000.0, 2000.0],
        "amount": [10000.0, 20000.0],
    }, index=pd.to_datetime(["2024-01-01", "2024-01-02"]))


@pytest.fixture
def empty_dataframe():
    """创建空的测试 DataFrame"""
    return pd.DataFrame()


@pytest.fixture
def valid_symbols():
    """有效的股票代码列表"""
    return ["600519", "000001", "300001", "430001"]


@pytest.fixture
def valid_dates():
    """有效的日期范围"""
    return {
        "start_date": "2024-01-01",
        "end_date": "2024-12-31",
    }


@pytest.fixture
def valid_adjust_types():
    """有效的复权类型列表"""
    return ["qfq", "hfq", "none"]


@pytest.fixture
def stock_code_test_cases():
    """股票代码测试用例

    Returns:
        List[Tuple[str, str, str]]: (input, expected_code, expected_exchange)
    """
    return [
        # 纯数字
        ("600519", "600519", ".XSHG"),
        ("000001", "000001", ".XSHE"),
        ("300001", "300001", ".XSHE"),
        ("430001", "430001", ".BJ"),
        # Sina格式
        ("sh600519", "600519", ".XSHG"),
        ("sz000001", "000001", ".XSHE"),
        ("bj430001", "430001", ".BJ"),
        # 大写后缀
        ("600519.SH", "600519", ".XSHG"),
        ("000001.SZ", "000001", ".XSHE"),
        ("430001.BJ", "430001", ".BJ"),
        # 标准后缀
        ("600519.XSHG", "600519", ".XSHG"),
        ("000001.XSHE", "000001", ".XSHE"),
        # 东方财富格式
        ("1.600519", "600519", ".XSHG"),
        ("0.000001", "000001", ".XSHE"),
    ]


@pytest.fixture
def invalid_stock_code_test_cases():
    """无效股票代码测试用例

    Returns:
        List[Tuple[str, Exception]]: (input, expected_exception_type)
    """
    return [
        ("12345", Exception),        # 不足6位
        ("1234567", Exception),       # 超过6位
        ("abcdef", Exception),        # 非数字
        ("", Exception),              # 空字符串
        ("712345", Exception),        # 非法前缀
        (123456, Exception),          # int类型
        (None, Exception),            # None
    ]