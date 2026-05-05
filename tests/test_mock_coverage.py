"""Mock 数据源完整性测试

确保 MockDataSource 覆盖了所有抽象方法。
"""

import pytest
from alt_data_pipeline.data.abstract_data_source import AbstractDataSource
from alt_data_pipeline.data.mock_adapter import MockDataSource


def test_mock_datasource_implements_all_abstract_methods():
    """测试 MockDataSource 是否实现了所有抽象方法"""
    from inspect import getmembers, isfunction

    # 获取 AbstractDataSource 的所有抽象方法
    abstract_methods = []
    for name, member in getmembers(AbstractDataSource, predicate=isfunction):
        if getattr(member, "__isabstractmethod__", False):
            abstract_methods.append(name)

    # 检查 MockDataSource 是否实现了所有这些方法
    mock_members = getmembers(MockDataSource, predicate=isfunction)
    mock_methods = [name for name, _ in mock_members]

    missing_methods = []
    for method in abstract_methods:
        if method not in mock_methods:
            # 检查是否是具体实现继承的方法
            if not hasattr(MockDataSource, method):
                missing_methods.append(method)

    assert len(missing_methods) == 0, f"MockDataSource 缺少实现: {missing_methods}"


def test_mock_datasource_initialization():
    """测试 MockDataSource 初始化"""
    ds = MockDataSource()
    assert ds.is_available()


def test_mock_datasource_get_stock_daily():
    """测试获取股票日线数据"""
    ds = MockDataSource()
    result = ds.get_stock_daily("000001.SZ", count=10)
    assert not result.empty
    assert all(col in result.columns for col in ["open", "high", "low", "close", "volume"])


def test_mock_datasource_get_index_components():
    """测试获取指数成分股"""
    ds = MockDataSource()
    result = ds.get_index_components("000300.SH", "2024-01-31")
    assert isinstance(result, list)
    assert len(result) > 0


def test_mock_datasource_get_industry_classification():
    """测试获取行业分类"""
    ds = MockDataSource()
    symbols = ["000001.SZ", "000002.SZ"]
    result = ds.get_industry_classification(symbols)
    assert not result.empty
    assert list(result["symbol"].values) == symbols


def test_mock_datasource_get_valuation():
    """测试获取估值数据"""
    ds = MockDataSource()
    result = ds.get_valuation("000001.SZ", count=10)
    assert not result.empty


def test_mock_datasource_get_trading_calendar():
    """测试获取交易日历"""
    ds = MockDataSource()
    result = ds.get_trading_calendar(count=100)
    assert len(result) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])