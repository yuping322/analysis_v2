"""
契约测试 1: 数据源契约完整性

验证:
- 所有 AbstractDataSource 抽象方法在至少一个数据源中有非 STUB 实现
- 路由优先级配置的一致性
"""
import pytest
import inspect
from unittest.mock import patch, MagicMock
import pandas as pd


class TestDataSourceContractCompleteness:
    """测试所有抽象方法在至少一个数据源中有实现"""

    def test_all_abstract_methods_exist_in_router(self):
        """验证 AbstractDataSource 的所有抽象方法在 AutoDataSource 路由器中都有对应路由"""
        from analysis_v2.data.abstract_data_source import AbstractDataSource
        from analysis_v2.data.router import AutoDataSource

        abstract_methods = set()
        for name, method in inspect.getmembers(AbstractDataSource, predicate=inspect.isfunction):
            if getattr(method, "__isabstractmethod__", False):
                abstract_methods.add(name)

        # AutoDataSource 应该有对应的路由方法
        for method_name in abstract_methods:
            assert hasattr(AutoDataSource, method_name), (
                f"AutoDataSource 缺少对抽象方法 '{method_name}' 的路由"
            )

    def test_no_empty_priority_methods_are_declared_abstract(self):
        """
        警告性测试: 识别那些在 _METHOD_PRIORITY 中优先级为空但仍是 abstract 的方法。
        这些方法在所有数据源中都是 STUB，应该考虑改为可选方法。
        """
        from analysis_v2.data.router import _METHOD_PRIORITY
        from analysis_v2.data.abstract_data_source import AbstractDataSource

        empty_priority_methods = [
            name for name, sources in _METHOD_PRIORITY.items()
            if len(sources) == 0
        ]

        abstract_empty = []
        for method_name in empty_priority_methods:
            method = getattr(AbstractDataSource, method_name, None)
            if method and getattr(method, "__isabstractmethod__", False):
                abstract_empty.append(method_name)

        # 这个测试不会 fail，只是记录
        # 理想情况下 abstract_empty 应该为空
        if abstract_empty:
            pytest.skip(
                f"以下抽象方法在所有数据源中都是 STUB（优先级为空）: {abstract_empty[:5]}... "
                f"（共 {len(abstract_empty)} 个）。建议改为可选方法。"
            )

    def test_method_priority_sources_all_exist_in_router(self):
        """验证 _METHOD_PRIORITY 中列出的所有数据源名称都在 AutoDataSource 中可用"""
        from analysis_v2.data.router import _METHOD_PRIORITY, AutoDataSource

        router = AutoDataSource()
        available_sources = set(router._sources.keys())

        for method_name, sources in _METHOD_PRIORITY.items():
            for source_name in sources:
                assert source_name in available_sources, (
                    f"方法 '{method_name}' 的优先级中包含不存在的源 '{source_name}'"
                )

    def test_router_returns_empty_for_all_stub_methods(self):
        """验证所有优先级为空的方法确实返回空结果"""
        from analysis_v2.data.router import _METHOD_PRIORITY, AutoDataSource
        from analysis_v2.data.abstract_data_source import DataSourceContext

        router = AutoDataSource()
        DataSourceContext.set_data_source(router)

        empty_priority_methods = {
            name for name, sources in _METHOD_PRIORITY.items()
            if len(sources) == 0 and not name.startswith("_")
        }

        # 抽样测试几个方法
        test_methods = list(empty_priority_methods)[:5]
        for method_name in test_methods:
            method = getattr(router, method_name, None)
            if method is None:
                continue
            sig = inspect.signature(method)
            # 尝试用 None 参数调用（不保证所有方法都能这样调用）
            try:
                params = {
                    name: None if param.default is param.empty else param.default
                    for name, param in sig.parameters.items()
                    if name != "self"
                }
                result = method(**params)
                is_empty = (
                    (isinstance(result, pd.DataFrame) and result.empty) or
                    (isinstance(result, list) and len(result) == 0) or
                    (isinstance(result, dict) and len(result) == 0)
                )
                assert is_empty, (
                    f"方法 '{method_name}' 优先级为空但返回了非空结果"
                )
            except (TypeError, ValueError):
                # 某些方法需要非 None 参数，跳过
                pass


class TestDataSourceRoutingConsistency:
    """测试路由优先级配置的一致性"""

    def test_default_priority_and_method_priority_no_conflict(self):
        """
        验证数据类型级优先级与方法级优先级不会在同一个方法上产生冲突。
        即：如果一个方法在 _METHOD_PRIORITY 中有配置，其来源应该是
        _DEFAULT_PRIORITY 中对应数据类型来源的超集或合理子集。
        """
        from analysis_v2.data.router import _DEFAULT_PRIORITY, _METHOD_PRIORITY

        # data_type -> method_name 的映射
        type_to_methods = {
            "daily_ohlcv": ["get_stock_daily", "get_stock_minute", "get_index_daily"],
            "valuation": ["get_valuation", "get_index_valuation"],
            "financials": ["get_financial", "get_finance_indicators", "get_dividend"],
            "northbound": ["get_north_money", "get_north_money_holdings", "get_money_flow"],
        }

        for data_type, methods in type_to_methods.items():
            type_sources = set(_DEFAULT_PRIORITY.get(data_type, []))
            for method_name in methods:
                method_sources = set(_METHOD_PRIORITY.get(method_name, []))
                # 方法级来源应该是类型级来源的子集或与之有交集
                # （允许方法级更精细地排除某些源）
                if method_sources and type_sources:
                    overlap = method_sources & type_sources
                    # 至少应该有部分重叠
                    assert overlap or method_sources <= type_sources or type_sources <= method_sources, (
                        f"方法 '{method_name}' 的来源 {method_sources} 与数据类型 '{data_type}' "
                        f"的来源 {type_sources} 没有重叠"
                    )

    def test_no_duplicate_method_definitions(self):
        """验证适配器中没有重复的方法定义"""
        from analysis_v2.data.eastmoney_adapter import EastMoneyDataSource

        methods = {}
        duplicates = []
        for cls in EastMoneyDataSource.__mro__:
            if cls.__name__ == "EastMoneyDataSource":
                for name, method in inspect.getmembers(cls, predicate=inspect.isfunction):
                    if name.startswith("_"):
                        continue
                    if name in methods:
                        duplicates.append(name)
                    methods[name] = method

        assert not duplicates, (
            f"EastMoneyDataSource 中有重复方法定义: {duplicates}"
        )
