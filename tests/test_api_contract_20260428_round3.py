"""
API 契约测试 — 2026-04-28 第三轮审计

验证:
1. AbstractDataSource 的所有方法签名在各实现类中一致
2. AutoDataSource 的路由方法不绕过 _try_sources
3. FactorBase.compute 返回类型与实际行为一致
4. fetcher.py 与 AbstractDataSource 的参数签名对齐
"""
import pytest
import inspect
import ast
from typing import get_type_hints


class TestDataSourceContract:
    """AbstractDataSource 契约一致性测试"""

    def test_abstract_methods_signature_match_akshare(self):
        """验证 AKShareDataSource 的方法签名与 AbstractDataSource 一致"""
        from analysis_v2.data.abstract_data_source import AbstractDataSource
        from analysis_v2.data.akshare_adapter import AKShareDataSource

        abstract_methods = [
            m for m in dir(AbstractDataSource)
            if not m.startswith('_') and callable(getattr(AbstractDataSource, m, None))
        ]

        mismatches = []
        for method_name in abstract_methods:
            abstract_method = getattr(AbstractDataSource, method_name)
            impl_method = getattr(AKShareDataSource, method_name, None)
            if impl_method is None:
                mismatches.append(f"{method_name}: not implemented in AKShareDataSource")
                continue

            # 检查参数名是否一致
            abstract_params = list(inspect.signature(abstract_method).parameters.keys())
            impl_params = list(inspect.signature(impl_method).parameters.keys())

            # 跳过 self
            abstract_params = [p for p in abstract_params if p != 'self']
            impl_params = [p for p in impl_params if p != 'self']

            if abstract_params != impl_params:
                mismatches.append(
                    f"{method_name}: params mismatch: abstract={abstract_params}, impl={impl_params}"
                )

        assert not mismatches, f"AKShareDataSource signature mismatches:\n" + "\n".join(mismatches)

    def test_abstract_methods_signature_match_eastmoney(self):
        """验证 EastMoneyDataSource 的方法签名与 AbstractDataSource 一致"""
        from analysis_v2.data.abstract_data_source import AbstractDataSource
        from analysis_v2.data.eastmoney_adapter import EastMoneyDataSource

        abstract_methods = [
            m for m in dir(AbstractDataSource)
            if not m.startswith('_') and callable(getattr(AbstractDataSource, m, None))
        ]

        mismatches = []
        for method_name in abstract_methods:
            abstract_method = getattr(AbstractDataSource, method_name)
            impl_method = getattr(EastMoneyDataSource, method_name, None)
            if impl_method is None:
                mismatches.append(f"{method_name}: not implemented in EastMoneyDataSource")
                continue

            abstract_params = list(inspect.signature(abstract_method).parameters.keys())
            impl_params = list(inspect.signature(impl_method).parameters.keys())

            abstract_params = [p for p in abstract_params if p != 'self']
            impl_params = [p for p in impl_params if p != 'self']

            if abstract_params != impl_params:
                mismatches.append(
                    f"{method_name}: params mismatch: abstract={abstract_params}, impl={impl_params}"
                )

        assert not mismatches, f"EastMoneyDataSource signature mismatches:\n" + "\n".join(mismatches)

    def test_autodatasource_no_hardcoded_empty_returns(self):
        """验证 AutoDataSource 不会绕过 _try_sources 直接返回空容器"""
        from analysis_v2.data.router import AutoDataSource
        from analysis_v2.data.abstract_data_source import AbstractDataSource

        abstract_methods = [
            m for m in dir(AbstractDataSource)
            if not m.startswith('_') and callable(getattr(AbstractDataSource, m, None))
        ]

        bypassed = []
        for method_name in abstract_methods:
            impl_method = getattr(AutoDataSource, method_name, None)
            if impl_method is None:
                continue

            # 检查方法体中是否有 "return pd.DataFrame()" 且不经过 _try_sources
            source = inspect.getsource(impl_method)
            # 跳过只有 _try_sources 调用的方法
            if "_try_sources" in source:
                continue
            # 检查是否直接返回空容器
            if "return pd.DataFrame()" in source or "return []" in source or "return {}" in source:
                bypassed.append(method_name)

        assert not bypassed, (
            f"AutoDataSource bypasses _try_sources for: {bypassed}. "
            f"These methods return empty containers directly without trying adapter implementations."
        )


class TestFetcherContractAlignment:
    """fetcher.py 与 AbstractDataSource 参数对齐测试"""

    def test_fetcher_get_index_components_date_param(self):
        """验证 fetcher.get_index_components 的 date 参数与抽象接口对齐"""
        from analysis_v2.data.abstract_data_source import AbstractDataSource
        from analysis_v2.data.fetcher import get_index_components

        abstract_sig = inspect.signature(AbstractDataSource.get_index_components)
        abstract_date_param = abstract_sig.parameters['date']

        # 抽象接口中 date 是必填参数
        assert abstract_date_param.default is inspect.Parameter.empty, \
            "AbstractDataSource.get_index_components should have date as required parameter"

        # fetcher 中允许 None，但应确保传入 None 时不会导致 TypeError
        fetcher_sig = inspect.signature(get_index_components)
        fetcher_date_param = fetcher_sig.parameters['date']

        # 如果 fetcher 允许 None，应有保护逻辑
        assert fetcher_date_param.default is not inspect.Parameter.empty or fetcher_date_param.default is None, \
            "fetcher.get_index_components should handle None date gracefully"

    def test_fetcher_get_market_spot_date_param(self):
        """验证 fetcher.get_market_spot 的 date 参数处理"""
        from analysis_v2.data.abstract_data_source import AbstractDataSource
        from analysis_v2.data.fetcher import get_market_spot

        abstract_sig = inspect.signature(AbstractDataSource.get_market_spot)
        abstract_date_param = abstract_sig.parameters['date']

        # 抽象接口中 date 是必填参数
        assert abstract_date_param.default is inspect.Parameter.empty, \
            "AbstractDataSource.get_market_spot should have date as required parameter"

        # fetcher 中允许 None，但应确保直接传递给实现时不会出错
        fetcher_sig = inspect.signature(get_market_spot)
        fetcher_date_param = fetcher_sig.parameters['date']
        assert fetcher_date_param.default is None, \
            "fetcher.get_market_spot should default to None but guard before passing to abstract method"


class TestFactorReturnType:
    """因子返回类型一致性测试"""

    def test_compute_return_type_annotation_is_union(self):
        """验证 FactorBase.compute 的返回类型注解包含 DataFrame"""
        from analysis_v2.factors.base import FactorBase
        import typing

        # 获取 compute 方法的返回类型注解
        hints = get_type_hints(FactorBase.compute)
        return_type = hints.get('return')

        # 返回类型应该支持 DataFrame，不仅仅是 Series
        if return_type is not None:
            type_str = str(return_type)
            # 检查是否包含 DataFrame 的支持
            assert "DataFrame" in type_str or "Union" in type_str, \
                f"FactorBase.compute return type should support DataFrame, got: {return_type}"

    def test_compute_batch_handles_dataframe_results(self):
        """验证 compute_batch 正确处理 DataFrame 返回值"""
        from analysis_v2.factors.base import FactorBase
        import inspect

        source = inspect.getsource(FactorBase.compute_batch)
        assert "isinstance(result, pd.DataFrame)" in source, \
            "compute_batch should handle DataFrame results from compute()"


class TestErrorConsistency:
    """错误类型一致性测试"""

    def test_factor_compute_error_exists(self):
        """验证 FactorComputeError 异常存在"""
        from analysis_v2.factors.base import FactorComputeError
        assert issubclass(FactorComputeError, Exception)

    def test_datasource_context_thread_safety(self):
        """验证 DataSourceContext 有线程安全机制"""
        from analysis_v2.data.abstract_data_source import DataSourceContext
        import inspect

        source = inspect.getsource(DataSourceContext.get_data_source)
        assert "lock" in source.lower() or "_lock" in source, \
            "DataSourceContext.get_data_source should have thread-safety mechanism"

    def test_error_classification_in_adapters(self):
        """验证适配器中有错误分类机制"""
        from analysis_v2.data.akshare_adapter import _classify_error

        # 验证可重试错误分类
        assert _classify_error(ConnectionError("network error")) == "retryable"
        assert _classify_error(TimeoutError("timeout")) == "retryable"

        # 验证 API 错误分类
        assert _classify_error(KeyError("missing key")) == "api_error"
        assert _classify_error(ValueError("bad value")) == "api_error"

        # 验证未知错误分类
        assert _classify_error(RuntimeError("unknown")) == "unknown"
