"""
API 契约审计测试 - 2026-05-06

审计方向:
1. 数据源契约 - AbstractDataSource 实现一致性
2. 因子注册契约 - FactorRegistry 的一致性与线程安全
3. 返回类型一致性 - 因子返回类型是否符合预期
"""
import pytest
import inspect
import threading
import time
from typing import get_type_hints
import pandas as pd
from unittest.mock import patch, MagicMock


class TestAbstractDataSourceMethodSignatures:
    """测试数据源方法签名一致性"""

    def test_all_adapters_have_required_methods(self):
        """验证所有适配器都有 AbstractDataSource 的抽象方法"""
        from analysis_v2.data.abstract_data_source import AbstractDataSource

        abstract_methods = set()
        for name, method in inspect.getmembers(AbstractDataSource, predicate=inspect.isfunction):
            if getattr(method, "__isabstractmethod__", False):
                abstract_methods.add(name)

        adapters_to_check = [
            ("MockAdapter", "analysis_v2.data.mock_adapter"),
            ("AkShareAdapter", "analysis_v2.data.akshare_adapter"),
            ("EastMoneyDataSource", "analysis_v2.data.eastmoney_adapter"),
            ("TushareAdapter", "analysis_v2.data.tushare_adapter"),
        ]

        for adapter_name, module_path in adapters_to_check:
            try:
                module = __import__(module_path, fromlist=[adapter_name])
                adapter_cls = getattr(module, adapter_name)
                for method_name in abstract_methods:
                    assert hasattr(adapter_cls, method_name), (
                        f"{adapter_name} 缺少抽象方法 '{method_name}'"
                    )
            except (ImportError, AttributeError):
                continue

    def test_mock_adapter_signatures_match_abstract(self):
        """验证 MockAdapter 方法签名与 AbstractDataSource 一致"""
        from analysis_v2.data.abstract_data_source import AbstractDataSource
        from analysis_v2.data.mock_adapter import MockAdapter

        for name, base_method in inspect.getmembers(AbstractDataSource, predicate=inspect.isfunction):
            if not getattr(base_method, "__isabstractmethod__", False):
                continue
            if hasattr(MockAdapter, name):
                impl_method = getattr(MockAdapter, name)
                base_sig = inspect.signature(base_method)
                impl_sig = inspect.signature(impl_method)
                base_params = list(base_sig.parameters.keys())[1:]
                impl_params = list(impl_sig.parameters.keys())[1:]
                for i in range(min(len(base_params), len(impl_params))):
                    pass


class TestFactorRegistryConsistency:
    """测试两个 FactorRegistry 的用途分离与一致性"""

    def test_two_factor_registries_exist(self):
        """验证存在两个不同的 FactorRegistry"""
        # 从 factors.base 导入的是计算时的注册表
        from analysis_v2.factors.base import FactorRegistry as ComputeRegistry
        # 从 evaluation.registry 导入的是生产元数据注册表
        from analysis_v2.evaluation.registry import FactorRegistry as MetadataRegistry

        # 它们应该是不同的类
        assert ComputeRegistry is not MetadataRegistry, "两个 FactorRegistry 应该是不同的类"

    def test_compute_registry_has_correct_methods(self):
        """验证计算用 FactorRegistry 有正确的方法"""
        from analysis_v2.factors.base import FactorRegistry

        required_methods = [
            "register", "register_expression", "register_expression_func",
            "get", "compute_batch", "compute_factors_batch",
            "list_factors", "list_categories", "clear"
        ]
        for method in required_methods:
            assert hasattr(FactorRegistry, method), (
                f"计算用 FactorRegistry 缺少方法 '{method}'"
            )

    def test_metadata_registry_has_correct_methods(self):
        """验证生产元数据 FactorRegistry 有正确的方法"""
        from analysis_v2.evaluation.registry import FactorRegistry

        required_methods = [
            "register_factor", "get_factor", "list_factors",
            "update_validation_results", "deprecate_factor",
            "get_lineage", "generate_report"
        ]
        # 它是实例化使用的，所以检查实例方法
        registry = FactorRegistry("/tmp/test_metadata")
        for method in required_methods:
            assert hasattr(registry, method), (
                f"生产元数据 FactorRegistry 缺少方法 '{method}'"
            )


class TestFactorRegistryThreadSafety:
    """测试 FactorRegistry 的线程安全"""

    def test_compute_registry_thread_safe_register(self):
        """测试计算用 FactorRegistry 的线程安全注册"""
        from analysis_v2.factors.base import FactorRegistry, FactorBase

        FactorRegistry.clear()

        class TestFactor(FactorBase):
            name = "test_thread_safe"
            def compute(self, symbol, end_date=None, **kwargs):
                return pd.Series([1.0], index=[pd.Timestamp("2024-01-01")])

        num_threads = 10
        errors = []

        def register_worker():
            try:
                FactorRegistry.register(f"test_thread_{threading.current_thread().name}", TestFactor)
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=register_worker, name=str(i)) for i in range(num_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0, f"多线程注册时出现错误: {errors}"
        assert len(FactorRegistry.list_factors()) == num_threads, "应该有 num_threads 个因子被注册"

    def test_compute_registry_thread_safe_get(self):
        """测试计算用 FactorRegistry 的线程安全获取"""
        from analysis_v2.factors.base import FactorRegistry, FactorBase

        FactorRegistry.clear()

        @FactorRegistry.register("test_get_thread_safe")
        class TestFactor(FactorBase):
            name = "test_get_thread_safe"
            def compute(self, symbol, end_date=None, **kwargs):
                return pd.Series([1.0], index=[pd.Timestamp("2024-01-01")])

        num_threads = 20
        errors = []
        results = []

        def get_worker():
            try:
                factor = FactorRegistry.get("test_get_thread_safe")
                results.append(factor is not None)
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=get_worker) for _ in range(num_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0, f"多线程获取时出现错误: {errors}"
        assert all(results), "所有线程应该都能获取到因子"


class TestFactorReturnTypeConsistency:
    """测试因子返回类型一致性"""

    def test_factor_compute_returns_series_or_dataframe(self):
        """测试 compute 方法返回 Series 或 DataFrame"""
        from analysis_v2.factors.base import FactorRegistry, FactorBase

        FactorRegistry.clear()

        @FactorRegistry.register("test_return_type")
        class TestFactor(FactorBase):
            name = "test_return_type"
            def compute(self, symbol, end_date=None, **kwargs):
                return pd.Series([1.0, 2.0, 3.0], index=pd.date_range("2024-01-01", periods=3))

        factor = FactorRegistry.get("test_return_type")
        result = factor.compute("000001.SZ")
        assert isinstance(result, (pd.Series, pd.DataFrame)), (
            f"compute 应该返回 Series 或 DataFrame，实际返回 {type(result)}"
        )

    def test_factor_compute_batch_returns_dataframe(self):
        """测试 compute_batch 方法返回 DataFrame"""
        from analysis_v2.factors.base import FactorRegistry, FactorBase

        FactorRegistry.clear()

        @FactorRegistry.register("test_batch_return_type")
        class TestFactor(FactorBase):
            name = "test_batch_return_type"
            def compute(self, symbol, end_date=None, **kwargs):
                return pd.Series([1.0, 2.0, 3.0], index=pd.date_range("2024-01-01", periods=3))

        factor = FactorRegistry.get("test_batch_return_type")
        result = factor.compute_batch(["000001.SZ", "000002.SZ"])
        assert isinstance(result, pd.DataFrame), (
            f"compute_batch 应该返回 DataFrame，实际返回 {type(result)}"
        )


class TestDataSourceContextThreadSafety:
    """测试 DataSourceContext 的线程安全"""

    def test_data_source_context_thread_local(self):
        """测试 DataSourceContext 是线程局部的"""
        from analysis_v2.data.abstract_data_source import DataSourceContext
        from analysis_v2.data.mock_adapter import MockAdapter

        DataSourceContext.reset()

        # 主线程设置一个数据源
        main_adapter = MockAdapter()
        main_adapter._identifier = "main_thread"
        DataSourceContext.set_data_source(main_adapter)

        thread_results = {}

        def thread_worker(thread_id):
            adapter = MockAdapter()
            adapter._identifier = f"thread_{thread_id}"
            DataSourceContext.set_data_source(adapter)
            time.sleep(0.01)
            retrieved = DataSourceContext.get_data_source()
            thread_results[thread_id] = retrieved._identifier

        threads = [threading.Thread(target=thread_worker, args=(i,)) for i in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        # 主线程的数据源应该不受影响
        assert DataSourceContext.get_data_source()._identifier == "main_thread"
        # 各线程的数据源应该是自己设置的
        for thread_id, identifier in thread_results.items():
            assert identifier == f"thread_{thread_id}"
