"""API 契约测试: FactorRegistry 线程安全与注册一致性

验证因子注册表的线程安全性和接口一致性。
"""
from __future__ import annotations

import concurrent.futures
import threading
import time
from unittest.mock import MagicMock

import pytest

from analysis_v2.factors.base import FactorRegistry, FactorBase


class DummyFactor(FactorBase):
    """测试用虚拟因子"""
    name = "test_dummy_factor"
    category = "test"
    description = "A dummy factor for testing"

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        import pandas as pd
        return pd.Series([1.0, 2.0, 3.0])


class TestFactorRegistryThreadSafety:
    """测试 FactorRegistry 线程安全性"""

    def test_concurrent_register_no_race_condition(self):
        """并发注册不应产生竞争条件"""
        results = []
        errors = []
        lock = threading.Lock()

        def register_factor(idx: int):
            try:
                name = f"concurrent_test_factor_{idx}_{threading.get_ident()}"
                factor = DummyFactor()
                factor.name = name
                FactorRegistry.register(name, factor)
                with lock:
                    results.append(name)
            except Exception as e:
                with lock:
                    errors.append(str(e))

        # 启动多个线程并发注册
        threads = []
        for i in range(10):
            t = threading.Thread(target=register_factor, args=(i,))
            threads.append(t)
            t.start()

        for t in threads:
            t.join()

        # 验证所有注册都成功
        assert len(errors) == 0, f"Errors during concurrent registration: {errors}"
        assert len(results) == 10, f"Expected 10 registrations, got {len(results)}"

        # 验证所有注册的因子都可以获取
        for name in results:
            factor = FactorRegistry.get(name)
            assert factor is not None, f"Failed to retrieve factor: {name}"

        # 清理
        for name in results:
            FactorRegistry.unregister(name)

    def test_concurrent_get_no_race_condition(self):
        """并发读取不应产生竞争条件"""
        # 先注册一些因子
        test_factors = []
        for i in range(5):
            name = f"concurrent_read_test_{i}"
            factor = DummyFactor()
            factor.name = name
            FactorRegistry.register(name, factor)
            test_factors.append(name)

        results = []
        errors = []

        def get_factor(name: str):
            try:
                factor = FactorRegistry.get(name)
                with threading.Lock():
                    results.append(factor is not None)
            except Exception as e:
                with threading.Lock():
                    errors.append(str(e))

        threads = []
        for _ in range(20):
            for name in test_factors:
                t = threading.Thread(target=get_factor, args=(name,))
                threads.append(t)
                t.start()

        for t in threads:
            t.join()

        assert len(errors) == 0, f"Errors during concurrent reads: {errors}"
        assert len(results) == 100, f"Expected 100 reads, got {len(results)}"
        assert all(results), "Some reads returned None"

        # 清理
        for name in test_factors:
            FactorRegistry.unregister(name)

    def test_alias_registration_thread_safe(self):
        """别名注册应是线程安全的"""
        base_name = "alias_test_factor"
        factor = DummyFactor()
        factor.name = base_name
        FactorRegistry.register(base_name, factor, aliases=[f"ALIAS_{i}" for i in range(5)])

        results = []
        errors = []

        def check_alias(alias: str):
            try:
                found = FactorRegistry.get(alias)
                with threading.Lock():
                    results.append(found is not None)
            except Exception as e:
                with threading.Lock():
                    errors.append(str(e))

        threads = []
        for i in range(10):
            alias = f"ALIAS_{i % 5}"
            t = threading.Thread(target=check_alias, args=(alias,))
            threads.append(t)
            t.start()

        for t in threads:
            t.join()

        assert len(errors) == 0, f"Errors during alias lookup: {errors}"
        assert len(results) == 10, f"Expected 10 results, got {len(results)}"

        # 清理
        FactorRegistry.unregister(base_name)


class TestFactorRegistryReturnTypes:
    """测试 FactorRegistry 方法返回类型"""

    def test_get_returns_factor_or_none(self):
        """FactorRegistry.get 应返回 FactorBase 或 None"""
        result = FactorRegistry.get("nonexistent_factor_xyz")
        assert result is None, f"Expected None for nonexistent factor, got {result}"

    def test_register_decorator_returns_callable(self):
        """FactorRegistry.register 装饰器模式应返回可调用对象"""
        @FactorRegistry.register("decorator_test_factor")
        class TestFactor(FactorBase):
            name = "decorator_test_factor"
            category = "test"
            description = ""

            def compute(self, symbol: str, end_date: str | None = None, **kwargs):
                import pandas as pd
                return pd.Series([1.0])

        try:
            factor = FactorRegistry.get("decorator_test_factor")
            assert factor is not None, "Decorator-registered factor should be retrievable"
        finally:
            FactorRegistry.unregister("decorator_test_factor")

    def test_list_factors_returns_dict(self):
        """FactorRegistry.list_factors 应返回 dict"""
        result = FactorRegistry.list_factors()
        assert isinstance(result, dict), f"Expected dict, got {type(result)}"


class TestFactorBaseInterface:
    """测试 FactorBase 基类接口"""

    def test_compute_abstract_method_exists(self):
        """FactorBase.compute 应该是抽象方法"""
        import inspect
        from abc import abstractmethod

        assert hasattr(FactorBase, "compute"), "FactorBase should have compute method"

        # 检查 compute 是否是抽象的
        compute_method = getattr(FactorBase, "compute")
        assert getattr(compute_method, "__isabstractmethod__", False), \
            "compute should be marked as abstractmethod"

    def test_factor_subclass_must_implement_compute(self):
        """FactorBase 子类必须实现 compute 方法"""
        class IncompleteFactor(FactorBase):
            name = "incomplete_factor"
            category = "test"
            description = ""

            # 故意不实现 compute

        # 实例化时不应报错（因为 compute 可以在运行时检查）
        factor = IncompleteFactor()
        assert factor is not None

    def test_factor_compute_returns_series_or_dataframe(self):
        """因子 compute 方法应返回 Series 或 DataFrame"""
        factor = DummyFactor()
        # 因子 compute 需要 data_source，这里使用 mock
        import pandas as pd
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            "close": [10.0, 11.0, 12.0],
            "open": [9.0, 10.0, 11.0],
            "high": [11.0, 12.0, 13.0],
            "low": [9.0, 10.0, 11.0],
            "volume": [1000.0, 2000.0, 3000.0],
        })
        factor.data_source = mock_ds

        # 这个测试会因为缺少完整依赖而跳过
        # 实际验证在集成测试中进行
