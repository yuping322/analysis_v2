"""
契约测试: FactorRegistry 线程安全与接口一致性

验证:
1. FactorRegistry 的所有公共方法在多线程环境下是线程安全的
2. register/get/list_factors 等方法的返回类型与文档声明一致
3. 别名机制正常工作且不会产生冲突
4. 表达式因子的注册和计算接口一致性
"""
import threading
import time
from typing import List, Dict, Any
import pytest
import pandas as pd

from analysis_v2.factors.base import FactorRegistry, FactorBase, ExpressionFactor


class TestFactor(FactorBase):
    """测试用因子类"""
    name = "test_factor"
    category = "test"
    description = "测试因子"

    def compute(self, symbol: str, end_date: str = None, **kwargs) -> pd.Series:
        dates = pd.date_range(end=end_date or "2024-01-01", periods=10)
        return pd.Series(range(10), index=dates, name=symbol)


class TestFactorRegistryThreadSafety:
    """测试 FactorRegistry 的线程安全性"""

    def setup_method(self):
        """每个测试前清空注册表"""
        FactorRegistry.clear()

    def teardown_method(self):
        """每个测试后清空注册表"""
        FactorRegistry.clear()

    def test_concurrent_registration_no_race_condition(self):
        """测试并发注册不会产生竞态条件"""
        errors = []
        results = []
        num_threads = 10
        num_factors_per_thread = 5

        def register_factors(thread_id: int):
            try:
                for i in range(num_factors_per_thread):
                    factor_name = f"factor_{thread_id}_{i}"
                    FactorRegistry.register(factor_name, TestFactor)
                    results.append(factor_name)
            except Exception as e:
                errors.append(str(e))

        threads = [
            threading.Thread(target=register_factors, args=(i,))
            for i in range(num_threads)
        ]

        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0, f"并发注册出现错误: {errors}"
        assert len(results) == num_threads * num_factors_per_thread

        all_factors = FactorRegistry.list_factors()
        assert len(all_factors) == num_threads * num_factors_per_thread

    def test_concurrent_get_and_register(self):
        """测试并发读取和注册操作"""
        errors = []

        # 预注册一些因子
        for i in range(20):
            FactorRegistry.register(f"pre_factor_{i}", TestFactor)

        def register_worker():
            try:
                for i in range(10):
                    FactorRegistry.register(f"dynamic_{threading.current_thread().name}_{i}", TestFactor)
            except Exception as e:
                errors.append(f"register error: {e}")

        def get_worker():
            try:
                for i in range(100):
                    factor_name = f"pre_factor_{i % 20}"
                    FactorRegistry.get(factor_name)
            except Exception as e:
                errors.append(f"get error: {e}")

        threads = []
        for i in range(5):
            threads.append(threading.Thread(target=register_worker, name=f"register_{i}"))
            threads.append(threading.Thread(target=get_worker, name=f"get_{i}"))

        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0, f"并发操作出现错误: {errors}"

    def test_concurrent_alias_registration(self):
        """测试并发别名注册"""
        errors = []

        def register_with_aliases(thread_id: int):
            try:
                factor_name = f"alias_factor_{thread_id}"
                aliases = [f"alias_{thread_id}_{i}" for i in range(5)]
                FactorRegistry.register(factor_name, TestFactor, aliases=aliases)
            except Exception as e:
                errors.append(str(e))

        threads = [
            threading.Thread(target=register_with_aliases, args=(i,))
            for i in range(10)
        ]

        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0


class TestFactorRegistryInterfaceConsistency:
    """测试 FactorRegistry 的接口一致性"""

    def setup_method(self):
        FactorRegistry.clear()

    def teardown_method(self):
        FactorRegistry.clear()

    def test_register_decorator_returns_class(self):
        """测试装饰器模式返回原始类"""
        @FactorRegistry.register("decorated_factor")
        class DecoratedFactor(TestFactor):
            pass

        assert DecoratedFactor.__name__ == "DecoratedFactor"
        factor = FactorRegistry.get("decorated_factor")
        assert isinstance(factor, DecoratedFactor)

    def test_get_returns_factor_instance(self):
        """测试 get 方法返回因子实例"""
        FactorRegistry.register("test_get", TestFactor)
        factor = FactorRegistry.get("test_get")
        assert isinstance(factor, FactorBase)
        assert factor.name == "test_get"

    def test_list_factors_returns_list(self):
        """测试 list_factors 返回列表"""
        FactorRegistry.register("factor1", TestFactor)
        FactorRegistry.register("factor2", TestFactor)

        factors = FactorRegistry.list_factors()
        assert isinstance(factors, list)
        assert len(factors) == 2
        assert set(factors) == {"factor1", "factor2"}

    def test_list_categories_returns_list(self):
        """测试 list_categories 返回列表"""
        @FactorRegistry.register("cat1_factor")
        class Cat1Factor(TestFactor):
            category = "category1"

        @FactorRegistry.register("cat2_factor")
        class Cat2Factor(TestFactor):
            category = "category2"

        categories = FactorRegistry.list_categories()
        assert isinstance(categories, list)
        assert set(categories) == {"category1", "category2"}

    def test_expression_factor_interface(self):
        """测试表达式因子接口一致性"""
        factor = FactorRegistry.register_expression(
            name="test_expr",
            expression="close / close.shift(1) - 1",
            description="测试表达式"
        )

        assert isinstance(factor, ExpressionFactor)
        assert factor.name == "test_expr"
        assert factor.expression == "close / close.shift(1) - 1"

        retrieved = FactorRegistry.get("test_expr")
        assert retrieved is factor

    def test_compute_batch_returns_dataframe(self):
        """测试 compute_batch 返回 DataFrame"""
        FactorRegistry.register("batch_test", TestFactor)

        result = FactorRegistry.compute_batch(
            "batch_test",
            ["000001.SZ", "000002.SZ"],
            end_date="2024-01-01"
        )

        assert isinstance(result, pd.DataFrame)
        assert list(result.columns) == ["000001.SZ", "000002.SZ"]


class TestFactorRegistryAliasMechanism:
    """测试别名机制"""

    def setup_method(self):
        FactorRegistry.clear()

    def teardown_method(self):
        FactorRegistry.clear()

    def test_alias_resolves_correctly(self):
        """测试别名正确解析"""
        FactorRegistry.register(
            "canonical_name",
            TestFactor,
            aliases=["alias1", "ALIAS2", "Alias_3"]
        )

        # 所有别名和大小写变体都应该能解析
        for name in ["canonical_name", "alias1", "ALIAS2", "Alias_3",
                     "CANONICAL_NAME", "ALIAS1"]:
            factor = FactorRegistry.get(name)
            assert factor is not None
            assert factor.name == "canonical_name"

    def test_alias_conflict_warning(self, caplog):
        """测试别名冲突会记录警告"""
        import logging
        caplog.set_level(logging.WARNING)

        FactorRegistry.register("factor1", TestFactor, aliases=["shared_alias"])
        FactorRegistry.register("factor2", TestFactor, aliases=["shared_alias"])

        # 检查是否有警告日志
        assert any("Alias conflict" in record.message for record in caplog.records)

        # 最后注册的应该生效
        factor = FactorRegistry.get("shared_alias")
        assert factor.name == "factor2"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
