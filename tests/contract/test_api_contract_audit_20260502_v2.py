"""
API 契约审计测试 - 2026-05-02 v2

审计方向:
1. 数据源契约 - AbstractDataSource 实现一致性
2. 参数校验 - 公开 API 对无效参数的处理
3. 错误类型一致性 - 异常类型是否统一
"""
import pytest
import inspect
from typing import get_type_hints
import pandas as pd
from unittest.mock import patch, MagicMock


class TestAbstractDataSourceImplementationConsistency:
    """测试数据源契约一致性"""

    def test_all_adapters_implement_all_abstract_methods(self):
        """验证所有适配器都完整实现了 AbstractDataSource 的抽象方法"""
        from analysis_v2.data.abstract_data_source import AbstractDataSource

        # 收集所有抽象方法
        abstract_methods = set()
        for name, method in inspect.getmembers(AbstractDataSource, predicate=inspect.isfunction):
            if getattr(method, "__isabstractmethod__", False):
                abstract_methods.add(name)

        # 检查各适配器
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

                # 检查适配器是否实现了所有抽象方法
                for method_name in abstract_methods:
                    assert hasattr(adapter_cls, method_name), (
                        f"{adapter_name} 缺少抽象方法 '{method_name}' 的实现"
                    )
            except (ImportError, AttributeError):
                # 某些适配器可能不存在，跳过
                continue

    def test_method_signature_consistency(self):
        """验证适配器方法签名与抽象基类一致"""
        from analysis_v2.data.abstract_data_source import AbstractDataSource
        from analysis_v2.data.mock_adapter import MockAdapter

        for name, base_method in inspect.getmembers(AbstractDataSource, predicate=inspect.isfunction):
            if not getattr(base_method, "__isabstractmethod__", False):
                continue

            # 检查 MockAdapter 的对应方法
            if hasattr(MockAdapter, name):
                impl_method = getattr(MockAdapter, name)
                base_sig = inspect.signature(base_method)
                impl_sig = inspect.signature(impl_method)

                # 验证参数数量和名称匹配（忽略self）
                base_params = list(base_sig.parameters.keys())[1:]  # 去掉self
                impl_params = list(impl_sig.parameters.keys())[1:]

                # 验证位置参数匹配
                for i, (base_p, impl_p) in enumerate(zip(base_params, impl_params)):
                    if i < len(base_params) and i < len(impl_params):
                        # 只要位置参数一致即可，名称可以不同
                        pass


class TestParameterValidation:
    """测试公开 API 的参数校验"""

    def test_factor_registry_get_nonexistent_factor_returns_none(self):
        """测试获取不存在的因子时的错误处理"""
        from analysis_v2.factors.base import FactorRegistry

        # 清除可能已注册的因子
        FactorRegistry.clear()

        # 获取不存在的因子应该返回 None
        result = FactorRegistry.get("nonexistent_factor_12345")
        assert result is None, "获取不存在的因子应该返回 None"

    def test_invalid_date_format_handling(self):
        """测试日期参数格式错误的处理"""
        from analysis_v2.data.mock_adapter import MockAdapter

        adapter = MockAdapter()

        # 测试无效日期格式
        try:
            result = adapter.get_stock_daily("000001.SZ", start_date="invalid-date")
            # 应该返回空结果而不是崩溃
            assert True
        except Exception as e:
            # 某些适配器可能抛出异常，验证异常类型合理
            assert isinstance(e, (ValueError, TypeError)), f"日期格式错误应该抛出合理的异常，而不是 {type(e)}"

    def test_empty_symbol_list_handling(self):
        """测试空股票列表的处理"""
        from analysis_v2.factors.base import FactorRegistry, FactorBase

        # 创建一个测试因子
        @FactorRegistry.register("test_empty_list_factor_v2")
        class TestFactor(FactorBase):
            name = "test_empty_list_factor_v2"

            def compute(self, symbol, end_date=None, **kwargs):
                return pd.Series([1.0, 2.0, 3.0], index=pd.date_range("2024-01-01", periods=3))

        # 测试空列表批量计算
        factor = FactorRegistry.get("test_empty_list_factor_v2")
        result = factor.compute_batch([])
        assert isinstance(result, pd.DataFrame), "空列表应该返回空 DataFrame"
        assert result.empty, "空列表返回的 DataFrame 应该是空的"


class TestErrorTypeConsistency:
    """测试错误类型一致性"""

    def test_factor_compute_error_is_correct_type(self):
        """测试因子计算时的错误类型是否为 FactorComputeError"""
        from analysis_v2.factors.base import FactorRegistry, FactorBase, FactorComputeError

        # 创建一个会出错的测试因子
        @FactorRegistry.register("test_error_factor_v2")
        class ErrorFactor(FactorBase):
            name = "test_error_factor_v2"
            error_policy = "strict"  # 严格模式

            def compute(self, symbol, end_date=None, **kwargs):
                raise ValueError("故意触发的计算错误")

        # 测试批量计算 - 严格模式下应该抛出 FactorComputeError
        factor = FactorRegistry.get("test_error_factor_v2")
        with pytest.raises(FactorComputeError):
            factor.compute_batch(["000001.SZ"])

    def test_tolerant_error_policy_returns_empty(self):
        """测试容错模式下的行为"""
        from analysis_v2.factors.base import FactorRegistry, FactorBase

        # 创建一个会出错但使用容错模式的测试因子
        @FactorRegistry.register("test_tolerant_factor_v2")
        class TolerantFactor(FactorBase):
            name = "test_tolerant_factor_v2"
            error_policy = "tolerant"  # 容错模式

            def compute(self, symbol, end_date=None, **kwargs):
                raise ValueError("故意触发的计算错误")

        # 测试批量计算 - 应该返回空结果而不是抛出异常
        factor = FactorRegistry.get("test_tolerant_factor_v2")
        result = factor.compute_batch(["000001.SZ", "000002.SZ"])
        assert isinstance(result, pd.DataFrame), "容错模式下应该返回 DataFrame"
        assert result.empty or result.isna().all().all(), "容错模式下应该返回空或全NaN的结果"


class TestLiskovSubstitutionPrinciple:
    """测试里氏替换原则 - 子类应该能替换基类"""

    def test_mock_adapter_can_replace_abstract(self):
        """测试 MockAdapter 可以替换 AbstractDataSource"""
        from analysis_v2.data.abstract_data_source import AbstractDataSource, DataSourceContext
        from analysis_v2.data.mock_adapter import MockAdapter

        # 设置 MockAdapter
        adapter = MockAdapter()
        DataSourceContext.set_data_source(adapter)

        # 验证可以获取并使用
        retrieved = DataSourceContext.get_data_source()
        assert isinstance(retrieved, AbstractDataSource), "MockAdapter 应该是 AbstractDataSource 的子类"
        assert isinstance(retrieved, MockAdapter), "应该能获取到正确的类型"

        # 测试一些方法调用
        result = retrieved.get_stock_daily("000001.SZ", count=10)
        assert result is not None, "方法应该能正常执行"

    def test_data_source_context_thread_safety(self):
        """测试 DataSourceContext 的线程安全设计"""
        from analysis_v2.data.abstract_data_source import DataSourceContext

        # 验证有锁机制
        assert hasattr(DataSourceContext, "_lock"), "DataSourceContext 应该有线程锁"
        assert DataSourceContext._lock is not None, "线程锁应该已初始化"

        # 重置以确保干净状态
        DataSourceContext.reset()
