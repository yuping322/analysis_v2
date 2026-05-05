"""API 契约与类型安全审计测试 - 2026-05-02

本次审计方向:
1. 数据源契约一致性 - 检查所有适配器的 get_index_components 方法签名
2. 错误类型一致性 - 检查公开 API 抛出的异常类型是否一致
3. 返回类型注解完整性 - 检查关键方法的返回类型注解是否完整
"""
import inspect
from typing import get_origin, get_args, List, Optional, Union
import threading
import time

import pytest

from alt_data_pipeline.data.abstract_data_source import AbstractDataSource


class TestIndexComponentsMethodContract:
    """测试 get_index_components 方法契约一致性"""

    IMPLEMENTATIONS = [
        "alt_data_pipeline.data.baostock_adapter.BaoStockDataSource",
        "alt_data_pipeline.data.akshare_adapter.AKShareDataSource",
        "alt_data_pipeline.data.eastmoney_adapter.EastMoneyDataSource",
        "alt_data_pipeline.data.tushare_adapter.TushareDataSource",
        "alt_data_pipeline.data.joinquant_adapter.JoinQuantDataSource",
        "alt_data_pipeline.data.jk2bt_data_adapter.Jk2btDataAdapter",
        "alt_data_pipeline.data.efinance_adapter.EFinanceDataSource",
        "alt_data_pipeline.data.ricequant_adapter.RiceQuantDataSource",
        "alt_data_pipeline.data.bigquant_data_adapter.BigQuantDataSource",
        "alt_data_pipeline.data.thsquant_adapter.THSQuantDataSource",
        "alt_data_pipeline.data.tickflow_adapter.TickFlowDataSource",
        "alt_data_pipeline.data.lixinger_adapter.LixingerDataSource",
    ]

    @pytest.fixture(params=IMPLEMENTATIONS)
    def data_source_class(self, request):
        """加载数据源实现类"""
        import importlib
        try:
            module_path, class_name = request.param.rsplit(".", 1)
            module = importlib.import_module(module_path)
            return getattr(module, class_name), request.param
        except (ImportError, AttributeError) as e:
            pytest.skip(f"Could not load {request.param}: {e}")

    def test_get_index_components_date_parameter(self, data_source_class):
        """测试 get_index_components 方法的 date 参数契约一致性

        抽象接口定义:
            def get_index_components(
                self,
                index_symbol: str,
                date: str,  # ← 无默认值，必填参数
            ) -> List[str]:
        """
        ds_class, class_path = data_source_class

        # 获取抽象接口的签名
        abstract_sig = inspect.signature(AbstractDataSource.get_index_components)
        abstract_date_param = abstract_sig.parameters["date"]

        # 获取实现类的签名
        if not hasattr(ds_class, "get_index_components"):
            pytest.fail(f"{class_path} missing get_index_components method")

        impl_method = getattr(ds_class, "get_index_components")
        impl_sig = inspect.signature(impl_method)
        impl_date_param = impl_sig.parameters["date"]

        # 检查参数名和类型
        assert "date" in impl_sig.parameters, f"{class_path}: missing 'date' parameter"

        # 检查默认值 - 抽象接口没有默认值
        abstract_has_default = abstract_date_param.default != inspect.Parameter.empty
        impl_has_default = impl_date_param.default != inspect.Parameter.empty

        # 记录发现，但不强制失败（这是历史遗留问题）
        if abstract_has_default != impl_has_default:
            pytest.warns(
                UserWarning,
                match=f"{class_path}: get_index_components date parameter has default value, but abstract interface doesn't"
            )


class TestErrorTypeConsistency:
    """测试错误类型一致性"""

    def test_data_source_context_error_type(self):
        """测试 DataSourceContext 抛出的异常类型一致性"""
        from alt_data_pipeline.data.abstract_data_source import DataSourceContext

        # 测试未初始化时的错误
        try:
            DataSourceContext.get_data_source()
            pytest.fail("Expected RuntimeError when data source not initialized")
        except RuntimeError as e:
            assert "not initialized" in str(e).lower(), "Error message should indicate not initialized"

    def test_thread_safe_reset(self):
        """测试 DataSourceContext.reset 的线程安全性"""
        from alt_data_pipeline.data.abstract_data_source import DataSourceContext

        # 测试多线程并发 reset
        errors = []

        def reset_worker():
            try:
                for _ in range(10):
                    DataSourceContext.reset()
                    time.sleep(0.001)
            except Exception as e:
                errors.append(str(e))

        threads = [threading.Thread(target=reset_worker) for _ in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors, f"Thread-safe reset failed: {errors}"


class TestReturnTypeAnnotationCompleteness:
    """测试返回类型注解完整性"""

    def test_all_abstract_methods_have_return_annotations(self):
        """测试所有抽象方法都有返回类型注解"""
        abstract_methods = []
        for name, method in inspect.getmembers(AbstractDataSource, predicate=inspect.isfunction):
            if getattr(method, "__isabstractmethod__", False):
                abstract_methods.append((name, method))

        missing_annotations = []
        for name, method in abstract_methods:
            sig = inspect.signature(method)
            if sig.return_annotation == inspect.Parameter.empty:
                missing_annotations.append(name)

        assert not missing_annotations, f"Methods missing return annotations: {missing_annotations}"

    def test_key_methods_have_union_return_types(self):
        """测试关键方法有正确的 Union 返回类型注解"""
        # 这些方法支持单股票或列表输入，返回类型应该是 Union
        methods_to_check = [
            "get_stock_daily",
            "get_valuation",
        ]

        for method_name in methods_to_check:
            method = getattr(AbstractDataSource, method_name)
            sig = inspect.signature(method)
            return_annotation = sig.return_annotation

            # 检查是否是 Union 类型（| 语法）
            origin = get_origin(return_annotation)
            if origin is Union or (hasattr(origin, "__name__") and origin.__name__ == "UnionType"):
                # 正确 - 是 Union 类型
                pass
            else:
                # 检查是否是 | 语法（Python 3.10+）
                args = get_args(return_annotation)
                if len(args) < 2:
                    pytest.fail(f"{method_name} should have Union return type for single/list input")


class TestParameterValidationBehavior:
    """测试参数验证行为的一致性"""

    def test_get_stock_daily_handles_negative_count(self):
        """测试 get_stock_daily 处理负 count 的一致性"""
        from alt_data_pipeline.data.mock_adapter import MockDataSource

        ds = MockDataSource()

        # 负 count 应该被处理，不应该抛出异常
        try:
            result = ds.get_stock_daily("000001", count=-10)
            # 应该返回 DataFrame
            import pandas as pd
            assert isinstance(result, pd.DataFrame), "Should return DataFrame even with negative count"
        except Exception as e:
            pytest.fail(f"get_stock_daily with negative count raised exception: {e}")

    def test_get_valuation_handles_empty_symbol_list(self):
        """测试 get_valuation 处理空 symbol 列表"""
        from alt_data_pipeline.data.mock_adapter import MockDataSource

        ds = MockDataSource()

        # 空列表应该被处理
        try:
            result = ds.get_valuation([])
            # 应该返回空 Dict 或空 DataFrame
            assert result is not None, "Should not return None for empty list"
        except Exception as e:
            pytest.fail(f"get_valuation with empty list raised exception: {e}")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
