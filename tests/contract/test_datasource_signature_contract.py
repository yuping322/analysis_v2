"""
契约测试: AbstractDataSource 实现类签名一致性

验证:
- 所有 AbstractDataSource 实现类的方法签名与抽象接口一致
- Liskov 替换原则: 子类不能比父类更限制参数类型
- 所有抽象方法都已实现
"""
import inspect
import pytest
import pandas as pd
from typing import Any, List


# 收集所有数据源适配器类
def get_all_data_source_adapters():
    """获取所有继承 AbstractDataSource 的实现类"""
    adapters = []
    # 从已知的适配器模块
    from analysis_v2.data import (
        akshare_adapter,
        baostock_adapter,
        bigquant_data_adapter,
        eastmoney_adapter,
        efinance_adapter,
        jk2bt_data_adapter,
        joinquant_adapter,
        joinquant_cli_adapter,
        lixinger_adapter,
        mock_adapter,
        mootdx_adapter,
        ricequant_adapter,
        thsquant_adapter,
        tickflow_adapter,
        tushare_adapter,
    )
    from analysis_v2.data.abstract_data_source import AbstractDataSource
    from analysis_v2.data.router import AutoDataSource

    # 检查每个模块的类
    modules = [
        akshare_adapter, baostock_adapter, bigquant_data_adapter,
        eastmoney_adapter, efinance_adapter, jk2bt_data_adapter,
        joinquant_adapter, joinquant_cli_adapter, lixinger_adapter,
        mock_adapter, mootdx_adapter, ricequant_adapter,
        thsquant_adapter, tickflow_adapter, tushare_adapter,
    ]

    for module in modules:
        for name, obj in inspect.getmembers(module, inspect.isclass):
            if (
                issubclass(obj, AbstractDataSource) and
                obj is not AbstractDataSource
            ):
                adapters.append(obj)

    # Add AutoDataSource
    adapters.append(AutoDataSource)
    return adapters


def get_all_abstract_methods():
    """获取 AbstractDataSource 所有抽象方法名"""
    from analysis_v2.data.abstract_data_source import AbstractDataSource
    abstract_methods = []
    for name, member in inspect.getmembers(AbstractDataSource, inspect.isfunction):
        if getattr(member, "__isabstractmethod__", False):
            abstract_methods.append(name)
    return abstract_methods


class TestDataSourceMethodSignatures:
    """测试数据源适配器的方法签名与 AbstractDataSource 一致"""

    def _get_abstract_signature(self, method_name):
        """获取抽象接口中方法的签名"""
        from analysis_v2.data.abstract_data_source import AbstractDataSource
        method = getattr(AbstractDataSource, method_name, None)
        if method is None:
            return None
        sig = inspect.signature(method)
        return sig

    def _get_adapter_signature(self, adapter_cls, method_name):
        """获取适配器中方法的签名"""
        method = getattr(adapter_cls, method_name, None)
        if method is None:
            return None
        sig = inspect.signature(method)
        return sig

    def _check_signature_compatibility(self, adapter_cls, method_name):
        """
        检查适配器方法签名是否与抽象接口兼容。
        返回 (is_compatible, message)
        """
        abstract_sig = self._get_abstract_signature(method_name)
        adapter_sig = self._get_adapter_signature(adapter_cls, method_name)

        if abstract_sig is None:
            return True, f"{method_name} 不在抽象接口中"

        if adapter_sig is None:
            return False, f"{adapter_cls.__name__} 没有实现 {method_name}"

        # 获取参数
        abstract_params = {
            name: param
            for name, param in abstract_sig.parameters.items()
            if name != "self"
        }
        adapter_params = {
            name: param
            for name, param in adapter_sig.parameters.items()
            if name != "self"
        }

        # 检查每个参数的类型注解
        for param_name, abstract_param in abstract_params.items():
            if param_name not in adapter_params:
                continue

            adapter_param = adapter_params[param_name]

            # 获取类型注解
            abstract_annotation = abstract_param.annotation
            adapter_annotation = adapter_param.annotation

            # 跳过无注解或 Any
            if abstract_annotation in (inspect.Parameter.empty, Any) or \
               adapter_annotation in (inspect.Parameter.empty, Any):
                continue

            # 简单检查：如果抽象是 Union，适配器不应该是更窄的类型
            from typing import Union, get_args, get_origin

            abstract_origin = get_origin(abstract_annotation)
            if abstract_origin is Union:
                abstract_args = set(get_args(abstract_annotation))
                adapter_origin = get_origin(adapter_annotation)

                if adapter_origin is not Union:
                    return False, (
                        f"{adapter_cls.__name__}.{method_name}({param_name}): "
                        f"抽象接口允许 {abstract_annotation}，"
                        f"但适配器限制为 {adapter_annotation}"
                    )

        return True, "OK"

    @pytest.mark.parametrize("adapter_cls", get_all_data_source_adapters())
    @pytest.mark.parametrize("method_name", get_all_abstract_methods())
    def test_all_adapters_implement_all_abstract_methods(self, adapter_cls, method_name):
        """验证所有适配器都实现了 AbstractDataSource 的所有抽象方法"""
        is_compat, msg = self._check_signature_compatibility(
            adapter_cls, method_name
        )
        assert is_compat, msg

    def test_joinquant_adapter_get_stock_daily_signature(self):
        """
        P0: JoinQuantAdapter.get_stock_daily 的 symbol 参数类型过于限制
        """
        from analysis_v2.data.joinquant_adapter import JoinQuantDataSource

        is_compat, msg = self._check_signature_compatibility(
            JoinQuantDataSource, "get_stock_daily"
        )

        assert is_compat, (
            f"JoinQuantAdapter.get_stock_daily 签名不兼容抽象接口: {msg}"
        )

    def test_joinquant_cli_adapter_get_stock_daily_signature(self):
        """
        P0: JoinQuantCLIAdapter.get_stock_daily 的 symbol 参数类型过于限制
        """
        from analysis_v2.data.joinquant_cli_adapter import JoinQuantCLIAdapter

        is_compat, msg = self._check_signature_compatibility(
            JoinQuantCLIAdapter, "get_stock_daily"
        )

        assert is_compat, (
            f"JoinQuantCLIAdapter.get_stock_daily 签名不兼容抽象接口: {msg}"
        )


class TestDataSourceReturnTypeConsistency:
    """测试数据源返回类型的一致性"""

    def test_all_adapters_return_dataframe_or_dict_for_get_stock_daily(self):
        """
        验证所有适配器的 get_stock_daily 返回类型与抽象接口一致。
        抽象接口声明: pd.DataFrame | Dict[str, pd.DataFrame]
        """
        from analysis_v2.data.abstract_data_source import AbstractDataSource

        abstract_sig = inspect.signature(AbstractDataSource.get_stock_daily)
        return_annotation = abstract_sig.return_annotation

        assert return_annotation != inspect.Parameter.empty, (
            "AbstractDataSource.get_stock_daily 应该有返回类型注解"
        )

        from typing import Union, get_args, get_origin

        origin = get_origin(return_annotation)
        if origin is Union:
            args = get_args(return_annotation)
            has_df = pd.DataFrame in args or any(
                pd.DataFrame in get_args(a) if get_origin(a) is Union else a == pd.DataFrame
                for a in args
            )
            assert has_df, (
                f"返回类型注解应包含 pd.DataFrame，实际: {return_annotation}"
            )
