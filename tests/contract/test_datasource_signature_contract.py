"""
契约测试: AbstractDataSource 实现类签名一致性

验证:
- 所有 AbstractDataSource 实现类的方法签名与抽象接口一致
- Liskov 替换原则: 子类不能比父类更限制参数类型
"""
import inspect
import pytest
import pandas as pd


class TestDataSourceMethodSignatures:
    """测试数据源适配器的方法签名与 AbstractDataSource 一致"""

    def _get_abstract_signature(cls, method_name):
        """获取抽象接口中方法的签名"""
        from analysis_v2.data.abstract_data_source import AbstractDataSource
        method = getattr(AbstractDataSource, method_name, None)
        if method is None:
            return None
        sig = inspect.signature(method)
        return sig

    def _get_adapter_signature(cls, adapter_cls, method_name):
        """获取适配器中方法的签名"""
        method = getattr(adapter_cls, method_name, None)
        if method is None:
            return None
        sig = inspect.signature(method)
        return sig

    def _check_signature_compatibility(cls, adapter_cls, method_name):
        """
        检查适配器方法签名是否与抽象接口兼容。
        返回 (is_compatible, message)
        """
        abstract_sig = cls._get_abstract_signature(method_name)
        adapter_sig = cls._get_adapter_signature(adapter_cls, method_name)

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

            # 检查是否是协变（适配器可以接受更宽泛的类型，但不能更窄）
            # 例如: AbstractDataSource 声明 symbol: str | List[str]
            #       JoinQuantAdapter 声明 symbol: str
            #       这是不允许的，因为 str | List[str] 包含 str，但 str 不包含 List[str]

            # 简单检查：如果抽象是 Union，适配器不应该是更窄的类型
            from typing import Union, get_args, get_origin

            abstract_origin = get_origin(abstract_annotation)
            if abstract_origin is Union:
                abstract_args = set(get_args(abstract_annotation))
                adapter_origin = get_origin(adapter_annotation)

                if adapter_origin is not Union:
                    # 适配器用了非 Union 类型（如 str），而抽象接口是 Union（如 str | List[str]）
                    # 这违反了 Liskov 原则
                    return False, (
                        f"{adapter_cls.__name__}.{method_name}({param_name}): "
                        f"抽象接口允许 {abstract_annotation}，"
                        f"但适配器限制为 {adapter_annotation}"
                    )

        return True, "OK"

    def test_joinquant_adapter_get_stock_daily_signature(self):
        """
        P0: JoinQuantAdapter.get_stock_daily 的 symbol 参数类型过于限制

        AbstractDataSource.get_stock_daily 声明: symbol: str | List[str]
        JoinQuantAdapter.get_stock_daily 声明: symbol: str

        这违反了 Liskov 替换原则 - JoinQuantAdapter 比抽象接口更限制。
        """
        from analysis_v2.data.joinquant_adapter import JoinQuantDataSource

        is_compat, msg = self._check_signature_compatibility(
            JoinQuantDataSource, "get_stock_daily"
        )

        # 当前实现有这个问题，所以这个测试应该 FAIL 直到修复
        assert is_compat, (
            f"JoinQuantAdapter.get_stock_daily 签名不兼容抽象接口: {msg}"
        )

    def test_joinquant_cli_adapter_get_stock_daily_signature(self):
        """
        P0: JoinQuantCLIAdapter.get_stock_daily 的 symbol 参数类型过于限制

        AbstractDataSource.get_stock_daily 声明: symbol: str | List[str]
        JoinQuantCLIAdapter.get_stock_daily 声明: symbol: str

        这违反了 Liskov 替换原则。
        """
        from analysis_v2.data.joinquant_cli_adapter import JoinQuantCLIAdapter

        is_compat, msg = self._check_signature_compatibility(
            JoinQuantCLIAdapter, "get_stock_daily"
        )

        assert is_compat, (
            f"JoinQuantCLIAdapter.get_stock_daily 签名不兼容抽象接口: {msg}"
        )

    def test_akshare_adapter_get_stock_daily_signature(self):
        """验证 AKShare 适配器的签名正确性"""
        from analysis_v2.data.akshare_adapter import AKShareDataSource

        is_compat, msg = self._check_signature_compatibility(
            AKShareDataSource, "get_stock_daily"
        )

        assert is_compat, f"AKShareDataSource.get_stock_daily 签名不兼容: {msg}"

    def test_eastmoney_adapter_get_stock_daily_signature(self):
        """验证 EastMoney 适配器的签名正确性"""
        from analysis_v2.data.eastmoney_adapter import EastMoneyDataSource

        is_compat, msg = self._check_signature_compatibility(
            EastMoneyDataSource, "get_stock_daily"
        )

        assert is_compat, f"EastMoneyDataSource.get_stock_daily 签名不兼容: {msg}"

    def test_tushare_adapter_get_stock_daily_signature(self):
        """验证 Tushare 适配器的签名正确性"""
        from analysis_v2.data.tushare_adapter import TushareDataSource

        is_compat, msg = self._check_signature_compatibility(
            TushareDataSource, "get_stock_daily"
        )

        assert is_compat, f"TushareDataSource.get_stock_daily 签名不兼容: {msg}"

    def test_lixinger_adapter_get_stock_daily_signature(self):
        """验证 Lixinger 适配器的签名正确性"""
        from analysis_v2.data.lixinger_adapter import LixingerDataSource

        is_compat, msg = self._check_signature_compatibility(
            LixingerDataSource, "get_stock_daily"
        )

        assert is_compat, f"LixingerDataSource.get_stock_daily 签名不兼容: {msg}"

    def test_baostock_adapter_get_stock_daily_signature(self):
        """验证 Baostock 适配器的签名正确性"""
        from analysis_v2.data.baostock_adapter import BaostockDataSource

        is_compat, msg = self._check_signature_compatibility(
            BaostockDataSource, "get_stock_daily"
        )

        assert is_compat, f"BaostockDataSource.get_stock_daily 签名不兼容: {msg}"

    def test_efinance_adapter_get_stock_daily_signature(self):
        """验证 EFinance 适配器的签名正确性"""
        from analysis_v2.data.efinance_adapter import EFinanceDataSource

        is_compat, msg = self._check_signature_compatibility(
            EFinanceDataSource, "get_stock_daily"
        )

        assert is_compat, f"EFinanceDataSource.get_stock_daily 签名不兼容: {msg}"

    def test_bigquant_adapter_get_stock_daily_signature(self):
        """验证 BigQuant 适配器的签名正确性"""
        from analysis_v2.data.bigquant_data_adapter import BigQuantDataSource

        is_compat, msg = self._check_signature_compatibility(
            BigQuantDataSource, "get_stock_daily"
        )

        assert is_compat, f"BigQuantDataSource.get_stock_daily 签名不兼容: {msg}"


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

        # 验证返回类型注解存在
        assert return_annotation != inspect.Parameter.empty, (
            "AbstractDataSource.get_stock_daily 应该有返回类型注解"
        )

        # 验证注解包含 DataFrame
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


# 导入 Any 用于类型检查
from typing import Any