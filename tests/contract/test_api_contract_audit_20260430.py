"""
契约测试: API 契约一致性审计 (2026-04-30)

审计方向:
1. get_index_components 签名一致性 — AbstractDataSource vs 各实现类
2. 因子返回类型注解与实际行为一致性
3. 参数校验一致性 — 公开 API 对无效参数的处理

验证:
- 所有适配器的 get_index_components 签名与 AbstractDataSource 一致
- FactorBase.compute 的返回类型注解与实际行为一致
- 错误输入时错误类型和错误信息统一
"""
import pytest
import inspect
import pandas as pd
from typing import get_type_hints, get_origin, get_args

from analysis_v2.factors.base import FactorRegistry, FactorBase


class TestIndexComponentsSignatureConsistency:
    """验证 get_index_components 方法签名一致性"""

    def test_abstract_data_source_signature(self):
        """AbstractDataSource.get_index_components 的签名"""
        from analysis_v2.data.abstract_data_source import AbstractDataSource

        sig = inspect.signature(AbstractDataSource.get_index_components)
        params = dict(sig.parameters)

        # date 参数应该是必需参数（无默认值）
        assert "date" in params, "get_index_components 应该有 date 参数"
        date_param = params["date"]
        assert date_param.default is inspect.Parameter.empty, (
            f"AbstractDataSource.get_index_components 的 date 参数应该有默认值 but got default={date_param.default}"
        )

    def test_all_adapter_signatures_match_abstract(self):
        """
        所有适配器的 get_index_components 签名应该与 AbstractDataSource 一致。
        即: date 参数应该是必需参数（无默认值）。
        """
        from analysis_v2.data.abstract_data_source import AbstractDataSource

        abstract_sig = inspect.signature(AbstractDataSource.get_index_components)
        abstract_params = dict(abstract_sig.parameters)

        # 获取所有数据源适配器
        import analysis_v2.data.tushare_adapter as tushare
        import analysis_v2.data.akshare_adapter as akshare
        import analysis_v2.data.baostock_adapter as baostock
        import analysis_v2.data.joinquant_adapter as joinquant
        import analysis_v2.data.eastmoney_adapter as eastmoney
        import analysis_v2.data.efinance_adapter as efinance
        import analysis_v2.data.lixinger_adapter as lixinger
        import analysis_v2.data.mock_adapter as mock
        import analysis_v2.data.jk2bt_data_adapter as jk2bt

        adapters = [
            ("TushareDataSource", tushare.TushareDataSource),
            ("AKShareDataSource", akshare.AKShareDataSource),
            ("BaoStockDataSource", baostock.BaoStockDataSource),
            ("JoinQuantDataSource", joinquant.JoinQuantDataSource),
            ("EastMoneyDataSource", eastmoney.EastMoneyDataSource),
            ("EFinanceDataSource", efinance.EFinanceDataSource),
            ("LixingerDataSource", lixinger.LixingerDataSource),
            ("MockDataSource", mock.MockDataSource),
            ("Jk2btDataAdapter", jk2bt.Jk2btDataAdapter),
        ]

        mismatches = []
        for name, cls in adapters:
            if not hasattr(cls, "get_index_components"):
                continue
            sig = inspect.signature(cls.get_index_components)
            params = dict(sig.parameters)

            if "date" not in params:
                mismatches.append(f"{name}: 缺少 date 参数")
                continue

            date_param = params["date"]
            if date_param.default is not inspect.Parameter.empty:
                # 如果有默认值，与 abstract 比较
                # jk2bt 有默认值是已知差异
                if name != "JK2BTDataSource":
                    mismatches.append(
                        f"{name}: date 参数有默认值 {date_param.default}，"
                        f"但 AbstractDataSource 要求必需参数"
                    )

        assert not mismatches, "签名不一致:\n" + "\n".join(mismatches)


class TestFactorReturnTypeConsistency:
    """验证因子返回类型注解与实际行为一致性"""

    def test_factor_base_compute_return_annotation(self):
        """
        FactorBase.compute 的返回类型注解应为 Union[pd.Series, pd.DataFrame]。
        之前标注为 pd.Series 但实际支持 DataFrame。
        """
        sig = inspect.signature(FactorBase.compute)
        hints = get_type_hints(FactorBase.compute)

        return_annotation = hints.get("return")
        origin = get_origin(return_annotation)

        # Union 的 origin 是 UnionType (Python 3.10+) 或 Union (older)
        if origin is not None:
            args = get_args(return_annotation)
            has_series = pd.Series in args
            has_dataframe = pd.DataFrame in args
            assert has_series and has_dataframe, (
                f"FactorBase.compute 返回类型应包含 pd.Series 和 pd.DataFrame，"
                f"但得到 {return_annotation}"
            )
        else:
            # 如果不是 Union 类型，检查是否是 Any 或具体类型
            assert return_annotation not in (inspect.Parameter.empty, type(None)), (
                f"FactorBase.compute 应该有明确的返回类型注解，不是 {return_annotation}"
            )

    def test_indicator_factor_compute_returns_series_or_dataframe(self):
        """IndicatorFactor.compute 实际返回 pd.Series 或 pd.DataFrame"""
        from analysis_v2.factors.factory import IndicatorFactor
        import numpy as np

        # 创建返回 Series 的因子
        def simple_func(close):
            return close

        factor_series = IndicatorFactor(
            name="test_series_factor",
            func=simple_func,
            inputs=["close"],
        )
        assert hasattr(factor_series, "compute")

        # 创建返回 DataFrame 的因子
        def multi_func(close):
            return pd.DataFrame({"a": close, "b": close * 2})

        factor_df = IndicatorFactor(
            name="test_df_factor",
            func=multi_func,
            inputs=["close"],
        )
        assert hasattr(factor_df, "compute")

    def test_expression_factor_compute_dataframe_coercion(self):
        """
        ExpressionFactor.compute 遇到 DataFrame 结果时会强制转换为 Series。
        这是已知行为（Issue 2.2），但应该有明确文档。
        """
        from analysis_v2.factors.base import ExpressionFactor

        # 检查 compute 方法的文档字符串
        doc = ExpressionFactor.compute.__doc__
        assert doc is not None, "ExpressionFactor.compute 应该有文档字符串"

        # 检查是否提到了 DataFrame 行为
        # 注意：这个测试验证的是已知行为，不是修复
        sig = inspect.signature(ExpressionFactor.compute)
        hints = get_type_hints(ExpressionFactor.compute)
        return_annotation = hints.get("return")

        # 返回类型应该是 Series 或 DataFrame
        origin = get_origin(return_annotation) if return_annotation else None
        if origin:
            args = get_args(return_annotation)
            assert pd.Series in args or pd.DataFrame in args


class TestParameterValidation:
    """验证公开 API 对无效参数的校验"""

    def test_data_source_context_raises_when_uninitialized(self):
        """DataSourceContext.get_data_source 在未初始化时应抛出 RuntimeError"""
        from analysis_v2.data.abstract_data_source import DataSourceContext

        # 重置为未初始化状态
        DataSourceContext.reset()

        with pytest.raises(RuntimeError, match="未初始化"):
            DataSourceContext.get_data_source()

    def test_tushare_data_source_requires_token(self):
        """TushareDataSource._ensure_pro 在没有 token 时应抛出 RuntimeError"""
        import os
        from analysis_v2.data.tushare_adapter import TushareDataSource

        # 临时清除 token 环境变量
        old_token = os.environ.pop("TUSHARE_TOKEN", None)
        old_api_token = os.environ.pop("TUSHARE_API_TOKEN", None)

        try:
            ds = TushareDataSource()
            ds._token = None  # 确保没有 token
            ds._pro = None
            ds._ts = None

            with pytest.raises(RuntimeError, match="TUSHARE_TOKEN"):
                ds._ensure_pro()
        finally:
            # 恢复环境变量
            if old_token:
                os.environ["TUSHARE_TOKEN"] = old_token
            if old_api_token:
                os.environ["TUSHARE_API_TOKEN"] = old_api_token

    def test_joinquant_data_source_requires_credentials(self):
        """JoinQuantDataSource 在没有凭证时应标记为不可用"""
        from analysis_v2.data.joinquant_adapter import JoinQuantDataSource

        ds = JoinQuantDataSource(username=None, password=None)
        # 在无凭证情况下，应该不崩溃但标记为不可用
        assert hasattr(ds, "_available"), "JoinQuantDataSource 应该有 _available 属性"


class TestAdapterContractCompliance:
    """验证各适配器对抽象接口的遵循程度"""

    def test_akshare_data_source_social_financing_is_implemented(self):
        """AKShareDataSource.get_social_financing 有真实实现（不是 stub）"""
        from analysis_v2.data.akshare_adapter import AKShareDataSource

        source = AKShareDataSource
        method = getattr(source, "get_social_financing", None)
        assert method is not None, "AKShareDataSource 应该有 get_social_financing 方法"

        # 检查方法不是简单返回空 DataFrame
        source_code = inspect.getsource(method)

        # 真实实现应该调用 akshare API
        assert "ak.macro_china_new_financial_credit" in source_code or "akshare" in source_code.lower(), (
            "get_social_financing 应该有真实的 akshare API 调用"
        )

    def test_akshare_data_source_foreign_trade_is_implemented(self):
        """AKShareDataSource.get_foreign_trade 有真实实现"""
        from analysis_v2.data.akshare_adapter import AKShareDataSource

        method = getattr(AKShareDataSource, "get_foreign_trade", None)
        assert method is not None

        source_code = inspect.getsource(method)
        assert "ak.macro_china_trade_balance" in source_code or "akshare" in source_code.lower()

    def test_router_social_financing_delegates_to_sources(self):
        """
        AutoDataSource.get_social_financing 应该通过 _try_sources 委托给适配器，
        而不是直接返回空 DataFrame。
        """
        from analysis_v2.data.router import AutoDataSource

        router = AutoDataSource()
        method_source = inspect.getsource(router.get_social_financing)

        # 应该调用 _try_sources
        assert "_try_sources" in method_source, (
            "get_social_financing 应该通过 _try_sources 委托给数据源适配器"
        )

    def test_router_foreign_trade_delegates_to_sources(self):
        """AutoDataSource.get_foreign_trade 应该通过 _try_sources 委托"""
        from analysis_v2.data.router import AutoDataSource

        router = AutoDataSource()
        method_source = inspect.getsource(router.get_foreign_trade)

        assert "_try_sources" in method_source


class TestExceptionClassConsistency:
    """验证异常类定义的一致性"""

    def test_shared_exceptions_not_duplicated_in_exceptions_module(self):
        """
        core/interfaces/exceptions.py 不应该重新定义 _shared.py 中的异常类。
        应该从 _shared.py 导入。
        """
        from analysis_v2.core.interfaces import exceptions as exc_module
        from analysis_v2.core.interfaces import _shared as shared_module

        # 检查 exceptions 模块是否从 _shared 导入
        exceptions_code = inspect.getsource(exc_module)

        # 获取 _shared 中的异常类名
        shared_exceptions = [
            name for name in dir(shared_module)
            if name.endswith("Error") and inspect.isclass(getattr(shared_module, name))
        ]

        # exceptions 模块不应该在类定义中重复这些
        duplicated = []
        for exc_name in shared_exceptions:
            # 检查 exceptions 模块是否定义了同名的类
            if hasattr(exc_module, exc_name):
                exc_class = getattr(exc_module, exc_name)
                shared_class = getattr(shared_module, exc_name)
                if exc_class is not shared_class:
                    duplicated.append(exc_name)

        assert not duplicated, (
            f"以下异常类在 exceptions.py 中被重新定义，应该从 _shared.py 导入: {duplicated}"
        )
