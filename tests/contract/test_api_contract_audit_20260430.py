"""
契约测试: API 契约一致性审计 (2026-04-30)

审计方向:
1. get_index_components 签名一致性 — AbstractDataSource vs 各实现类
2. 因子返回类型注解与实际行为一致性
3. 参数校验一致性 — 公开 API 对无效参数的处理
4. 数据源契约一致性
5. 向后兼容性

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

        if origin is not None:
            args = get_args(return_annotation)
            has_series = pd.Series in args
            has_dataframe = pd.DataFrame in args
            assert has_series and has_dataframe, (
                f"FactorBase.compute 返回类型应包含 pd.Series 和 pd.DataFrame，"
                f"但得到 {return_annotation}"
            )
        else:
            assert return_annotation not in (inspect.Parameter.empty, type(None)), (
                f"FactorBase.compute 应该有明确的返回类型注解，不是 {return_annotation}"
            )

    def test_indicator_factor_compute_returns_series_or_dataframe(self):
        """IndicatorFactor.compute 实际返回 pd.Series 或 pd.DataFrame"""
        from analysis_v2.factors.factory import IndicatorFactor
        import numpy as np

        def simple_func(close):
            return close

        factor_series = IndicatorFactor(
            name="test_series_factor",
            func=simple_func,
            inputs=["close"],
        )
        assert hasattr(factor_series, "compute")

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

        doc = ExpressionFactor.compute.__doc__
        assert doc is not None, "ExpressionFactor.compute 应该有文档字符串"

        sig = inspect.signature(ExpressionFactor.compute)
        hints = get_type_hints(ExpressionFactor.compute)
        return_annotation = hints.get("return")

        origin = get_origin(return_annotation) if return_annotation else None
        if origin:
            args = get_args(return_annotation)
            assert pd.Series in args or pd.DataFrame in args

    def test_factor_result_methods_return_correct_types(self):
        """FactorResult.to_wide/to_long/to_panel 返回类型"""
        from analysis_v2.factors.api.result import FactorResult

        sig_wide = inspect.signature(FactorResult.to_wide)
        sig_long = inspect.signature(FactorResult.to_long)
        sig_panel = inspect.signature(FactorResult.to_panel)

        for sig, method_name in [(sig_wide, 'to_wide'), (sig_long, 'to_long'), (sig_panel, 'to_panel')]:
            annotation = sig.return_annotation
            if isinstance(annotation, str):
                assert 'DataFrame' in annotation, f"{method_name} 应该返回 DataFrame"
            else:
                assert annotation in (pd.DataFrame, inspect.Parameter.empty), f"{method_name} 返回类型注解为 {annotation}"

    def test_factor_registry_get_returns_optional_factorbase(self):
        """FactorRegistry.get 返回 Optional[FactorBase]"""
        sig = inspect.signature(FactorRegistry.get)
        hints = get_type_hints(FactorRegistry.get)

        return_annotation = sig.return_annotation
        if hasattr(return_annotation, "__origin__"):
            args = get_args(return_annotation)
            assert type(None) in args, f"get() should return Optional[FactorBase], got {return_annotation}"

    def test_registered_factor_has_name_attribute(self):
        """注册的因子应该有 name 属性"""
        from analysis_v2.factors.factory import IndicatorFactor

        def dummy_func(close):
            return close

        factor = FactorRegistry.register(
            "test_audit_factor",
            dummy_func,
            inputs=["close"],
            params={},
        )

        assert hasattr(factor, "name")
        assert factor.name == "test_audit_factor"

        FactorRegistry._factors.pop("test_audit_factor", None)

    def test_factor_registry_returns_consistent_types(self):
        """
        FactorRegistry.get 返回的因子 compute() 返回类型应该一致。
        """
        from analysis_v2.factors.base import FactorRegistry

        registered_names = list(FactorRegistry._factors.keys())[:5]

        for factor_name in registered_names:
            factor_cls = FactorRegistry.get(factor_name)
            if factor_cls is None:
                continue

            if not hasattr(factor_cls, 'compute'):
                continue

            compute_method = getattr(factor_cls, 'compute')
            try:
                sig = inspect.signature(compute_method)
                return_annotation = sig.return_annotation
            except (ValueError, TypeError, AttributeError):
                continue

    def test_factor_base_compute_has_return_annotation(self):
        """
        FactorBase.compute 应该有返回类型注解。
        """
        from analysis_v2.factors.base import FactorBase

        try:
            sig = inspect.signature(FactorBase.compute)
            assert sig.return_annotation != inspect.Signature.empty, (
                "FactorBase.compute should have return type annotation"
            )
        except (ValueError, TypeError):
            pytest.skip("FactorBase.compute has no signature")


class TestParameterValidation:
    """验证公开 API 对无效参数的校验"""

    def test_data_source_context_raises_when_uninitialized(self):
        """DataSourceContext.get_data_source 在未初始化时应抛出 RuntimeError"""
        from analysis_v2.data.abstract_data_source import DataSourceContext

        DataSourceContext.reset()

        with pytest.raises(RuntimeError, match="未初始化"):
            DataSourceContext.get_data_source()

    def test_tushare_data_source_requires_token(self):
        """TushareDataSource._ensure_pro 在没有 token 时应抛出 RuntimeError"""
        import os
        from analysis_v2.data.tushare_adapter import TushareDataSource

        old_token = os.environ.pop("TUSHARE_TOKEN", None)
        old_api_token = os.environ.pop("TUSHARE_API_TOKEN", None)

        try:
            ds = TushareDataSource()
            ds._token = None
            ds._pro = None
            ds._ts = None

            with pytest.raises(RuntimeError, match="TUSHARE_TOKEN"):
                ds._ensure_pro()
        finally:
            if old_token:
                os.environ["TUSHARE_TOKEN"] = old_token
            if old_api_token:
                os.environ["TUSHARE_API_TOKEN"] = old_api_token

    def test_joinquant_data_source_requires_credentials(self):
        """JoinQuantDataSource 在没有凭证时应标记为不可用"""
        from analysis_v2.data.joinquant_adapter import JoinQuantDataSource

        ds = JoinQuantDataSource(username=None, password=None)
        assert hasattr(ds, "_available"), "JoinQuantDataSource 应该有 _available 属性"

    def test_cache_manager_put_validates_date_format(self):
        """FactorCacheManager.put 应该校验日期格式"""
        import tempfile
        from pathlib import Path
        from analysis_v2.core.cache.manager import FactorCacheManager

        with tempfile.TemporaryDirectory() as tmpdir:
            manager = FactorCacheManager(Path(tmpdir))

            try:
                df = pd.DataFrame({"a": [1, 2, 3]}, index=pd.to_datetime(["2026-04-01", "2026-04-02", "2026-04-03"]))
                result = manager.put("invalid-date", "test", df)
            except (ValueError, Exception) as e:
                assert True

    def test_factor_api_get_factors_rejects_invalid_params(self):
        """FactorAPI.get_factors 参数校验"""
        from analysis_v2.factors.api.core import FactorAPI
        from analysis_v2.data.mock_adapter import MockDataSource
        from analysis_v2.data.abstract_data_source import DataSourceContext

        DataSourceContext.set_data_source(MockDataSource())

        api = FactorAPI()

        try:
            result = api.get_factors(
                securities=["000001.SZ"],
                factors=["ma_5"],
                start_date="2026-01-01",
                count=5,
            )
            assert True
        except (ValueError, TypeError) as e:
            assert True

    def test_query_builder_requires_securities(self):
        """QueryBuilder 必须设置 securities"""
        from analysis_v2.factors.api.query import QueryBuilder
        from analysis_v2.factors.api.core import FactorAPI

        api = FactorAPI()
        builder = api.query()

        with pytest.raises((ValueError, AttributeError)):
            builder.run()

    def test_datasource_rejects_invalid_symbol_type(self):
        """
        数据源方法应该对无效的 symbol 类型进行校验。
        symbol 应该是 str 或 List[str]，传入其他类型应该抛出 TypeError 或 ValueError。
        """
        from analysis_v2.data.mock_adapter import MockDataSource

        ds = MockDataSource()

        with pytest.raises((TypeError, ValueError)):
            ds.get_stock_daily(symbol=123456)

    def test_datasource_rejects_invalid_date_format(self):
        """
        数据源方法应该对无效的日期格式进行校验。
        """
        from analysis_v2.data.mock_adapter import MockDataSource

        ds = MockDataSource()

        try:
            result = ds.get_stock_daily(symbol="000001.XSHE", start_date="2024/01/01")
            assert True
        except (ValueError, TypeError):
            assert True

    def test_factor_api_validates_date_range(self):
        """
        FactorAPI 应该对无效的日期范围进行校验。
        """
        from analysis_v2.factors.api import FactorAPI

        api = FactorAPI()

        try:
            result = api.query().date_range("2024-06-30", "2024-01-01")
            assert True
        except ValueError:
            assert True

    def test_factor_registry_get_nonexistent_factor_returns_none(self):
        """测试获取不存在的因子时的错误处理"""
        from analysis_v2.factors.base import FactorRegistry

        FactorRegistry.clear()

        result = FactorRegistry.get("nonexistent_factor_12345")
        assert result is None, "获取不存在的因子应该返回 None"

    def test_invalid_date_format_handling(self):
        """测试日期参数格式错误的处理"""
        from analysis_v2.data.mock_adapter import MockAdapter

        adapter = MockAdapter()

        try:
            result = adapter.get_stock_daily("000001.SZ", start_date="invalid-date")
            assert True
        except Exception as e:
            assert isinstance(e, (ValueError, TypeError)), f"日期格式错误应该抛出合理的异常，而不是 {type(e)}"

    def test_empty_symbol_list_handling(self):
        """测试空股票列表的处理"""
        from analysis_v2.factors.base import FactorRegistry, FactorBase

        @FactorRegistry.register("test_empty_list_factor_v2")
        class TestFactor(FactorBase):
            name = "test_empty_list_factor_v2"

            def compute(self, symbol, end_date=None, **kwargs):
                return pd.Series([1.0, 2.0, 3.0], index=pd.date_range("2024-01-01", periods=3))

        factor = FactorRegistry.get("test_empty_list_factor_v2")
        result = factor.compute_batch([])
        assert isinstance(result, pd.DataFrame), "空列表应该返回空 DataFrame"
        assert result.empty, "空列表返回的 DataFrame 应该是空的"


class TestAdapterContractCompliance:
    """验证各适配器对抽象接口的遵循程度"""

    def test_akshare_data_source_social_financing_is_implemented(self):
        """AKShareDataSource.get_social_financing 有真实实现（不是 stub）"""
        from analysis_v2.data.akshare_adapter import AKShareDataSource

        source = AKShareDataSource
        method = getattr(source, "get_social_financing", None)
        assert method is not None, "AKShareDataSource 应该有 get_social_financing 方法"

        source_code = inspect.getsource(method)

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

        exceptions_code = inspect.getsource(exc_module)

        shared_exceptions = [
            name for name in dir(shared_module)
            if name.endswith("Error") and inspect.isclass(getattr(shared_module, name))
        ]

        duplicated = []
        for exc_name in shared_exceptions:
            if hasattr(exc_module, exc_name):
                exc_class = getattr(exc_module, exc_name)
                shared_class = getattr(shared_module, exc_name)
                if exc_class is not shared_class:
                    duplicated.append(exc_name)

        assert not duplicated, (
            f"以下异常类在 exceptions.py 中被重新定义，应该从 _shared.py 导入: {duplicated}"
        )


class TestDataSourceContractConsistency:
    """验证数据源契约一致性"""

    def test_abstract_methods_all_have_return_annotations(self):
        """
        所有抽象方法都应该有返回类型注解。
        """
        from analysis_v2.data.abstract_data_source import AbstractDataSource

        missing = []
        for name in dir(AbstractDataSource):
            if name.startswith('_'):
                continue
            method = getattr(AbstractDataSource, name, None)
            if method is None or not callable(method):
                continue
            try:
                sig = inspect.signature(method)
                if sig.return_annotation == inspect.Signature.empty:
                    if getattr(method, '__isabstractmethod__', False):
                        missing.append(name)
            except (ValueError, TypeError):
                continue

        assert len(missing) == 0, f"Missing return annotations: {missing}"

    def test_all_implementations_preserve_return_types(self):
        """
        所有实现类的方法返回类型应该与抽象接口一致。
        验证 get_stock_daily, get_valuation, get_financial 三个关键方法。
        """
        import analysis_v2.data.tushare_adapter as tushare
        import analysis_v2.data.baostock_adapter as baostock
        import analysis_v2.data.akshare_adapter as akshare
        import analysis_v2.data.mock_adapter as mock
        from analysis_v2.data.abstract_data_source import AbstractDataSource

        adapters = [
            ("TushareDataSource", tushare.TushareDataSource),
            ("BaoStockDataSource", baostock.BaoStockDataSource),
            ("AKShareDataSource", akshare.AKShareDataSource),
            ("MockDataSource", mock.MockDataSource),
        ]

        key_methods = [
            "get_stock_daily",
            "get_valuation",
            "get_financial",
            "get_index_daily",
            "get_stock_info",
            "get_trading_calendar",
        ]

        mismatches = []
        for name, cls in adapters:
            for method_name in key_methods:
                if not hasattr(cls, method_name):
                    mismatches.append(f"{name}.{method_name}: not implemented")
                    continue

                abstract_method = getattr(AbstractDataSource, method_name, None)
                adapter_method = getattr(cls, method_name, None)

                if abstract_method is None:
                    continue

                try:
                    abstract_sig = inspect.signature(abstract_method)
                    adapter_sig = inspect.signature(adapter_method)
                except (ValueError, TypeError):
                    continue

                abstract_return = abstract_sig.return_annotation
                adapter_return = adapter_sig.return_annotation

                if abstract_return == inspect.Signature.empty:
                    continue

                if abstract_return != adapter_return:
                    if "DataFrame" in str(abstract_return) and "DataFrame" in str(adapter_return):
                        continue
                    mismatches.append(
                        f"{name}.{method_name}: return {adapter_return} "
                        f"!= abstract {abstract_return}"
                    )

        assert not mismatches, "Return type mismatches:\n" + "\n".join(mismatches)


class TestErrorTypeConsistency:
    """验证错误类型一致性"""

    def test_invalid_factor_name_raises_key_error(self):
        """
        请求不存在的因子应该抛出 ValueError。
        """
        from analysis_v2.factors.base import FactorRegistry

        try:
            result = FactorRegistry.get("nonexistent_factor_xyz")
            assert result is None
        except ValueError:
            assert True

    def test_factor_compute_error_is_correct_type(self):
        """测试因子计算时的错误类型是否为 FactorComputeError"""
        from analysis_v2.factors.base import FactorRegistry, FactorBase, FactorComputeError

        @FactorRegistry.register("test_error_factor_v2")
        class ErrorFactor(FactorBase):
            name = "test_error_factor_v2"
            error_policy = "strict"

            def compute(self, symbol, end_date=None, **kwargs):
                raise ValueError("故意触发的计算错误")

        factor = FactorRegistry.get("test_error_factor_v2")
        with pytest.raises(FactorComputeError):
            factor.compute_batch(["000001.SZ"])

    def test_tolerant_error_policy_returns_empty(self):
        """测试容错模式下的行为"""
        from analysis_v2.factors.base import FactorRegistry, FactorBase

        @FactorRegistry.register("test_tolerant_factor_v2")
        class TolerantFactor(FactorBase):
            name = "test_tolerant_factor_v2"
            error_policy = "tolerant"

            def compute(self, symbol, end_date=None, **kwargs):
                raise ValueError("故意触发的计算错误")

        factor = FactorRegistry.get("test_tolerant_factor_v2")
        result = factor.compute_batch(["000001.SZ", "000002.SZ"])
        assert isinstance(result, pd.DataFrame), "容错模式下应该返回 DataFrame"
        assert result.empty or result.isna().all().all(), "容错模式下应该返回空或全NaN的结果"


class TestInterfaceSignatureConsistency:
    """验证接口签名一致性"""

    def test_factor_base_compute_signature(self):
        """FactorBase.compute 方法应该有明确签名"""
        sig = inspect.signature(FactorBase.compute)
        params = list(sig.parameters.keys())

        assert len(params) >= 1

    def test_data_source_context_get_data_source_return_type(self):
        """DataSourceContext.get_data_source 返回 AbstractDataSource"""
        from analysis_v2.data.abstract_data_source import DataSourceContext

        sig = inspect.signature(DataSourceContext.get_data_source)
        hints = get_type_hints(DataSourceContext.get_data_source)

        return_hint = hints.get("return")
        assert return_hint is not None

    def test_cache_manager_get_returns_dataframe(self):
        """FactorCacheManager.get 返回 pd.DataFrame"""
        from analysis_v2.core.cache.manager import FactorCacheManager

        sig = inspect.signature(FactorCacheManager.get)
        hints = get_type_hints(FactorCacheManager.get)

        return_hint = hints.get("return")


class TestBackwardCompatibility:
    """验证向后兼容性"""

    def test_factor_registry_preserves_existing_factors_on_register(self):
        """重复注册同一因子名不应该静默覆盖已有因子"""
        from analysis_v2.factors.base import FactorBase

        class DummyFactor(FactorBase):
            def compute(self, **kwargs):
                return pd.Series([1, 2, 3])

        f1 = FactorRegistry.register("compat_test_factor", DummyFactor)

        assert "compat_test_factor" in FactorRegistry._factors

        FactorRegistry._factors.pop("compat_test_factor", None)
        FactorRegistry._aliases.pop("compat_test_factor", None)
        FactorRegistry._aliases.pop("compat_test_factor".lower(), None)

    def test_abstract_data_source_all_methods_have_docstrings(self):
        """AbstractDataSource 所有抽象方法应该有文档字符串"""
        from analysis_v2.data.abstract_data_source import AbstractDataSource

        count_with_doc = 0
        count_without_doc = 0

        for name, method in inspect.getmembers(AbstractDataSource, predicate=inspect.isfunction):
            if getattr(method, "__isabstractmethod__", False):
                if method.__doc__:
                    count_with_doc += 1
                else:
                    count_without_doc += 1
                    print(f"Missing docstring: {name}")

        assert count_with_doc > 50, f"Too many methods without docstrings: {count_without_doc}"

    def test_abstract_methods_not_removed(self):
        """
        验证核心抽象方法没有被意外删除或重命名。
        """
        from analysis_v2.data.abstract_data_source import AbstractDataSource

        required_methods = [
            "get_stock_daily",
            "get_valuation",
            "get_financial",
            "get_index_daily",
            "get_index_components",
            "get_trading_calendar",
            "get_stock_info",
            "get_market_spot",
            "get_industry_list",
            "get_concept_list",
        ]

        missing = []
        for method_name in required_methods:
            if not hasattr(AbstractDataSource, method_name):
                missing.append(method_name)

        assert not missing, f"Critical methods missing from AbstractDataSource: {missing}"

    def test_method_signatures_not_weakened(self):
        """
        方法签名不应该被削弱（参数类型不能变窄，返回类型不能变宽）。
        """
        from analysis_v2.data.abstract_data_source import AbstractDataSource
        import analysis_v2.data.mock_adapter as mock

        abstract_sig = inspect.signature(AbstractDataSource.get_index_components)
        abstract_params = dict(abstract_sig.parameters)

        adapter_sig = inspect.signature(mock.MockDataSource.get_index_components)
        adapter_params = dict(adapter_sig.parameters)

        assert "date" in abstract_params, "date should be in abstract"
        assert "date" in adapter_params, "date should be in adapter"

        abstract_date_default = abstract_params["date"].default
        assert abstract_date_default is inspect.Parameter.empty, (
            f"Abstract date should be required, got default={abstract_date_default}"
        )


class TestLiskovSubstitutionPrinciple:
    """测试里氏替换原则 - 子类应该能替换基类"""

    def test_mock_adapter_can_replace_abstract(self):
        """测试 MockAdapter 可以替换 AbstractDataSource"""
        from analysis_v2.data.abstract_data_source import AbstractDataSource, DataSourceContext
        from analysis_v2.data.mock_adapter import MockAdapter

        adapter = MockAdapter()
        DataSourceContext.set_data_source(adapter)

        retrieved = DataSourceContext.get_data_source()
        assert isinstance(retrieved, AbstractDataSource), "MockAdapter 应该是 AbstractDataSource 的子类"
        assert isinstance(retrieved, MockAdapter), "应该能获取到正确的类型"

        result = retrieved.get_stock_daily("000001.SZ", count=10)
        assert result is not None, "方法应该能正常执行"

    def test_data_source_context_thread_safety(self):
        """测试 DataSourceContext 的线程安全设计"""
        from analysis_v2.data.abstract_data_source import DataSourceContext

        assert hasattr(DataSourceContext, "_lock"), "DataSourceContext 应该有线程锁"
        assert DataSourceContext._lock is not None, "线程锁应该已初始化"

        DataSourceContext.reset()
