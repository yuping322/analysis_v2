"""API 契约测试

验证以下 API 契约一致性:
1. AbstractDataSource 的方法签名在各实现类中保持一致
2. 因子返回值类型符合预期（单列因子返回 Series，多列因子返回 DataFrame）
3. 错误输入时的错误类型和错误信息
"""

import inspect
import pytest
import pandas as pd
from typing import Optional

from analysis_v2.data.abstract_data_source import (
    AbstractDataSource,
    DataSourceContext,
)
from analysis_v2.data.jk2bt_data_adapter import Jk2btDataAdapter
from analysis_v2.daily_job.data_loader import DataLoader
from analysis_v2.factors.base import FactorBase, FactorRegistry


class TestAbstractDataSourceContract:

    def _get_abstract_methods(self):
        methods = {}
        for name, method in inspect.getmembers(AbstractDataSource, predicate=inspect.isfunction):
            if getattr(method, "__isabstractmethod__", False):
                sig = inspect.signature(method)
                methods[name] = sig
        return methods

    def test_jk2bt_adapter_implements_all_abstract_methods(self):
        abstract_methods = self._get_abstract_methods()
        adapter = Jk2btDataAdapter()
        missing = []
        for name in abstract_methods:
            if not hasattr(adapter, name):
                missing.append(name)
            else:
                impl = getattr(adapter.__class__, name, None)
                if impl is getattr(AbstractDataSource, name, None):
                    missing.append(name)
        assert not missing, f"Jk2btDataAdapter 缺少以下 AbstractDataSource 抽象方法的实现: {missing}"

    def test_dataloader_implements_all_abstract_methods(self):
        abstract_methods = self._get_abstract_methods()
        loader = DataLoader()
        missing = []
        for name in abstract_methods:
            if not hasattr(loader, name):
                missing.append(name)
        assert not missing, f"DataLoader 缺少以下 AbstractDataSource 抽象方法的实现: {missing}"

    def test_jk2bt_adapter_extra_methods_should_be_in_abstract(self):
        abstract_methods = set(self._get_abstract_methods().keys())
        adapter = Jk2btDataAdapter()
        extra = []
        for name, method in inspect.getmembers(adapter, predicate=inspect.isfunction):
            if name.startswith("_"):
                continue
            if name not in abstract_methods:
                extra.append(name)
        known_extra = {"get_ah_premium", "get_limit_list", "is_available"}
        unknown_extra = set(extra) - known_extra
        if unknown_extra:
            pytest.fail(f"Jk2btDataAdapter 有以下不在 AbstractDataSource 中的公开方法 (已知应补全: {known_extra}, 未知需审查: {unknown_extra})")

    def test_fetcher_market_spot_date_optional_vs_abstract_required(self):
        from analysis_v2.data.fetcher import get_market_spot
        spot_sig = inspect.signature(get_market_spot)
        spot_date_param = spot_sig.parameters.get("date")
        assert spot_date_param is not None
        assert spot_date_param.default is not inspect.Parameter.empty or "Optional" in str(spot_date_param.annotation), \
            "get_market_spot 在 fetcher.py 中 date 参数应为 Optional"

    def test_method_signature_parameter_consistency(self):
        abstract_methods = self._get_abstract_methods()
        adapter = Jk2btDataAdapter()
        checked = []
        for name in ["get_stock_daily", "get_valuation", "get_financial", "get_index_daily"]:
            if name in abstract_methods:
                abstract_sig = abstract_methods[name]
                if hasattr(adapter, name):
                    impl_sig = inspect.signature(getattr(adapter, name))
                    abstract_params = set(abstract_sig.parameters.keys())
                    impl_params = set(impl_sig.parameters.keys())
                    missing_params = abstract_params - impl_params - {"self"}
                    if missing_params:
                        checked.append(f"{name}: 缺少参数 {missing_params}")
        assert not checked, f"参数不一致: {checked}"


class TestFactorReturnTypeContract:

    def test_single_value_factors_return_series(self):
        class TestSeriesFactor(FactorBase):
            name = "test_series"
            category = "test"
            def compute(self, symbol, end_date=None, **kwargs):
                return pd.Series([1.0, 2.0, 3.0], name="test_series")
        FactorRegistry.register("test_series", TestSeriesFactor)
        factor = FactorRegistry.get("test_series")
        result = factor.compute("TEST")
        assert isinstance(result, pd.Series), f"单列因子应返回 pd.Series, 实际返回 {type(result).__name__}"
        FactorRegistry.clear()

    def test_multi_column_factors_return_dataframe(self):
        class TestDFFactor(FactorBase):
            name = "test_df"
            category = "test"
            def compute(self, symbol, end_date=None, **kwargs):
                return pd.DataFrame({"dif": [1.0, 2.0], "dea": [0.5, 1.5], "hist": [0.5, 0.5]})
        FactorRegistry.register("test_df", TestDFFactor)
        factor = FactorRegistry.get("test_df")
        result = factor.compute("TEST")
        assert isinstance(result, pd.DataFrame), f"多列因子应返回 pd.DataFrame, 实际返回 {type(result).__name__}"
        assert len(result.columns) == 3
        FactorRegistry.clear()

    def test_empty_data_returns_empty_container(self):
        class TestEmptyFactor(FactorBase):
            name = "test_empty"
            category = "test"
            def compute(self, symbol, end_date=None, **kwargs):
                return pd.Series(dtype=float)
        FactorRegistry.register("test_empty", TestEmptyFactor)
        factor = FactorRegistry.get("test_empty")
        result = factor.compute("TEST")
        assert result is not None, "空数据应返回空 Series 而非 None"
        assert isinstance(result, pd.Series)
        assert result.empty
        FactorRegistry.clear()


class TestErrorTypeContract:

    def test_datasource_context_raises_runtime_error_when_not_set(self):
        DataSourceContext.reset()
        with pytest.raises(RuntimeError) as exc_info:
            DataSourceContext.get_data_source()
        assert "数据源未初始化" in str(exc_info.value)

    def test_factor_registry_returns_none_for_unknown_factor(self):
        FactorRegistry.clear()
        result = FactorRegistry.get("nonexistent_factor_xyz")
        assert result is None

    def test_factor_registry_raises_for_compute_unknown_factor(self):
        FactorRegistry.clear()
        with pytest.raises(ValueError) as exc_info:
            FactorRegistry.compute_batch("nonexistent_factor_xyz", ["SYM_A"])
        assert "Unknown factor" in str(exc_info.value)

    def test_empty_symbol_list_batch_returns_empty(self):
        FactorRegistry.clear()
        class TestEmptyBatchFactor(FactorBase):
            name = "test_empty_batch"
            category = "test"
            def compute(self, symbol, end_date=None, **kwargs):
                return pd.Series([1.0], name=symbol)
        FactorRegistry.register("test_empty_batch", TestEmptyBatchFactor)
        result = FactorRegistry.compute_batch("test_empty_batch", [])
        assert isinstance(result, pd.DataFrame)
        assert result.empty
        FactorRegistry.clear()


class TestFetcherAbstractDataSourceAlignment:
    """测试 fetcher.py 与 AbstractDataSource 的契约对齐"""

    def test_fetcher_calls_methods_declared_in_abstract(self):
        """fetcher.py 调用的所有 ds.* 方法都应在 AbstractDataSource 中声明"""
        from analysis_v2.data import fetcher
        import ast, os

        fetcher_path = os.path.join(os.path.dirname(fetcher.__file__), "fetcher.py")
        with open(fetcher_path) as f:
            tree = ast.parse(f.read())

        # 提取所有 ds.<method> 调用
        ds_calls = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                if node.value.id == "ds":
                    ds_calls.add(node.attr)

        # 获取 AbstractDataSource 的所有方法
        abstract_methods = set()
        for name, method in inspect.getmembers(AbstractDataSource, predicate=inspect.isfunction):
            if getattr(method, "__isabstractmethod__", False):
                abstract_methods.add(name)
        # 加上非抽象的公开方法
        for name in dir(AbstractDataSource):
            if not name.startswith("_"):
                abstract_methods.add(name)

        # fetcher 调用的方法必须在 AbstractDataSource 中存在
        missing = ds_calls - abstract_methods
        # 已知的缺失方法（已记录在历史审计中）
        known_missing = {"get_ah_premium", "get_limit_list"}
        truly_missing = missing - known_missing
        assert not truly_missing, (
            f"fetcher.py 调用了 AbstractDataSource 未声明的方法: {truly_missing}. "
            f"(已知缺失: {missing & known_missing})"
        )

    def test_mock_datasource_has_all_abstract_methods(self):
        """MockDataSource 必须实现 AbstractDataSource 的所有抽象方法"""
        from analysis_v2.data.mock_adapter import MockDataSource

        abstract_methods = set()
        for name, method in inspect.getmembers(AbstractDataSource, predicate=inspect.isfunction):
            if getattr(method, "__isabstractmethod__", False):
                abstract_methods.add(name)

        mock_methods = {
            name for name, method in inspect.getmembers(MockDataSource, predicate=inspect.isfunction)
            if not name.startswith("_")
        }

        missing = abstract_methods - mock_methods
        assert not missing, f"MockDataSource 缺少抽象方法实现: {missing}"

    def test_get_stock_info_contains_required_keys(self):
        """get_stock_info 返回的 Dict 应包含声明的所有键"""
        from analysis_v2.data.mock_adapter import MockDataSource

        ds = MockDataSource(seed=42)
        result = ds.get_stock_info("000001")
        required_keys = {"name", "industry", "list_date", "delist_date", "special_name"}
        assert required_keys.issubset(set(result.keys())), (
            f"get_stock_info 缺少必需键: {required_keys - set(result.keys())}"
        )

    def test_get_trading_calendar_returns_datetimeindex(self):
        """get_trading_calendar 必须返回 pd.DatetimeIndex"""
        from analysis_v2.data.mock_adapter import MockDataSource

        ds = MockDataSource(seed=42)
        result = ds.get_trading_calendar(start_date="2026-01-01", end_date="2026-01-31")
        assert isinstance(result, pd.DatetimeIndex), (
            f"Expected pd.DatetimeIndex, got {type(result).__name__}"
        )

    def test_factor_compute_batch_with_tolerant_policy(self):
        """tolerant 模式下 compute_batch 不因单股错误中断"""
        from analysis_v2.data.mock_adapter import init_mock_data_source
        init_mock_data_source(seed=42)

        factors = FactorRegistry.list_factors()
        if not factors:
            pytest.skip("No factors registered")

        factor = FactorRegistry.get(factors[0])
        if factor is None:
            pytest.skip("Factor not available")

        original_policy = factor.error_policy
        try:
            factor.error_policy = "tolerant"
            result = factor.compute_batch(
                ["000001", "INVALID_SYMBOL_XYZ"],
                end_date="2026-04-26"
            )
            assert isinstance(result, pd.DataFrame)
        finally:
            factor.error_policy = original_policy

    def test_factor_compute_return_type_mismatch_documented(self):
        """验证 compute() 的返回类型声明 (pd.Series) 与实际行为 (Series|DataFrame) 的差异"""
        from analysis_v2.data.mock_adapter import init_mock_data_source
        init_mock_data_source(seed=42)

        # 获取类型注解
        from analysis_v2.factors.base import FactorBase
        hints = getattr(FactorBase.compute, "__annotations__", {})
        return_annotation = hints.get("return", None)

        # 声明返回 pd.Series
        assert return_annotation is pd.Series, (
            f"FactorBase.compute 声明返回 {return_annotation}，"
            f"但 compute_batch 实际处理 DataFrame 返回值。"
            f"类型注解应更新为 Union[pd.Series, pd.DataFrame]"
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
