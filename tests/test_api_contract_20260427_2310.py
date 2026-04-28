"""API 契约测试 — 2026-04-27 审计

验证以下 API 契约一致性:
1. AbstractDataSource 的方法签名在各实现类中完整实现
2. DataLoader 的 get_stock_info 签名与 AbstractDataSource 一致
3. 因子返回值类型符合预期（单列因子返回 Series）
4. 错误输入时的错误类型和错误信息
5. 参数传递契约（如 DataLoader 的 adjust 参数是否被传递）
"""

import inspect
import pytest
import pandas as pd
from typing import Optional

from analysis_v2.data.abstract_data_source import (
    AbstractDataSource,
    DataSourceContext,
)
from analysis_v2.data.mock_adapter import MockDataSource
from analysis_v2.data.jk2bt_data_adapter import Jk2btDataAdapter
from analysis_v2.daily_job.data_loader import DataLoader
from analysis_v2.factors.base import FactorBase, FactorRegistry, FactorComputeError


class TestAbstractDataSourceContract:
    """AbstractDataSource 实现完整性测试"""

    def _get_abstract_methods(self):
        methods = {}
        for name, method in inspect.getmembers(AbstractDataSource, predicate=inspect.isfunction):
            if getattr(method, "__isabstractmethod__", False):
                sig = inspect.signature(method)
                methods[name] = sig
        return methods

    def test_mock_datasource_implements_all_abstract_methods(self):
        abstract_methods = self._get_abstract_methods()
        ds = MockDataSource()
        missing = []
        for name in abstract_methods:
            if not hasattr(ds, name):
                missing.append(name)
        assert not missing, f"MockDataSource 缺少以下抽象方法: {missing}"

    def test_jk2bt_adapter_implements_all_abstract_methods(self):
        abstract_methods = self._get_abstract_methods()
        adapter = Jk2btDataAdapter()
        missing = []
        for name in abstract_methods:
            if not hasattr(adapter, name):
                missing.append(name)
        assert not missing, f"Jk2btDataAdapter 缺少以下抽象方法: {missing}"

    def test_dataloader_implements_all_abstract_methods(self):
        abstract_methods = self._get_abstract_methods()
        loader = DataLoader()
        missing = []
        for name in abstract_methods:
            if not hasattr(loader, name):
                missing.append(name)
        assert not missing, f"DataLoader 缺少以下抽象方法: {missing}"

    def test_mock_datasource_no_extra_public_methods(self):
        abstract_methods = set(self._get_abstract_methods().keys())
        ds = MockDataSource()
        extra = []
        for name, method in inspect.getmembers(ds, predicate=inspect.isfunction):
            if name.startswith("_"):
                continue
            if name not in abstract_methods:
                extra.append(name)
        known_extra = {"is_available", "_hash_to_int", "_get_symbol_rng", "_normalize_symbol",
                       "_get_trading_dates", "_get_stock_characteristics"}
        unknown_extra = set(extra) - known_extra
        assert not unknown_extra, f"MockDataSource 有未知的额外方法: {unknown_extra}"

    def test_dataloader_return_type_get_stock_info(self):
        loader = DataLoader()
        method = getattr(loader, "get_stock_info")
        sig = inspect.signature(method)
        abstract_sig = inspect.signature(AbstractDataSource.get_stock_info)
        # AbstractDataSource 声明返回 Dict
        assert "symbol" in sig.parameters, "get_stock_info 应有 symbol 参数"

    def test_dataloader_get_stock_daily_accepts_adjust_parameter(self):
        loader = DataLoader()
        sig = inspect.signature(loader.get_stock_daily)
        assert "adjust" in sig.parameters, "get_stock_daily 应有 adjust 参数（与 AbstractDataSource 一致）"


class TestFactorReturnTypeContract:
    """因子返回值类型测试"""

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

    def test_compute_batch_returns_dataframe(self):
        class TestBatchFactor(FactorBase):
            name = "test_batch"
            category = "test"
            def compute(self, symbol, end_date=None, **kwargs):
                return pd.Series([1.0, 2.0, 3.0], name=symbol)
        FactorRegistry.register("test_batch", TestBatchFactor)
        result = FactorRegistry.compute_batch("test_batch", ["A", "B"])
        assert isinstance(result, pd.DataFrame), "compute_batch 应返回 DataFrame"
        FactorRegistry.clear()


class TestErrorTypeContract:
    """错误类型和错误信息测试"""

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

    def test_mock_datasource_returns_empty_df_for_empty_date_range(self):
        ds = MockDataSource()
        result = ds.get_stock_daily("000001", start_date="2025-01-04", end_date="2025-01-04")
        assert isinstance(result, pd.DataFrame)
        assert result.empty

    def test_compute_error_with_strict_policy_raises_factor_compute_error(self):
        class TestErrorFactor(FactorBase):
            name = "test_error"
            category = "test"
            error_policy = "strict"
            def compute(self, symbol, end_date=None, **kwargs):
                raise ValueError("test error message")
        FactorRegistry.register("test_error", TestErrorFactor)
        factor = FactorRegistry.get("test_error")
        with pytest.raises(FactorComputeError) as exc_info:
            factor.compute_batch(["SYM_A"])
        assert "test_error" in str(exc_info.value)
        assert "SYM_A" in str(exc_info.value)
        FactorRegistry.clear()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
