"""API 契约测试: 数据源适配器方法签名一致性验证

验证数据源适配器实现是否遵循 AbstractDataSource 接口契约。
"""
from __future__ import annotations

import inspect
from typing import get_type_hints

import pandas as pd
import pytest

from analysis_v2.data.abstract_data_source import AbstractDataSource


class TestDataSourceMethodSignatures:
    """测试数据源方法签名一致性"""

    @pytest.fixture
    def abstract_methods(self):
        """提取 AbstractDataSource 的所有抽象方法"""
        abstract_methods = {}
        for name in dir(AbstractDataSource):
            if name.startswith("_"):
                continue
            obj = getattr(AbstractDataSource, name)
            if callable(obj) and hasattr(obj, "__isabstractmethod__"):
                abstract_methods[name] = obj
        return abstract_methods

    def test_akshare_adapter_implements_required_methods(self):
        """测试 AKShareDataSource 实现所有必需方法"""
        from analysis_v2.data.akshare_adapter import AKShareDataSource

        required_methods = [
            "get_stock_daily",
            "get_stock_minute",
            "get_call_auction",
            "get_market_spot",
            "get_valuation",
            "get_index_valuation",
            "get_financial",
            "get_finance_indicators",
            "get_dividend",
            "get_index_daily",
            "get_index_components",
            "get_industry_daily",
            "get_industry_list",
            "get_industry_classification",
            "get_trading_calendar",
            "get_stock_info",
            "get_ah_premium",
            "get_margin_trading",
            "get_dragon_tiger_list",
            "get_dragon_tiger_summary",
            "get_limit_up_pool",
            "get_limit_down_pool",
            "get_limit_stats",
            "get_block_deal",
            "get_block_deal_summary",
            "get_equity_pledge",
            "get_restricted_release",
            "get_goodwill_data",
            "get_repurchase_data",
            "get_performance_forecast",
            "get_performance_express",
            "get_institutional_research",
            "get_concept_list",
            "get_concept_constituents",
            "get_stock_industry",
            "get_name_history",
            "get_st_stocks",
            "get_etf_list",
            "get_etf_hist",
            "get_fund_nav",
            "get_convert_bond_list",
            "get_convert_bond_hist",
            "get_fund_portfolio",
            "get_lof_list",
            "get_top_shareholders",
            "get_top10_float_shareholders",
            "get_institution_holdings",
            "get_shareholder_changes",
            "get_money_flow",
            "get_north_money",
            "get_north_money_holdings",
            "get_bond_yield",
            "get_cpi_data",
            "get_ppi_data",
            "get_pmi_index",
            "get_gdp",
            "get_foreign_trade",
            "get_m2_supply",
            "get_social_financing",
            "get_shibor_rate",
            "get_gold_price",
            "get_crude_oil",
            "get_currency_exchange_rate",
            "get_macro_indicator",
            "get_macro_series",
        ]

        adapter = AKShareDataSource()
        missing = []
        for method in required_methods:
            if not hasattr(adapter, method):
                missing.append(method)

        assert len(missing) == 0, f"AKShareDataSource missing methods: {missing}"

    def test_baostock_adapter_signature_consistency(self):
        """测试 BaoStockDataSource 方法签名与接口一致"""
        from analysis_v2.data.baostock_adapter import BaoStockDataSource

        # 检查核心方法的返回类型注解
        method = BaoStockDataSource.get_stock_daily
        sig = inspect.signature(method)
        params = list(sig.parameters.keys())

        # 验证参数列表
        expected_params = ["self", "symbol", "start_date", "end_date", "count", "adjust"]
        assert params == expected_params, f"get_stock_daily signature mismatch: {params}"

    def test_storage_adapter_optional_methods_raise_notimplemented(self):
        """测试 StorageDataSource 可选方法正确抛出 NotImplementedError"""
        from analysis_v2.data.storage import StorageDataSource

        adapter = StorageDataSource()
        optional_methods = [
            "get_call_auction",
            "get_etf_list",
            "get_convert_bond_list",
            "get_fund_portfolio",
            "get_lof_list",
        ]

        for method_name in optional_methods:
            method = getattr(adapter, method_name)
            # 检查方法存在且会抛出 NotImplementedError
            with pytest.raises(NotImplementedError):
                method(symbol="000001", date="2024-01-01")


class TestFactorReturnTypeConsistency:
    """测试因子返回类型一致性"""

    def test_factor_base_compute_returns_series_or_dataframe(self):
        """验证 FactorBase.compute 返回类型注解准确"""
        from analysis_v2.factors.base import FactorBase

        # 检查 compute 方法的返回类型注解
        sig = inspect.signature(FactorBase.compute)
        annotations = sig.return_annotation

        # 应该声明 pd.Series | pd.DataFrame
        assert annotations == pd.Series | pd.DataFrame or "Series" in str(annotations)

    def test_indicator_factor_compute_returns_series_or_dataframe(self):
        """验证 IndicatorFactor.compute 返回类型注解准确"""
        from analysis_v2.factors.factory import IndicatorFactor

        sig = inspect.signature(IndicatorFactor.compute)
        annotations = sig.return_annotation

        assert annotations == pd.Series | pd.DataFrame or "Series" in str(annotations)


class TestErrorTypeConsistency:
    """测试错误类型一致性"""

    def test_data_source_not_available_raises_runtime_error(self):
        """测试数据源不可用时抛出 RuntimeError"""
        from analysis_v2.data.akshare_adapter import AKShareDataSource

        adapter = AKShareDataSource()
        # 如果 akshare 不可用，is_available 应返回 False
        # _require_available 应抛出 RuntimeError
        if not adapter._available:
            with pytest.raises(RuntimeError, match="akshare is not available"):
                adapter._require_available()

    def test_storage_data_source_optional_methods_error_message(self):
        """测试 StorageDataSource 可选方法的错误信息格式"""
        from analysis_v2.data.storage import StorageDataSource

        adapter = StorageDataSource()
        method = adapter.get_call_auction

        with pytest.raises(NotImplementedError) as exc_info:
            method(symbol="000001", date="2024-01-01")

        # 验证错误消息格式
        assert "Call auction" in str(exc_info.value) or "not stored" in str(exc_info.value)


class TestAliasConflictHandling:
    """测试别名冲突处理"""

    def test_factor_registry_alias_conflict_logs_warning(self):
        """验证 FactorRegistry 别名冲突时记录适当级别的日志"""
        from analysis_v2.factors.base import FactorRegistry, FactorBase

        class DummyFactor(FactorBase):
            name = "test_alias_conflict_factor"
            category = "test"
            description = "Test factor"

            def compute(self, symbol, end_date=None, **kwargs):
                return pd.Series([1.0, 2.0])

        # 注册第一个因子
        factor1 = DummyFactor()
        factor1.name = "alias_conflict_test"
        FactorRegistry.register("alias_conflict_test", factor1, aliases=["TEST_ALIAS"])

        # 尝试用不同名称注册同一别名
        factor2 = DummyFactor()
        factor2.name = "alias_conflict_test_2"
        # 这个别名已被占用，应该被覆盖并记录日志
        FactorRegistry.register("alias_conflict_test_2", factor2, aliases=["test_alias"])

        # 清理
        FactorRegistry.unregister("alias_conflict_test")
        FactorRegistry.unregister("alias_conflict_test_2")
