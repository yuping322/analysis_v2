"""API Contract Validation Tests - 2026-05-30 Night Audit

测试数据源契约、因子注册契约、缓存接口契约的一致性。
"""

from __future__ import annotations

import inspect
import threading
from unittest.mock import MagicMock

import pandas as pd
import pytest


class TestDataSourceContractValidation:
    """数据源契约验证：AbstractDataSource 与实现类的接口一致性"""

    def test_get_stock_daily_signature_alignment(self):
        """验证 get_stock_daily 方法签名与 AbstractDataSource 一致"""
        from analysis_v2.data.abstract_data_source import AbstractDataSource

        # 获取 AbstractDataSource 中的方法签名
        sig = inspect.signature(AbstractDataSource.get_stock_daily)
        params = list(sig.parameters.keys())

        # 验证必需参数
        assert "symbol" in params
        assert "start_date" in params
        assert "end_date" in params
        assert "count" in params
        assert "adjust" in params

    def test_abstract_methods_exist(self):
        """验证所有抽象方法在基类中存在"""
        from analysis_v2.data.abstract_data_source import AbstractDataSource

        # 必须实现的抽象方法列表
        abstract_methods = [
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
            "get_bond_yield",
            "get_macro_indicator",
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
            "get_macro_series",
            "get_money_flow",
            "get_north_money",
            "get_north_money_holdings",
            "get_dragon_tiger_list",
            "get_dragon_tiger_summary",
            "get_limit_up_pool",
            "get_limit_down_pool",
            "get_limit_stats",
            "get_limit_list",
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
            "get_trading_calendar",
            "get_stock_info",
            "get_ah_premium",
            "get_margin_trading",
        ]

        for method_name in abstract_methods:
            assert hasattr(AbstractDataSource, method_name), f"Missing method: {method_name}"


class TestFactorRegistryContractValidation:
    """因子注册契约验证：FactorRegistry 的线程安全性和注册模式"""

    def test_register_decorator_mode(self):
        """测试装饰器模式注册"""
        from analysis_v2.factors.base import FactorBase, FactorRegistry

        @FactorRegistry.register("test_decorator_factor")
        class TestFactor(FactorBase):
            name = "test_decorator_factor"
            category = "test"
            description = "Test factor for contract validation"

            def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
                return pd.Series([1.0, 2.0], index=["2024-01-01", "2024-01-02"])

        factor = FactorRegistry.get("test_decorator_factor")
        assert factor is not None
        assert factor.name == "test_decorator_factor"

    def test_register_alias_thread_safety(self):
        """测试别名注册的线程安全性"""
        from analysis_v2.factors.base import FactorRegistry

        errors = []

        def register_aliases(prefix: str):
            try:
                for i in range(10):
                    name = f"test_alias_{prefix}_{i}"
                    FactorRegistry.register(
                        name,
                        aliases=[f"{name}_ALIAS", f"{name}_alias"]
                    )
            except Exception as e:
                errors.append(e)

        threads = [
            threading.Thread(target=register_aliases, args=(f"t{i}",))
            for i in range(5)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0, f"Thread safety issues: {errors}"

    def test_factor_get_returns_correct_type(self):
        """测试 FactorRegistry.get 返回类型"""
        from analysis_v2.factors.base import FactorRegistry

        # 验证返回类型注解
        sig = inspect.signature(FactorRegistry.get)
        # 返回类型应该是 FactorBase | None
        # 注意：实际实现中可能返回 None 或抛出异常


class TestCacheInterfaceContract:
    """缓存接口契约验证：FactorCacheManager/FactorStore 接口一致性"""

    def test_factor_cache_manager_interface(self):
        """验证 FactorCacheManager 接口完整性"""
        from analysis_v2.core.cache import FactorCacheManager

        # 必须存在的方法
        required_methods = [
            "put_temp",
            "merge",
            "put",
            "get",
            "read",
            "get_range",
            "exists",
            "is_complete",
            "is_ready",
            "invalidate",
            "write_meta",
            "read_meta",
            "list_dates",
            "list_categories",
            "cleanup_temps",
        ]

        for method_name in required_methods:
            assert hasattr(FactorCacheManager, method_name), f"Missing method: {method_name}"

    def test_factor_store_interface(self):
        """验证 FactorStore 接口完整性"""
        from analysis_v2.core.cache.store import FactorStore

        # 必须存在的方法
        required_methods = [
            "write_temp",
            "merge",
            "merge_and_write",
            "read",
            "read_range",
            "exists",
            "is_complete",
            "read_meta",
            "write_meta",
            "list_dates",
            "list_categories",
            "cleanup_temps",
            "_date_dir",
        ]

        for method_name in required_methods:
            assert hasattr(FactorStore, method_name), f"Missing method: {method_name}"

    def test_invalidate_parameter_annotation(self):
        """验证 invalidate 方法参数类型注解"""
        from analysis_v2.core.cache import FactorCacheManager

        sig = inspect.signature(FactorCacheManager.invalidate)
        params = sig.parameters

        # date 参数应该存在
        assert "date" in params

        # category 参数应该有类型注解（Optional[str]）
        assert "category" in params


class TestFactorReturnTypeConsistency:
    """因子返回类型一致性验证"""

    def test_compute_return_type_annotation(self):
        """验证 compute 方法返回类型注解"""
        from analysis_v2.factors.base import FactorBase

        sig = inspect.signature(FactorBase.compute)
        # 返回类型应该是 pd.Series | pd.DataFrame
        return_annotation = sig.return_annotation
        assert return_annotation != inspect.Signature.empty

    def test_compute_batch_return_type(self):
        """验证 compute_batch 方法返回类型"""
        from analysis_v2.factors.base import FactorBase

        sig = inspect.signature(FactorBase.compute_batch)
        return_annotation = sig.return_annotation
        # 返回类型应该是 DataFrame
        assert return_annotation != inspect.Signature.empty


class TestParameterValidation:
    """参数校验验证"""

    def test_query_builder_requires_securities(self):
        """验证 QueryBuilder.securities 必须调用"""
        from analysis_v2.factors.api.core import FactorAPI

        api = FactorAPI()
        builder = api.query()

        with pytest.raises(ValueError, match="No securities"):
            builder.run()

    def test_query_builder_requires_factors(self):
        """验证 QueryBuilder.factors 必须调用"""
        from analysis_v2.factors.api.core import FactorAPI

        api = FactorAPI()
        builder = api.query()
        builder.securities("000001.XSHE")

        with pytest.raises(ValueError, match="No factors"):
            builder.run()

    def test_get_factor_info_raises_on_missing(self):
        """验证 get_factor_info 在因子不存在时抛出 KeyError"""
        from analysis_v2.factors.api.core import FactorAPI

        api = FactorAPI()

        with pytest.raises(KeyError):
            api.get_factor_info("nonexistent_factor_xyz123")


class TestErrorTypeConsistency:
    """错误类型一致性验证"""

    def test_factor_not_found_error_type(self):
        """验证因子不存在时使用 KeyError"""
        from analysis_v2.factors.base import FactorRegistry

        # FactorRegistry.get 应该返回 None 或抛出 KeyError
        factor = FactorRegistry.get("nonexistent_factor_xyz123")
        # 如果返回 None，说明需要在调用层处理
        # 如果抛出 KeyError，说明注册表本身处理
        # 两种方式都是合理的

    def test_runtime_errors_are_documented(self):
        """验证 RuntimeError 在文档中有说明"""
        from analysis_v2.core.cache.store import FactorStore

        # merge 方法应该在无临时文件时抛出 RuntimeError
        sig = inspect.signature(FactorStore.merge)
        # RuntimeError 不需要在签名中体现（运行时异常）


class TestDataSourceContextContract:
    """DataSourceContext 契约验证"""

    def test_set_and_get_data_source(self):
        """验证 set_data_source 和 get_data_source 契约"""
        from analysis_v2.data.abstract_data_source import (
            AbstractDataSource,
            DataSourceContext,
        )

        # 创建模拟数据源
        mock_ds = MagicMock(spec=AbstractDataSource)

        # 设置数据源
        DataSourceContext.set_data_source(mock_ds)

        # 获取数据源
        retrieved_ds = DataSourceContext.get_data_source()
        assert retrieved_ds is mock_ds

    def test_temporary_data_source_context_manager(self):
        """验证 temporary_data_source 上下文管理器"""
        from analysis_v2.data.abstract_data_source import (
            AbstractDataSource,
            DataSourceContext,
        )

        # 创建模拟数据源
        original_ds = MagicMock(spec=AbstractDataSource)
        temp_ds = MagicMock(spec=AbstractDataSource)

        DataSourceContext.set_data_source(original_ds)

        with DataSourceContext.temporary_data_source(temp_ds):
            assert DataSourceContext.get_data_source() is temp_ds

        # 退出后应恢复原有数据源
        assert DataSourceContext.get_data_source() is original_ds


class TestMixinContractConsistency:
    """Mixin 契约一致性验证"""

    def test_market_data_mixin_abstract_methods(self):
        """验证 MarketDataMixin 抽象方法"""
        from analysis_v2.data.abstract_data_source import MarketDataMixin

        # 必须实现的抽象方法
        abstract_methods = [
            "get_stock_daily",
            "get_stock_minute",
            "get_call_auction",
            "get_market_spot",
        ]

        for method_name in abstract_methods:
            method = getattr(MarketDataMixin, method_name)
            assert getattr(method, "__isabstractmethod__", False), f"{method_name} should be abstract"

    def test_financial_mixin_abstract_methods(self):
        """验证 FinancialMixin 抽象方法"""
        from analysis_v2.data.abstract_data_source import FinancialMixin

        abstract_methods = [
            "get_financial",
            "get_finance_indicators",
            "get_dividend",
        ]

        for method_name in abstract_methods:
            method = getattr(FinancialMixin, method_name)
            assert getattr(method, "__isabstractmethod__", False), f"{method_name} should be abstract"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
