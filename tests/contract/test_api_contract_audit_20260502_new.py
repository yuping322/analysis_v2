"""
API契约与类型安全审计 - 2026-05-02

审计方向:
1. 数据源契约 - AbstractDataSource 实现类完整性
2. 因子注册契约 - FactorRegistry 线程安全
3. 缓存接口契约 - CacheManager 接口一致性
"""
import pytest
from analysis_v2.data.abstract_data_source import AbstractDataSource, DataSourceContext
from analysis_v2.factors.base import FactorRegistry
from analysis_v2.core.cache.manager import FactorCacheManager


class TestDataSourceContract:
    """测试数据源契约"""

    def test_all_abstract_methods_present(self):
        """验证 AbstractDataSource 有预期的抽象方法"""
        abstract_methods = AbstractDataSource.__abstractmethods__
        expected_methods = {
            "get_stock_daily", "get_stock_minute", "get_call_auction",
            "get_valuation", "get_index_valuation", "get_financial",
            "get_finance_indicators", "get_dividend", "get_index_daily",
            "get_index_components", "get_industry_daily", "get_industry_list",
            "get_industry_classification", "get_bond_yield", "get_market_spot",
            "get_money_flow", "get_north_money", "get_north_money_holdings",
            "get_analyst_forecast", "get_shareholder_data", "get_macro_indicator",
            "get_trading_calendar", "get_stock_info", "get_ah_premium",
            "get_margin_trading", "get_dragon_tiger_list", "get_dragon_tiger_summary",
            "get_limit_up_pool", "get_limit_down_pool", "get_limit_stats",
            "get_limit_list", "get_block_deal", "get_block_deal_summary",
            "get_equity_pledge", "get_restricted_release", "get_goodwill_data",
            "get_repurchase_data", "get_performance_forecast", "get_performance_express",
            "get_institutional_research", "get_concept_list", "get_concept_constituents",
            "get_stock_industry", "get_name_history", "get_st_stocks",
            "get_etf_list", "get_etf_hist", "get_fund_nav", "get_convert_bond_list",
            "get_convert_bond_hist", "get_fund_portfolio", "get_lof_list",
            "get_cpi_data", "get_ppi_data", "get_pmi_index", "get_m2_supply",
            "get_gdp", "get_gold_price", "get_crude_oil", "get_shibor_rate",
            "get_social_financing", "get_foreign_trade", "get_currency_exchange_rate",
            "get_macro_series", "get_top_shareholders", "get_top10_float_shareholders",
            "get_institution_holdings", "get_shareholder_changes"
        }

        # Check that all expected methods are present (subset)
        for method in expected_methods:
            assert method in abstract_methods, f"Missing expected abstract method: {method}"


class TestFactorRegistryContract:
    """测试因子注册契约"""

    def test_factor_registry_thread_safety(self):
        """验证 FactorRegistry 具有线程安全机制"""
        assert hasattr(FactorRegistry, "_lock"), "FactorRegistry should have a _lock attribute"
        import threading
        assert isinstance(FactorRegistry._lock, type(threading.RLock())), \
            "FactorRegistry._lock should be an RLock"


class TestCacheInterfaceContract:
    """测试缓存接口契约"""

    def test_cache_manager_public_api(self):
        """验证 FactorCacheManager 有预期的公共方法"""
        expected_methods = {
            "put_temp", "merge", "put", "get", "get_range",
            "exists", "is_complete", "is_ready", "write_meta",
            "read_meta", "list_dates", "list_categories",
            "cleanup_temps", "invalidate"
        }

        for method in expected_methods:
            assert hasattr(FactorCacheManager, method), \
                f"FactorCacheManager missing expected method: {method}"
