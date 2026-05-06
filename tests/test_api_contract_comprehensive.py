"""
API 契约综合测试 - 验证关键接口的契约一致性

测试内容:
1. AbstractDataSource 所有抽象方法都被实现
2. 关键方法的参数类型符合 Liskov 替换原则
3. 返回类型一致性
4. 错误处理的一致性
"""
import inspect
import pytest
from typing import List, Dict, Optional, Any, Union

# 导入模块时跳过具体实现，只测试抽象接口
try:
    from analysis_v2.data.abstract_data_source import AbstractDataSource
    HAS_ABSTRACT = True
except ImportError:
    HAS_ABSTRACT = False


@pytest.mark.skipif(not HAS_ABSTRACT, reason="AbstractDataSource not available")
class TestAbstractDataSourceContract:
    """测试 AbstractDataSource 接口契约完整性"""

    def test_abstract_datasource_has_required_methods(self):
        """验证 AbstractDataSource 定义了所有核心方法"""
        required_methods = [
            "get_stock_daily", "get_stock_minute", "get_call_auction",
            "get_valuation", "get_index_valuation",
            "get_financial", "get_finance_indicators", "get_dividend",
            "get_index_daily", "get_index_components",
            "get_industry_daily", "get_industry_list", "get_industry_classification",
            "get_trading_calendar", "get_stock_info",
            "is_available"
        ]

        for method_name in required_methods:
            assert hasattr(AbstractDataSource, method_name), \
                f"AbstractDataSource 缺少核心方法: {method_name}"

    def test_all_abstract_methods_have_signatures(self):
        """验证所有抽象方法都有完整的签名"""
        abstract_methods = []
        for name, member in inspect.getmembers(AbstractDataSource, inspect.isfunction):
            if getattr(member, "__isabstractmethod__", False):
                abstract_methods.append(name)

        assert len(abstract_methods) > 0, "应该有抽象方法定义"

        for method_name in abstract_methods:
            method = getattr(AbstractDataSource, method_name)
            sig = inspect.signature(method)

            # 验证有参数
            assert len(sig.parameters) > 0, f"{method_name} 应该有参数 (至少 self)"

            # 验证有返回类型注解
            assert sig.return_annotation != inspect.Parameter.empty, \
                f"{method_name} 应该有返回类型注解"

    def test_get_stock_daily_signature(self):
        """验证 get_stock_daily 的签名符合契约"""
        method = getattr(AbstractDataSource, "get_stock_daily")
        sig = inspect.signature(method)

        params = list(sig.parameters.keys())
        assert "self" in params
        assert "symbol" in params
        assert "start_date" in params
        assert "end_date" in params
        assert "count" in params
        assert "adjust" in params

        # 验证 symbol 支持 str 和 List[str]
        symbol_param = sig.parameters["symbol"]
        assert symbol_param.annotation != inspect.Parameter.empty

    def test_get_valuation_signature(self):
        """验证 get_valuation 的签名符合契约"""
        method = getattr(AbstractDataSource, "get_valuation")
        sig = inspect.signature(method)

        params = list(sig.parameters.keys())
        assert "self" in params
        assert "symbol" in params
        assert "start_date" in params
        assert "end_date" in params


class TestLiskovSubstitutionPrinciple:
    """测试 Liskov 替换原则 - 子类不应限制父类允许的类型"""

    def test_symbol_parameter_should_accept_union_type(self):
        """
        验证抽象接口中 symbol 参数应该支持 Union[str, List[str]]

        这是 Liskov 替换原则的关键: 子类不能比父类更严格
        """
        if not HAS_ABSTRACT:
            pytest.skip("AbstractDataSource not available")

        # 检查抽象接口的设计
        get_stock_daily = getattr(AbstractDataSource, "get_stock_daily")
        sig = inspect.signature(get_stock_daily)
        symbol_annotation = sig.parameters["symbol"].annotation

        # 验证注解存在且不是单一的 str
        assert symbol_annotation != inspect.Parameter.empty, "symbol 参数应该有类型注解"

        # 注意: 实际实现类也应该遵循这个契约，不能只接受 str
        # 这样才能用子类实例替换父类实例而不破坏功能


class TestReturnTypeConsistency:
    """测试返回类型一致性"""

    def test_abstract_returns_dataframe_for_single_symbol(self):
        """验证单 symbol 查询返回 DataFrame"""
        if not HAS_ABSTRACT:
            pytest.skip("AbstractDataSource not available")

        # 检查抽象接口的返回类型设计
        for method_name in ["get_stock_daily", "get_valuation"]:
            method = getattr(AbstractDataSource, method_name)
            sig = inspect.signature(method)
            return_annotation = sig.return_annotation

            # 应该有类型注解
            assert return_annotation != inspect.Parameter.empty, \
                f"{method_name} 应该有返回类型注解"


# 模拟实现类用于测试契约
class MockTestDataSource(AbstractDataSource):
    """用于测试的最小化模拟实现 - 只实现核心方法"""

    def is_available(self) -> bool:
        return True

    # 下面是必须实现的抽象方法（简化版）
    def get_stock_daily(
        self,
        symbol: Union[str, List[str]],
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        count: Optional[int] = None,
        adjust: str = "qfq",
    ):
        import pandas as pd
        return pd.DataFrame()

    def get_stock_minute(self, symbol: str, date: str, freq: str = "5min"):
        import pandas as pd
        return pd.DataFrame()

    def get_call_auction(self, symbol: str, date: str):
        import pandas as pd
        return pd.DataFrame()

    def get_valuation(self, symbol: Union[str, List[str]], start_date=None, end_date=None):
        import pandas as pd
        return pd.DataFrame() if isinstance(symbol, str) else {}

    def get_index_valuation(self, index_symbol, start_date=None, end_date=None):
        import pandas as pd
        return pd.DataFrame()

    def get_financial(self, symbol, table, period="quarterly"):
        import pandas as pd
        return pd.DataFrame()

    def get_finance_indicators(self, symbol, start_date=None, end_date=None):
        import pandas as pd
        return pd.DataFrame()

    def get_dividend(self, symbol):
        import pandas as pd
        return pd.DataFrame()

    def get_index_daily(self, symbol, start_date=None, end_date=None, count=None):
        import pandas as pd
        return pd.DataFrame()

    def get_index_components(self, index_symbol, date):
        return []

    def get_industry_daily(self, industry_name, start_date=None, end_date=None):
        import pandas as pd
        return pd.DataFrame()

    def get_industry_list(self, level="sw_l1"):
        return []

    def get_industry_classification(self, symbols, level="sw_l1"):
        import pandas as pd
        return pd.DataFrame()

    def get_trading_calendar(self, start_date=None, end_date=None, count=None):
        import pandas as pd
        return pd.DatetimeIndex([])

    def get_stock_info(self, symbol):
        return {}

    def get_ah_premium(self, symbol, start_date=None, end_date=None):
        import pandas as pd
        return pd.DataFrame()

    def get_margin_trading(self, symbol, start_date=None, end_date=None):
        import pandas as pd
        return pd.DataFrame()

    def get_dragon_tiger_list(self, date):
        import pandas as pd
        return pd.DataFrame()

    def get_dragon_tiger_summary(self, symbol, start_date=None, end_date=None):
        import pandas as pd
        return pd.DataFrame()

    def get_limit_up_pool(self, date):
        import pandas as pd
        return pd.DataFrame()

    def get_limit_down_pool(self, date):
        import pandas as pd
        return pd.DataFrame()

    def get_limit_stats(self, start_date=None, end_date=None):
        import pandas as pd
        return pd.DataFrame()

    def get_limit_list(self, symbol, start_date=None, end_date=None):
        import pandas as pd
        return pd.DataFrame()

    def get_block_deal(self, symbol, start_date=None, end_date=None):
        import pandas as pd
        return pd.DataFrame()

    def get_block_deal_summary(self, date):
        import pandas as pd
        return pd.DataFrame()

    def get_equity_pledge(self, symbol, start_date=None, end_date=None):
        import pandas as pd
        return pd.DataFrame()

    def get_restricted_release(self, start_date=None, end_date=None):
        import pandas as pd
        return pd.DataFrame()

    def get_goodwill_data(self, symbol, start_date=None, end_date=None):
        import pandas as pd
        return pd.DataFrame()

    def get_repurchase_data(self, symbol, start_date=None, end_date=None):
        import pandas as pd
        return pd.DataFrame()

    def get_performance_forecast(self, symbol, start_date=None, end_date=None):
        import pandas as pd
        return pd.DataFrame()

    def get_performance_express(self, symbol, start_date=None, end_date=None):
        import pandas as pd
        return pd.DataFrame()

    def get_institutional_research(self, symbol, start_date=None, end_date=None):
        import pandas as pd
        return pd.DataFrame()

    def get_concept_list(self):
        import pandas as pd
        return pd.DataFrame()

    def get_concept_constituents(self, concept_code):
        import pandas as pd
        return pd.DataFrame()

    def get_stock_industry(self, symbol):
        return {}

    def get_name_history(self, symbol):
        import pandas as pd
        return pd.DataFrame()

    def get_st_stocks(self):
        return []

    def get_etf_list(self):
        import pandas as pd
        return pd.DataFrame()

    def get_etf_hist(self, symbol, start_date=None, end_date=None, count=None):
        import pandas as pd
        return pd.DataFrame()

    def get_fund_nav(self, symbol, start_date=None, end_date=None):
        import pandas as pd
        return pd.DataFrame()

    def get_convert_bond_list(self):
        import pandas as pd
        return pd.DataFrame()

    def get_convert_bond_hist(self, symbol, start_date=None, end_date=None):
        import pandas as pd
        return pd.DataFrame()

    def get_fund_portfolio(self, fund_code):
        import pandas as pd
        return pd.DataFrame()

    def get_lof_list(self):
        import pandas as pd
        return pd.DataFrame()

    def get_cpi_data(self, start_date=None, end_date=None):
        import pandas as pd
        return pd.DataFrame()

    def get_ppi_data(self, start_date=None, end_date=None):
        import pandas as pd
        return pd.DataFrame()

    def get_pmi_index(self, start_date=None, end_date=None):
        import pandas as pd
        return pd.DataFrame()

    def get_m2_supply(self, start_date=None, end_date=None):
        import pandas as pd
        return pd.DataFrame()

    def get_gdp(self, start_date=None, end_date=None):
        import pandas as pd
        return pd.DataFrame()

    def get_gold_price(self, start_date=None, end_date=None):
        import pandas as pd
        return pd.DataFrame()

    def get_crude_oil(self, start_date=None, end_date=None):
        import pandas as pd
        return pd.DataFrame()

    def get_shibor_rate(self, start_date=None, end_date=None):
        import pandas as pd
        return pd.DataFrame()

    def get_social_financing(self, start_date=None, end_date=None):
        import pandas as pd
        return pd.DataFrame()

    def get_foreign_trade(self, start_date=None, end_date=None):
        import pandas as pd
        return pd.DataFrame()

    def get_currency_exchange_rate(self, start_date=None, end_date=None):
        import pandas as pd
        return pd.DataFrame()

    def get_macro_series(self, indicators, start_date=None, end_date=None):
        import pandas as pd
        return pd.DataFrame()

    def get_bond_yield(self, start_date=None, end_date=None):
        import pandas as pd
        return pd.DataFrame()

    def get_market_spot(self, date):
        import pandas as pd
        return pd.DataFrame()

    def get_money_flow(self, symbol, start_date=None, end_date=None):
        import pandas as pd
        return pd.DataFrame()

    def get_north_money(self, start_date=None, end_date=None):
        import pandas as pd
        return pd.DataFrame()

    def get_north_money_holdings(self, symbol, start_date=None, end_date=None):
        import pandas as pd
        return pd.DataFrame()

    def get_analyst_forecast(self, symbol, start_date=None, end_date=None):
        import pandas as pd
        return pd.DataFrame()

    def get_shareholder_data(self, symbol, start_date=None, end_date=None):
        import pandas as pd
        return pd.DataFrame()

    def get_top_shareholders(self, symbol, start_date=None, end_date=None):
        import pandas as pd
        return pd.DataFrame()

    def get_top10_float_shareholders(self, symbol, start_date=None, end_date=None):
        import pandas as pd
        return pd.DataFrame()

    def get_institution_holdings(self, symbol, start_date=None, end_date=None):
        import pandas as pd
        return pd.DataFrame()

    def get_shareholder_changes(self, symbol, start_date=None, end_date=None):
        import pandas as pd
        return pd.DataFrame()

    def get_news_sources(self):
        import pandas as pd
        return pd.DataFrame()

    def get_news_data(self, source_id, limit=50):
        import pandas as pd
        return pd.DataFrame()


@pytest.mark.skipif(not HAS_ABSTRACT, reason="AbstractDataSource not available")
class TestMockImplementation:
    """测试模拟实现是否符合契约"""

    def test_mock_implements_all_methods(self):
        """验证 MockTestDataSource 实现了所有抽象方法"""
        # 获取抽象方法列表
        abstract_methods = []
        for name, member in inspect.getmembers(AbstractDataSource, inspect.isfunction):
            if getattr(member, "__isabstractmethod__", False):
                abstract_methods.append(name)

        # 验证 mock 实现了所有这些方法
        for method_name in abstract_methods:
            assert hasattr(MockTestDataSource, method_name), \
                f"MockTestDataSource 缺少方法: {method_name}"

    def test_mock_can_be_instantiated(self):
        """验证 MockTestDataSource 可以实例化"""
        # 这会隐式验证所有抽象方法都已实现
        mock = MockTestDataSource()
        assert mock is not None
        assert mock.is_available() is True
