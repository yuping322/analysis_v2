"""多源路由器

实现 AutoDataSource，根据数据类型自动选择最优数据源。
支持按优先级依次尝试，首个成功返回数据的源被使用。
"""

import logging
from typing import Optional, List, Dict

import pandas as pd

from .abstract_data_source import (
    AbstractDataSource,
    AdjustType,
    FinancialTable,
    ReportPeriod,
    MinuteFreq,
    IndustryLevel,
    DataSourceContext,
)

logger = logging.getLogger(__name__)

# 数据类型 → 数据源优先级
# 根据数据可用性测试结果优化：
# - north_money/north_holdings: eastmoney 稳定可用
# - money_flow: 所有源都失败 (API问题)
# - financials: akshare 基本可用但缺扣非净利润，tushare更完整
_DEFAULT_PRIORITY = {
    "daily_ohlcv": ["eastmoney", "akshare", "baostock", "efinance"],
    "valuation": ["eastmoney", "akshare", "tushare"],
    "financials": ["tushare", "akshare", "baostock"],  # tushare财务数据更完整
    "macro": ["akshare", "eastmoney"],
    "trading_events": ["eastmoney", "akshare"],
    "funds": ["eastmoney"],
    "northbound": ["eastmoney", "akshare"],  # eastmoney的北向数据稳定
    "industry": ["akshare", "eastmoney"],
    "auxiliary": ["akshare", "baostock", "eastmoney"],
}


class AutoDataSource(AbstractDataSource):
    """自动路由数据源

    根据数据类型优先级尝试多个数据源，返回首个成功的数据。
    """

    def __init__(self, priority: Optional[Dict[str, List[str]]] = None):
        self._priority = priority or _DEFAULT_PRIORITY
        self._sources: Dict[str, AbstractDataSource] = {}
        self._init_sources()

    def _init_sources(self):
        """懒加载初始化所有可能的数据源"""
        all_sources = set()
        for sources in self._priority.values():
            all_sources.update(sources)

        for source_name in all_sources:
            try:
                if source_name == "akshare":
                    from .akshare_adapter import AKShareDataSource
                    self._sources[source_name] = AKShareDataSource()
                elif source_name == "eastmoney":
                    from .eastmoney_adapter import EastMoneyDataSource
                    self._sources[source_name] = EastMoneyDataSource()
                elif source_name == "baostock":
                    from .baostock_adapter import BaoStockDataSource
                    self._sources[source_name] = BaoStockDataSource()
                elif source_name == "tushare":
                    from .tushare_adapter import TushareDataSource
                    self._sources[source_name] = TushareDataSource()
                elif source_name == "efinance":
                    from .efinance_adapter import EFinanceDataSource
                    self._sources[source_name] = EFinanceDataSource()
            except Exception as e:
                logger.debug(f"Failed to initialize {source_name}: {e}")

    def _try_sources(self, data_type: str, func_name: str, *args, **kwargs):
        """按优先级尝试数据源"""
        sources = self._priority.get(data_type, ["akshare"])
        result_type = kwargs.pop("_result_type", pd.DataFrame)
        for source_name in sources:
            source = self._sources.get(source_name)
            if source is None:
                continue
            try:
                method = getattr(source, func_name, None)
                if method is None:
                    continue
                result = method(*args, **kwargs)
                if result is not None:
                    if isinstance(result, pd.DataFrame) and result.empty:
                        continue
                    if isinstance(result, list) and len(result) == 0:
                        continue
                    if isinstance(result, dict) and len(result) == 0:
                        continue
                return result
            except NotImplementedError:
                continue
            except Exception as e:
                logger.warning(f"{source_name}.{func_name} failed: {e}")
                continue
        # 如果所有源都失败，返回空结果
        if result_type == pd.DataFrame:
            return pd.DataFrame()
        elif result_type == list:
            return []
        elif result_type == dict:
            return {}
        return None

    # ==================== 所有抽象方法通过 _try_sources 路由 ====================

    def get_stock_daily(self, symbol, start_date=None, end_date=None, count=None, adjust="qfq"):
        return self._try_sources("daily_ohlcv", "get_stock_daily", symbol, start_date, end_date, count, adjust)

    def get_stock_daily_batch(self, symbols, start_date=None, end_date=None, count=None, adjust="qfq"):
        return self._try_sources("daily_ohlcv", "get_stock_daily_batch", symbols, start_date, end_date, count, adjust)

    def get_stock_minute(self, symbol, date, freq="5min"):
        return self._try_sources("daily_ohlcv", "get_stock_minute", symbol, date, freq)

    def get_call_auction(self, symbol, date):
        return pd.DataFrame()

    def get_valuation(self, symbol, start_date=None, end_date=None):
        return self._try_sources("valuation", "get_valuation", symbol, start_date, end_date)

    def get_valuation_batch(self, symbols, start_date=None, end_date=None):
        return self._try_sources("valuation", "get_valuation_batch", symbols, start_date, end_date)

    def get_index_valuation(self, index_symbol, start_date=None, end_date=None):
        return self._try_sources("valuation", "get_index_valuation", index_symbol, start_date, end_date)

    def get_financial(self, symbol, table, period="quarterly"):
        return self._try_sources("financials", "get_financial", symbol, table, period)

    def get_finance_indicators(self, symbol, start_date=None, end_date=None):
        return self._try_sources("financials", "get_finance_indicators", symbol, start_date, end_date)

    def get_dividend(self, symbol):
        return self._try_sources("financials", "get_dividend", symbol)

    def get_index_daily(self, symbol, start_date=None, end_date=None, count=None):
        return self._try_sources("daily_ohlcv", "get_index_daily", symbol, start_date, end_date, count)

    def get_index_components(self, index_symbol, date):
        return self._try_sources("auxiliary", "get_index_components", index_symbol, date)

    def get_industry_daily(self, industry_name, start_date=None, end_date=None):
        return self._try_sources("industry", "get_industry_daily", industry_name, start_date, end_date)

    def get_industry_list(self, level="sw_l1"):
        return self._try_sources("industry", "get_industry_list", level)

    def get_industry_classification(self, symbols, level="sw_l1"):
        return self._try_sources("industry", "get_industry_classification", symbols, level)

    def get_bond_yield(self, start_date=None, end_date=None):
        return self._try_sources("macro", "get_bond_yield", start_date, end_date)

    def get_market_spot(self, date):
        return self._try_sources("auxiliary", "get_market_spot", date)

    def get_money_flow(self, symbol, start_date=None, end_date=None):
        return self._try_sources("northbound", "get_money_flow", symbol, start_date, end_date)

    def get_north_money(self, start_date=None, end_date=None):
        return self._try_sources("northbound", "get_north_money", start_date, end_date)

    def get_north_money_holdings(self, symbol, start_date=None, end_date=None):
        return self._try_sources("northbound", "get_north_money_holdings", symbol, start_date, end_date)

    def get_analyst_forecast(self, symbol, start_date=None, end_date=None):
        return self._try_sources("financials", "get_analyst_forecast", symbol, start_date, end_date)

    def get_shareholder_data(self, symbol, start_date=None, end_date=None):
        return self._try_sources("auxiliary", "get_shareholder_data", symbol, start_date, end_date)

    def get_macro_indicator(self, indicator_type, start_date=None, end_date=None):
        return self._try_sources("macro", "get_macro_indicator", indicator_type, start_date, end_date)

    def get_trading_calendar(self, start_date=None, end_date=None):
        return self._try_sources("auxiliary", "get_trading_calendar", start_date, end_date)

    def get_stock_info(self, symbol):
        return self._try_sources("auxiliary", "get_stock_info", symbol, _result_type=dict)

    def get_ah_premium(self, symbol, start_date=None, end_date=None):
        return self._try_sources("auxiliary", "get_ah_premium", symbol, start_date, end_date)

    def get_margin_trading(self, symbol, start_date=None, end_date=None):
        return self._try_sources("auxiliary", "get_margin_trading", symbol, start_date, end_date)

    # ==================== 扩展方法 ====================

    def get_dragon_tiger_list(self, date):
        return self._try_sources("trading_events", "get_dragon_tiger_list", date)

    def get_dragon_tiger_summary(self, symbol, start_date=None, end_date=None):
        return self._try_sources("trading_events", "get_dragon_tiger_summary", symbol, start_date, end_date)

    def get_limit_up_pool(self, date):
        return self._try_sources("trading_events", "get_limit_up_pool", date)

    def get_limit_down_pool(self, date):
        return self._try_sources("trading_events", "get_limit_down_pool", date)

    def get_limit_stats(self, start_date=None, end_date=None):
        return self._try_sources("trading_events", "get_limit_stats", start_date, end_date)

    def get_limit_list(self, symbol, start_date=None, end_date=None):
        return self._try_sources("trading_events", "get_limit_list", symbol, start_date, end_date)

    def get_block_deal(self, symbol, start_date=None, end_date=None):
        return self._try_sources("trading_events", "get_block_deal", symbol, start_date, end_date)

    def get_block_deal_summary(self, date):
        return self._try_sources("trading_events", "get_block_deal_summary", date)

    def get_equity_pledge(self, symbol, start_date=None, end_date=None):
        return self._try_sources("auxiliary", "get_equity_pledge", symbol, start_date, end_date)

    def get_restricted_release(self, start_date=None, end_date=None):
        return self._try_sources("auxiliary", "get_restricted_release", start_date, end_date)

    def get_goodwill_data(self, symbol, start_date=None, end_date=None):
        return self._try_sources("financials", "get_goodwill_data", symbol, start_date, end_date)

    def get_repurchase_data(self, symbol, start_date=None, end_date=None):
        return self._try_sources("auxiliary", "get_repurchase_data", symbol, start_date, end_date)

    def get_performance_forecast(self, symbol, start_date=None, end_date=None):
        return self._try_sources("financials", "get_performance_forecast", symbol, start_date, end_date)

    def get_performance_express(self, symbol, start_date=None, end_date=None):
        return self._try_sources("financials", "get_performance_express", symbol, start_date, end_date)

    def get_institutional_research(self, symbol, start_date=None, end_date=None):
        return self._try_sources("auxiliary", "get_institutional_research", symbol, start_date, end_date)

    def get_concept_list(self):
        return self._try_sources("industry", "get_concept_list")

    def get_concept_constituents(self, concept_code):
        return self._try_sources("industry", "get_concept_constituents", concept_code)

    def get_stock_industry(self, symbol):
        return self._try_sources("auxiliary", "get_stock_industry", symbol, _result_type=dict)

    def get_name_history(self, symbol):
        return pd.DataFrame()

    def get_st_stocks(self):
        return self._try_sources("auxiliary", "get_st_stocks", _result_type=list)

    def get_etf_list(self):
        return self._try_sources("funds", "get_etf_list")

    def get_etf_hist(self, symbol, start_date=None, end_date=None):
        return self._try_sources("funds", "get_etf_hist", symbol, start_date, end_date)

    def get_fund_nav(self, symbol, start_date=None, end_date=None):
        return self._try_sources("funds", "get_fund_nav", symbol, start_date, end_date)

    def get_convert_bond_list(self):
        return self._try_sources("funds", "get_convert_bond_list")

    def get_convert_bond_hist(self, symbol, start_date=None, end_date=None):
        return pd.DataFrame()

    def get_fund_portfolio(self, fund_code):
        return pd.DataFrame()

    def get_lof_list(self):
        return pd.DataFrame()

    def get_cpi_data(self, start_date=None, end_date=None):
        return self._try_sources("macro", "get_cpi_data", start_date, end_date)

    def get_ppi_data(self, start_date=None, end_date=None):
        return self._try_sources("macro", "get_ppi_data", start_date, end_date)

    def get_pmi_index(self, start_date=None, end_date=None):
        return self._try_sources("macro", "get_pmi_index", start_date, end_date)

    def get_m2_supply(self, start_date=None, end_date=None):
        return self._try_sources("macro", "get_m2_supply", start_date, end_date)

    def get_gdp(self, start_date=None, end_date=None):
        return self._try_sources("macro", "get_gdp", start_date, end_date)

    def get_gold_price(self, start_date=None, end_date=None):
        return self._try_sources("macro", "get_gold_price", start_date, end_date)

    def get_crude_oil(self, start_date=None, end_date=None):
        return self._try_sources("macro", "get_crude_oil", start_date, end_date)

    def get_shibor_rate(self, start_date=None, end_date=None):
        return self._try_sources("macro", "get_shibor_rate", start_date, end_date)

    def get_social_financing(self, start_date=None, end_date=None):
        return pd.DataFrame()

    def get_foreign_trade(self, start_date=None, end_date=None):
        return pd.DataFrame()

    def get_currency_exchange_rate(self, start_date=None, end_date=None):
        return self._try_sources("macro", "get_currency_exchange_rate", start_date, end_date)

    def get_macro_series(self, indicators, start_date=None, end_date=None):
        return self._try_sources("macro", "get_macro_series", indicators, start_date, end_date)

    def get_top_shareholders(self, symbol, start_date=None, end_date=None):
        return self._try_sources("auxiliary", "get_top_shareholders", symbol, start_date, end_date)

    def get_top10_float_shareholders(self, symbol, start_date=None, end_date=None):
        return self._try_sources("auxiliary", "get_top10_float_shareholders", symbol, start_date, end_date)

    def get_institution_holdings(self, symbol, start_date=None, end_date=None):
        return pd.DataFrame()

    def get_shareholder_changes(self, symbol, start_date=None, end_date=None):
        return pd.DataFrame()


def init_auto_data_source() -> None:
    DataSourceContext.set_data_source(AutoDataSource())
