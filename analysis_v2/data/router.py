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

# 数据类型 → 数据源优先级（粗粒度，作为方法级配置的回退）
# 测试结果 (2026-04-28):
# - lixinger: 支持率最高(36%)，财务/ETF/LOF/龙虎榜数据较好
# - eastmoney: 支持率30%，财务数据字段最全面(97列)
# - akshare: 支持率31%，ST股票数据好(195行)
# - tushare: 支持率31%，分红数据较好(51行)
# - efinance: 支持率最低(9%)，仅行情/现货市场数据可用
# - baostock: 连接不稳定，暂不使用
_DEFAULT_PRIORITY = {
    "daily_ohlcv": ["tickflow", "eastmoney", "akshare", "lixinger", "efinance"],
    "valuation": ["lixinger", "akshare", "tushare"],
    "financials": ["tickflow", "akshare", "lixinger", "tushare"],
    "macro": ["lixinger", "akshare"],
    "trading_events": ["eastmoney", "akshare"],
    "funds": ["eastmoney"],
    "northbound": ["lixinger", "akshare"],
    "industry": ["akshare", "eastmoney", "lixinger"],
    "auxiliary": ["eastmoney", "akshare", "lixinger", "tushare"],
}

# 方法级别 → 数据源优先级（细粒度，覆盖 _DEFAULT_PRIORITY）
# 基于各 adapter 的实际实现（REAL/STUB）动态配置
_METHOD_PRIORITY = {
    # === OHLCV ===
    "get_stock_daily": ["tushare", "lixinger", "eastmoney", "akshare", "efinance"],  # 均可用(10行)
    "get_stock_daily_batch": ["tushare", "lixinger", "eastmoney", "akshare", "efinance"],  # 均可用(10行)
    "get_stock_minute": ["eastmoney"],  # 仅 eastmoney 有数据(1970行)
    "get_index_daily": ["eastmoney", "efinance", "lixinger", "akshare"],  # eastmoney/efinance/lixinger 有数据

    # === 估值 ===
    "get_valuation": ["lixinger", "akshare", "tushare"],
    "get_valuation_batch": ["lixinger", "akshare", "tushare"],
    "get_index_valuation": ["lixinger", "eastmoney", "akshare"],

    # === 财务 ===
    "get_financial": ["tickflow", "akshare", "tushare", "lixinger"],
    "get_finance_indicators": ["tickflow", "lixinger", "akshare", "tushare"],
    "get_dividend": ["lixinger", "akshare", "tushare"],

    # === 北向资金 ===
    "get_north_money": ["lixinger", "akshare"],  # eastmoney 是 STUB
    "get_north_money_holdings": ["akshare", "tushare"],  # lixinger/eastmoney 是 STUB
    "get_money_flow": ["eastmoney", "akshare"],

    # === 宏观 ===
    "get_bond_yield": [],  # 全部 ERR
    "get_macro_indicator": [],  # 全部 ERR
    "get_cpi_data": [],  # 全部 ERR
    "get_ppi_data": [],  # 全部 ERR
    "get_pmi_index": [],  # 全部 ERR
    "get_m2_supply": [],  # 全部 ERR
    "get_gdp": [],  # 全部 ERR
    "get_gold_price": [],  # 全部 ERR
    "get_crude_oil": [],  # 全部 ERR
    "get_shibor_rate": [],  # 全部 ERR
    "get_currency_exchange_rate": [],  # 全部 ERR
    "get_macro_series": [],  # 全部 ERR
    "get_social_financing": [],  # 全部 ERR
    "get_foreign_trade": [],  # 全部 ERR

    # === 辅助 ===
    "get_stock_info": ["lixinger"],  # 仅 lixinger 有实现(返回0行)
    "get_trading_calendar": [],  # 全部 ERR
    "get_ah_premium": [],  # 全部 ERR
    "get_margin_trading": [],  # 全部 ERR
    "get_index_components": ["eastmoney", "akshare", "lixinger"],  # 三者均可
    "get_shareholder_data": [],  # 全部 ERR
    "get_market_spot": ["efinance"],  # 仅 efinance 正常，其他 SLOW/ERR

    # === 行业 ===
    "get_industry_daily": [],  # 全部 ERR
    "get_industry_list": ["eastmoney", "akshare"],  # lixinger 返回0行
    "get_industry_classification": ["eastmoney", "akshare", "lixinger"],  # 三者均可

    # === 交易事件 ===
    "get_dragon_tiger_list": ["eastmoney", "lixinger", "akshare"],  # eastmoney(72r), lixinger(560r), akshare(0r)
    "get_dragon_tiger_summary": [],  # 全部 ERR
    "get_limit_up_pool": ["eastmoney", "akshare", "lixinger"],  # 均返回0行但有实现
    "get_limit_down_pool": ["eastmoney", "akshare", "lixinger"],  # 均返回0行但有实现
    "get_limit_stats": [],  # 全部 ERR
    "get_limit_list": [],  # 全部 ERR
    "get_block_deal": [],  # 全部 ERR
    "get_block_deal_summary": ["lixinger", "eastmoney", "akshare"],  # lixinger(103r), eastmoney(4544r), akshare(4544r)

    # === 公司事件 ===
    "get_equity_pledge": [],  # 全部 ERR
    "get_restricted_release": [],  # 全部 ERR
    "get_goodwill_data": [],  # 全部 ERR
    "get_repurchase_data": [],  # 全部 ERR
    "get_performance_forecast": [],  # 全部 ERR
    "get_performance_express": [],  # 全部 ERR
    "get_institutional_research": [],  # 全部 ERR

    # === 板块与概念 ===
    "get_concept_list": ["akshare", "eastmoney"],  # lixinger 返回0行
    "get_concept_constituents": ["akshare", "eastmoney"],  # lixinger 返回0行
    "get_stock_industry": ["lixinger"],  # 仅 lixinger 有实现(12行)
    "get_name_history": ["eastmoney", "akshare", "lixinger"],  # 均返回0行但有实现
    "get_st_stocks": ["akshare"],  # akshare(195r), eastmoney SLOW, 其他0行

    # === 基金与可转债 ===
    "get_etf_list": ["lixinger", "akshare", "eastmoney"],  # lixinger(500r), akshare/eastmoney(382r)
    "get_etf_hist": [],  # 全部 ERR
    "get_fund_nav": [],  # 全部 ERR
    "get_convert_bond_list": ["eastmoney", "akshare"],  # lixinger 返回0行
    "get_convert_bond_hist": [],  # 全部 ERR
    "get_fund_portfolio": ["eastmoney", "akshare"],  # lixinger 返回0行
    "get_lof_list": ["lixinger", "akshare", "eastmoney"],  # lixinger(500r), akshare/eastmoney(390r)

    # === 股东深度 ===
    "get_top_shareholders": [],  # 全部 ERR
    "get_top10_float_shareholders": [],  # 全部 ERR
    "get_institution_holdings": [],  # 全部 ERR
    "get_shareholder_changes": [],  # 全部 ERR

    # === 分析师预测 ===
    "get_analyst_forecast": [],  # 全部 ERR

    # === 估值 ===
    "get_valuation": [],  # 全部 ERR
    "get_valuation_batch": [],  # 全部 ERR
    "get_index_valuation": [],  # 全部 ERR

    # === 财务 ===
    "get_financial": ["eastmoney", "akshare", "lixinger"],  # eastmoney(122r), akshare(121r), lixinger(1r)
    "get_finance_indicators": [],  # 全部 ERR
    "get_dividend": ["eastmoney", "lixinger", "tushare"],  # eastmoney(28r), lixinger(20r), tushare(51r)

    # === 北向资金 ===
    "get_north_money": [],  # 全部 ERR
    "get_north_money_holdings": [],  # 全部 ERR
    "get_money_flow": [],  # 全部 ERR

    # === 集合竞价 ===
    "get_call_auction": ["eastmoney", "akshare", "lixinger"],  # 均返回0行但有实现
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
                elif source_name == "lixinger":
                    from .lixinger_adapter import LixingerDataSource
                    self._sources[source_name] = LixingerDataSource()
                elif source_name == "tickflow":
                    from .tickflow_adapter import TickFlowDataSource
                    self._sources[source_name] = TickFlowDataSource()
            except Exception as e:
                logger.debug(f"Failed to initialize {source_name}: {e}")

    def _get_sources_for_method(self, method_name: str, data_type: str):
        """获取某个方法的源优先级列表。优先方法级，回退数据类型级。"""
        if method_name in _METHOD_PRIORITY:
            return _METHOD_PRIORITY[method_name]
        return self._priority.get(data_type, ["akshare"])

    def _try_sources(self, data_type: str, func_name: str, *args, **kwargs):
        """按优先级尝试数据源，优先方法级配置，回退数据类型级配置"""
        sources = self._get_sources_for_method(func_name, data_type)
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
                    if isinstance(result, dict):
                        if len(result) == 0:
                            continue
                        if all(isinstance(v, pd.DataFrame) and v.empty for v in result.values()):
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
