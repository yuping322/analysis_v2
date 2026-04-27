"""
Data 模块 - 数据适配层与便捷获取函数

数据源在导入时自动初始化，可通过 core.config.DEFAULT_DATA_SOURCE 配置。

使用方式:
    from analysis_v2.data import get_stock_daily, get_valuation
    df = get_stock_daily("000001.SZ", count=100)
"""

# 抽象数据源接口
from .abstract_data_source import (
    AbstractDataSource,
    FinancialTable,
    ReportPeriod,
    AdjustType,
    MinuteFreq,
    IndustryLevel,
)

# DataSourceContext 已从 abstract_data_source 导入
from .abstract_data_source import DataSourceContext

# 数据源适配器
from .akshare_adapter import AKShareDataSource
from .eastmoney_adapter import EastMoneyDataSource
from .baostock_adapter import BaoStockDataSource
from .tushare_adapter import TushareDataSource
from .efinance_adapter import EFinanceDataSource

# 理杏仁适配器（如果存在）
try:
    from .lixinger_adapter import LixingerDataSource
except ImportError:
    LixingerDataSource = None  # type: ignore

# 自动初始化数据源
from ..core.config import DEFAULT_DATA_SOURCE

if DEFAULT_DATA_SOURCE == "akshare":
    DataSourceContext.set_data_source(AKShareDataSource())
elif DEFAULT_DATA_SOURCE == "eastmoney":
    DataSourceContext.set_data_source(EastMoneyDataSource())
elif DEFAULT_DATA_SOURCE == "baostock":
    DataSourceContext.set_data_source(BaoStockDataSource())
elif DEFAULT_DATA_SOURCE == "tushare":
    DataSourceContext.set_data_source(TushareDataSource())
elif DEFAULT_DATA_SOURCE == "efinance":
    DataSourceContext.set_data_source(EFinanceDataSource())
elif DEFAULT_DATA_SOURCE == "lixinger" and LixingerDataSource is not None:
    DataSourceContext.set_data_source(LixingerDataSource())
elif DEFAULT_DATA_SOURCE == "jk2bt":
    from .jk2bt_data_adapter import Jk2btDataAdapter
    DataSourceContext.set_data_source(Jk2btDataAdapter())
elif DEFAULT_DATA_SOURCE == "auto":
    from .router import AutoDataSource
    DataSourceContext.set_data_source(AutoDataSource())

# 便捷数据获取函数
from .fetcher import (
    # 行情数据
    get_stock_daily,
    get_stock_daily_batch,
    get_stock_minute,
    get_call_auction,
    # 估值数据
    get_valuation,
    get_index_valuation,
    # 财务数据
    get_financial,
    get_finance_indicators,
    get_dividend,
    # 指数与行业
    get_index_daily,
    get_index_components,
    get_industry_daily,
    get_industry_list,
    get_industry_classification,
    # 宏观与情绪
    get_bond_yield,
    get_market_spot,
    get_money_flow,
    get_north_money,
    get_north_money_holdings,
    get_analyst_forecast,
    # 辅助数据
    get_trading_calendar,
    get_stock_info,
    get_ah_premium,
    get_margin_trading,
    get_limit_list,
    get_shareholder_data,
    get_macro_indicator,
    # 别名
    get_ohlcv,
    get_ohlcv_batch,
    # 交易事件
    get_dragon_tiger_list,
    get_dragon_tiger_summary,
    get_limit_up_pool,
    get_limit_down_pool,
    get_limit_stats,
    get_block_deal,
    get_block_deal_summary,
    # 公司事件
    get_equity_pledge,
    get_restricted_release,
    get_goodwill_data,
    get_repurchase_data,
    get_performance_forecast,
    get_performance_express,
    get_institutional_research,
    # 板块与概念
    get_concept_list,
    get_concept_constituents,
    get_stock_industry,
    get_name_history,
    get_st_stocks,
    # 基金与可转债
    get_etf_list,
    get_etf_hist,
    get_fund_nav,
    get_convert_bond_list,
    get_convert_bond_hist,
    get_fund_portfolio,
    get_lof_list,
    # 宏观扩展
    get_cpi_data,
    get_ppi_data,
    get_pmi_index,
    get_m2_supply,
    get_gdp,
    get_gold_price,
    get_crude_oil,
    get_shibor_rate,
    get_social_financing,
    get_foreign_trade,
    get_currency_exchange_rate,
    get_macro_series,
    # 股东深度
    get_top_shareholders,
    get_top10_float_shareholders,
    get_institution_holdings,
    get_shareholder_changes,
)


__all__ = [
    # 抽象接口
    "AbstractDataSource",
    "DataSourceContext",
    "FinancialTable",
    "ReportPeriod",
    "AdjustType",
    "MinuteFreq",
    "IndustryLevel",
    # 适配器
    "AKShareDataSource",
    "EastMoneyDataSource",
    "BaoStockDataSource",
    "TushareDataSource",
    "EFinanceDataSource",
    # 行情数据
    "get_stock_daily",
    "get_stock_daily_batch",
    "get_stock_minute",
    "get_call_auction",
    # 估值数据
    "get_valuation",
    "get_index_valuation",
    # 财务数据
    "get_financial",
    "get_finance_indicators",
    "get_dividend",
    # 指数与行业
    "get_index_daily",
    "get_index_components",
    "get_industry_daily",
    "get_industry_list",
    "get_industry_classification",
    # 宏观与情绪
    "get_bond_yield",
    "get_market_spot",
    "get_money_flow",
    "get_north_money",
    "get_north_money_holdings",
    "get_analyst_forecast",
    # 辅助数据
    "get_trading_calendar",
    "get_stock_info",
    "get_ah_premium",
    "get_margin_trading",
    "get_limit_list",
    "get_shareholder_data",
    "get_macro_indicator",
    # 别名
    "get_ohlcv",
    "get_ohlcv_batch",
    # 交易事件
    "get_dragon_tiger_list",
    "get_dragon_tiger_summary",
    "get_limit_up_pool",
    "get_limit_down_pool",
    "get_limit_stats",
    "get_block_deal",
    "get_block_deal_summary",
    # 公司事件
    "get_equity_pledge",
    "get_restricted_release",
    "get_goodwill_data",
    "get_repurchase_data",
    "get_performance_forecast",
    "get_performance_express",
    "get_institutional_research",
    # 板块与概念
    "get_concept_list",
    "get_concept_constituents",
    "get_stock_industry",
    "get_name_history",
    "get_st_stocks",
    # 基金与可转债
    "get_etf_list",
    "get_etf_hist",
    "get_fund_nav",
    "get_convert_bond_list",
    "get_convert_bond_hist",
    "get_fund_portfolio",
    "get_lof_list",
    # 宏观扩展
    "get_cpi_data",
    "get_ppi_data",
    "get_pmi_index",
    "get_m2_supply",
    "get_gdp",
    "get_gold_price",
    "get_crude_oil",
    "get_shibor_rate",
    "get_social_financing",
    "get_foreign_trade",
    "get_currency_exchange_rate",
    "get_macro_series",
    # 股东深度
    "get_top_shareholders",
    "get_top10_float_shareholders",
    "get_institution_holdings",
    "get_shareholder_changes",
]
