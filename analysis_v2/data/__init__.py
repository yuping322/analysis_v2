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

# JoinQuant 适配器（如果 jqdatasdk/jqdata 可用）
try:
    from .joinquant_adapter import JoinQuantDataSource
except ImportError:
    JoinQuantDataSource = None  # type: ignore

# JoinQuant CLI 适配器（通过 JS CLI 调用 Notebook）
try:
    from .joinquant_cli_adapter import JoinQuantCLIAdapter
except ImportError:
    JoinQuantCLIAdapter = None  # type: ignore

# BigQuant 适配器（通过 CLI）
try:
    from .bigquant_data_adapter import BigQuantDataSource
except ImportError:
    BigQuantDataSource = None  # type: ignore

# 理杏仁适配器（如果存在）
try:
    from .lixinger_adapter import LixingerDataSource
except ImportError:
    LixingerDataSource = None  # type: ignore

# THSQuant 适配器
try:
    from .thsquant_adapter import THSQuantDataSource
except ImportError:
    THSQuantDataSource = None  # type: ignore

# RiceQuant 适配器（通过 JS CLI 调用 Notebook）
from .ricequant_adapter import RiceQuantDataSource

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
elif DEFAULT_DATA_SOURCE == "joinquant" and JoinQuantDataSource is not None:
    DataSourceContext.set_data_source(JoinQuantDataSource())
elif DEFAULT_DATA_SOURCE == "joinquant_cli" and JoinQuantCLIAdapter is not None:
    DataSourceContext.set_data_source(JoinQuantCLIAdapter())
elif DEFAULT_DATA_SOURCE == "ricequant":
    DataSourceContext.set_data_source(RiceQuantDataSource())
elif DEFAULT_DATA_SOURCE == "bigquant" and BigQuantDataSource is not None:
    DataSourceContext.set_data_source(BigQuantDataSource())
elif DEFAULT_DATA_SOURCE == "thsquant" and THSQuantDataSource is not None:
    DataSourceContext.set_data_source(THSQuantDataSource())
elif DEFAULT_DATA_SOURCE == "auto":
    from .router import AutoDataSource
    DataSourceContext.set_data_source(AutoDataSource())

# 暴露的便捷 API 方法（懒加载绑定到当前数据源）
_API_METHODS = [
    "get_stock_daily", "get_stock_minute", "get_call_auction",
    "get_valuation", "get_index_valuation",
    "get_financial", "get_finance_indicators", "get_dividend",
    "get_index_daily", "get_index_components", "get_industry_daily",
    "get_industry_list", "get_industry_classification",
    "get_bond_yield", "get_market_spot", "get_money_flow",
    "get_north_money", "get_north_money_holdings", "get_analyst_forecast",
    "get_trading_calendar", "get_stock_info", "get_ah_premium",
    "get_margin_trading", "get_limit_list", "get_shareholder_data",
    "get_macro_indicator",
    "get_dragon_tiger_list", "get_dragon_tiger_summary",
    "get_limit_up_pool", "get_limit_down_pool", "get_limit_stats",
    "get_block_deal", "get_block_deal_summary",
    "get_equity_pledge", "get_restricted_release", "get_goodwill_data",
    "get_repurchase_data", "get_performance_forecast", "get_performance_express",
    "get_institutional_research",
    "get_concept_list", "get_concept_constituents", "get_stock_industry",
    "get_name_history", "get_st_stocks",
    "get_etf_list", "get_etf_hist", "get_fund_nav",
    "get_convert_bond_list", "get_convert_bond_hist", "get_fund_portfolio",
    "get_lof_list",
    "get_cpi_data", "get_ppi_data", "get_pmi_index", "get_m2_supply",
    "get_gdp", "get_gold_price", "get_crude_oil", "get_shibor_rate",
    "get_social_financing", "get_foreign_trade", "get_currency_exchange_rate",
    "get_macro_series",
    "get_top_shareholders", "get_top10_float_shareholders",
    "get_institution_holdings", "get_shareholder_changes",
]


def __getattr__(name: str):
    """Lazy binding: route API calls to current data source."""
    if name in _API_METHODS:
        ds = DataSourceContext.get_data_source()
        if hasattr(ds, name):
            return getattr(ds, name)
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")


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
    "JoinQuantDataSource",
    "JoinQuantCLIAdapter",
    "RiceQuantDataSource",
    "BigQuantDataSource",
] + _API_METHODS