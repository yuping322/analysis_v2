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

# 数据源适配器（AKShare）
from .akshare_adapter import AKShareDataSource

# 数据源适配器（理杏仁）
from .lixinger_adapter import LixingerDataSource

# 自动初始化数据源
from ..core.config import DEFAULT_DATA_SOURCE

if DEFAULT_DATA_SOURCE == "akshare":
    DataSourceContext.set_data_source(AKShareDataSource())
elif DEFAULT_DATA_SOURCE == "lixinger":
    DataSourceContext.set_data_source(LixingerDataSource())
elif DEFAULT_DATA_SOURCE == "jk2bt":
    from .jk2bt_data_adapter import Jk2btDataAdapter
    DataSourceContext.set_data_source(Jk2btDataAdapter())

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
    # 别名
    get_ohlcv,
    get_ohlcv_batch,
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
    "LixingerDataSource",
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
    # 别名
    "get_ohlcv",
    "get_ohlcv_batch",
]
