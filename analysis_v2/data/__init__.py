"""
Data 模块 - 数据适配层与便捷获取函数

此模块是唯一依赖 jk2bt.data 的地方。
所有其他模块通过 DataSource 接口使用数据。

使用方式:
    from analysis_v2.data import init_data_source
    init_data_source()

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

# DataSourceContext 统一从 core.interface 导入
from analysis_v2.core.interface import DataSourceContext

# 数据源适配器
from .jk2bt_data_adapter import (
    Jk2btDataAdapter,
    init_data_source,
)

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
    # 辅助数据
    get_trading_calendar,
    get_stock_info,
    get_ah_premium,
    get_margin_trading,
    get_limit_list,
    # 别名 (向后兼容)
    get_ohlcv,
    get_ohlcv_batch,
)

def init_default_data_source():
    """初始化默认数据源（AKShare）"""
    try:
        from .akshare_adapter import init_akshare_data_source
        init_akshare_data_source()
    except ImportError:
        init_data_source()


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
    "Jk2btDataAdapter",
    "init_data_source",
    "init_default_data_source",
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
    # 辅助数据
    "get_trading_calendar",
    "get_stock_info",
    "get_ah_premium",
    "get_margin_trading",
    "get_limit_list",
    # 别名
    "get_ohlcv",
    "get_ohlcv_batch",
]
