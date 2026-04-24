"""
analysis_v2 - 独立的技术分析、因子计算、信号检测和风控模块

设计原则:
- 核心计算逻辑与数据获取解耦
- 通过 DataSource 接口抽象，支持数据源替换
- 纯函数易于测试

使用示例:
    # 初始化数据源
    from analysis_v2 import init_data_source
    init_data_source()

    # 获取数据
    from analysis_v2 import get_stock_daily, get_valuation
    df = get_stock_daily("000001.SZ", count=100)

    # 计算指标
    from analysis_v2 import indicators
    dif, dea, hist = indicators.macd(df["close"])

    # 或使用便捷函数
    from analysis_v2 import ma, rsi, macd
    ma5 = ma(df["close"], 5)
"""

# 核心接口
from .core.interface import (
    AbstractDataSource,
    DataSourceContext,
    FinancialTable,
    ReportPeriod,
    AdjustType,
    MinuteFreq,
    IndustryLevel,
)

# 数据结构
from .core.types import (
    OHLCV,
    IndicatorResult,
    Signal,
    FactorValue,
    VolatilityResult,
    DrawdownResult,
)

# 数据源初始化
from .data.jk2bt_data_adapter import init_data_source

# 便捷数据获取
from .data.fetcher import (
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

# 指标计算模块
from . import indicators

# 常用指标函数
from .indicators import (
    ma,
    ema,
    sma,
    wma,
    macd,
    boll,
    sar,
    rsi,
    kdj,
    wr,
    cci,
    atr,
    volatility,
    obv,
    vwma,
    mfi,
    cross_up,
    cross_down,
    highest,
    lowest,
    hhv,
    llv,
    bias,
    roc,
    momentum,
    adx,
    dmi,
)

# 工具函数
from .core import utils

from .core.utils import (
    safe_divide,
    validate_ohlcv,
    extract_ohlcv,
    normalize_date,
    ensure_dataframe,
    rolling_window,
    compute_returns,
)

__version__ = "2.0.0"

__all__ = [
    # 接口
    "AbstractDataSource",
    "DataSourceContext",
    "FinancialTable",
    "ReportPeriod",
    "AdjustType",
    "MinuteFreq",
    "IndustryLevel",
    # 数据结构
    "OHLCV",
    "IndicatorResult",
    "Signal",
    "FactorValue",
    "VolatilityResult",
    "DrawdownResult",
    # 初始化
    "init_data_source",
    # 数据获取 - 行情
    "get_stock_daily",
    "get_stock_daily_batch",
    "get_stock_minute",
    "get_call_auction",
    # 数据获取 - 估值
    "get_valuation",
    "get_index_valuation",
    # 数据获取 - 财务
    "get_financial",
    "get_finance_indicators",
    "get_dividend",
    # 数据获取 - 指数与行业
    "get_index_daily",
    "get_index_components",
    "get_industry_daily",
    "get_industry_list",
    "get_industry_classification",
    # 数据获取 - 宏观与情绪
    "get_bond_yield",
    "get_market_spot",
    "get_money_flow",
    "get_north_money",
    "get_north_money_holdings",
    # 数据获取 - 辅助
    "get_trading_calendar",
    "get_stock_info",
    "get_ah_premium",
    "get_margin_trading",
    "get_limit_list",
    # 别名
    "get_ohlcv",
    "get_ohlcv_batch",
    # 模块
    "indicators",
    "utils",
    # 常用指标
    "ma",
    "ema",
    "sma",
    "wma",
    "macd",
    "boll",
    "sar",
    "rsi",
    "kdj",
    "wr",
    "cci",
    "atr",
    "volatility",
    "obv",
    "vwma",
    "mfi",
    "cross_up",
    "cross_down",
    "highest",
    "lowest",
    "hhv",
    "llv",
    "bias",
    "roc",
    "momentum",
    "adx",
    "dmi",
    # 工具函数
    "safe_divide",
    "validate_ohlcv",
    "extract_ohlcv",
    "normalize_date",
    "ensure_dataframe",
    "rolling_window",
    "compute_returns",
]
