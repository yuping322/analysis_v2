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
    from analysis_v2 import get_stock_daily
    df = get_stock_daily("000001.SZ", count=100)

    # 计算指标
    from analysis_v2 import ma, rsi, macd
    ma5 = ma(df["close"], 5)

    # 因子计算（选股）
    from analysis_v2 import FactorAPI
    api = FactorAPI()
    result = api.query().securities("000001.SZ").factors("pe_ratio", "rsi_14").run()

    # 信号检测（择时）
    from analysis_v2 import SignalDetector
    detector = SignalDetector()
    signals = detector.detect("ma_cross", "000001.SZ")

    # 风控指标
    from analysis_v2 import compute_volatility, compute_drawdown, kelly_criterion
    vol = compute_volatility("000001.SZ")
"""

# 数据源初始化
from .data.jk2bt_data_adapter import init_data_source

# 便捷数据获取
from .data.fetcher import (
    get_stock_daily,
    get_stock_daily_batch,
    get_valuation,
    get_index_valuation,
    get_financial,
    get_finance_indicators,
    get_index_daily,
    get_index_components,
    get_market_spot,
    get_trading_calendar,
    get_stock_info,
    get_money_flow,
    get_north_money,
    get_margin_trading,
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
    macd,
    boll,
    rsi,
    kdj,
    atr,
    volatility,
    obv,
    mfi,
    cross_up,
    cross_down,
    bias,
    roc,
    momentum,
    adx,
)

# 因子计算（选股）
from .factors import FactorAPI

# 信号检测（择时）
from .signals import SignalDetector

# 风控指标
from .risk import (
    compute_volatility,
    compute_drawdown,
    kelly_criterion,
)

__version__ = "2.0.0"

__all__ = [
    # 初始化
    "init_data_source",
    # 数据获取
    "get_stock_daily",
    "get_stock_daily_batch",
    "get_valuation",
    "get_index_valuation",
    "get_financial",
    "get_finance_indicators",
    "get_index_daily",
    "get_index_components",
    "get_market_spot",
    "get_trading_calendar",
    "get_stock_info",
    "get_money_flow",
    "get_north_money",
    "get_margin_trading",
    "get_ohlcv",
    "get_ohlcv_batch",
    # 指标模块
    "indicators",
    # 常用指标
    "ma",
    "ema",
    "macd",
    "boll",
    "rsi",
    "kdj",
    "atr",
    "volatility",
    "obv",
    "mfi",
    "cross_up",
    "cross_down",
    "bias",
    "roc",
    "momentum",
    "adx",
    # 因子计算
    "FactorAPI",
    # 信号检测
    "SignalDetector",
    # 风控指标
    "compute_volatility",
    "compute_drawdown",
    "kelly_criterion",
]
