"""
Core 模块 - 无外部依赖的纯计算逻辑

包含:
- 数据源抽象接口 (DataSource, DataSourceContext)
- 类型定义 (FinancialTable, ReportPeriod, AdjustType, MinuteFreq, IndustryLevel)
- 技术指标计算 (ma, ema, macd, rsi, kdj, boll, atr, obv, etc.)
- 工具函数 (safe_divide, validate_ohlcv, extract_ohlcv, normalize_date)
"""

# 接口与类型
from .interface import (
    AbstractDataSource as DataSource,
    DataSourceContext,
    FinancialTable,
    ReportPeriod,
    AdjustType,
    MinuteFreq,
    IndustryLevel,
)

# 数据结构
from .types import (
    OHLCV,
    IndicatorResult,
    Signal,
    FactorValue,
    VolatilityResult,
    DrawdownResult,
)

# 技术指标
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
from .utils import (
    safe_divide,
    validate_ohlcv,
    extract_ohlcv,
    normalize_date,
    ensure_dataframe,
    rolling_window,
    compute_returns,
)

__all__ = [
    # 接口
    "DataSource",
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
    # 移动平均
    "ma",
    "ema",
    "sma",
    "wma",
    # 趋势
    "macd",
    "boll",
    "sar",
    # 动量
    "rsi",
    "kdj",
    "wr",
    "cci",
    # 波动率
    "atr",
    "volatility",
    # 成交量
    "obv",
    "vwma",
    "mfi",
    # 形态/信号
    "cross_up",
    "cross_down",
    "highest",
    "lowest",
    "hhv",
    "llv",
    # 其他指标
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
