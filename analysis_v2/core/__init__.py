"""
Core 模块 - 无外部依赖的纯计算逻辑

包含:
- 数据源抽象接口 (DataSource, DataSourceContext)
- 类型定义 (FinancialTable, ReportPeriod, AdjustType, MinuteFreq, IndustryLevel)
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
    # 工具函数
    "safe_divide",
    "validate_ohlcv",
    "extract_ohlcv",
    "normalize_date",
    "ensure_dataframe",
    "rolling_window",
    "compute_returns",
]
