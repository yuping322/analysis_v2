"""
Core 模块 - 工具函数、类型定义、配置与接口重导出

包含:
- 集中式配置 (config)
- 接口与类型定义 (重导出自 data.abstract_data_source)
- 数据结构 (types)
- 工具函数 (safe_divide, validate_ohlcv, extract_ohlcv, normalize_date)
- 缓存管理 (cache)

注意: AbstractDataSource 和 DataSourceContext 定义在 data.abstract_data_source 中，
此处为方便调用而重导出。
"""

# 集中式配置
from . import config

# 接口与类型 (从 data.abstract_data_source 模块导入)
from ..data.abstract_data_source import (
    AbstractDataSource as DataSource,
    AbstractDataSource,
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
    # Engine types
    SignalResult,
    VoteSummary,
    TradingDecision,
    ScanResult,
    ResonanceResult,
    Position,
    PositionUpdate,
    VoteThresholds,
    PositionRule,
    # Real-time types
    TickEvent,
    BarEvent,
    QuoteEvent,
    # Enums
    EventType,
    # Integration types (formerly types_integration)
    BacktestResult,
    MiningResult,
    GenerationResult,
    CompilationResult,
    BacktestEngine,
    FactorMiner,
    FactorGenerator,
    FormulaCompiler,
    StrategyProtocol,
    DataSourceProtocol,
)

# 策略配置 + 管道
from .strategy_config import StrategyConfig
# Lazy import: ScanPipeline used only by timing_engine, not by factor computation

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

from .field_mapping import (
    DataSourceValidator,
    ValidationReport,
    DataSpec,
    CheckResult,
    apply_field_mapping,
    get_df_column_set,
    require_columns,
    get_missing_columns,
    get_optional_columns,
    resolve_volume_or_amount,
    validate_ohlcva_columns,
    standardize_ohlcva,
    STANDARD_COLUMNS,
    FIELD_UNITS,
    FIELD_TYPES,
)

__all__ = [
    # 配置模块
    "config",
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
    # field_mapping
    "DataSourceValidator",
    "ValidationReport",
    "DataSpec",
    "CheckResult",
    "apply_field_mapping",
    "get_df_column_set",
    "require_columns",
    "get_missing_columns",
    "get_optional_columns",
    "resolve_volume_or_amount",
    "validate_ohlcva_columns",
    "standardize_ohlcva",
    "STANDARD_COLUMNS",
    "FIELD_UNITS",
    "FIELD_TYPES",
    # integration types
    "BacktestResult",
    "MiningResult",
    "GenerationResult",
    "CompilationResult",
    "BacktestEngine",
    "FactorMiner",
    "FactorGenerator",
    "FormulaCompiler",
    "StrategyProtocol",
    "DataSourceProtocol",
]
