"""
Core 模块 - 工具函数、类型定义、配置与接口重导出

包含:
- 集中式配置 (config)
- 接口与类型定义 (重导出自 data.abstract_data_source)
- 数据结构 (types)
- 工具函数 (safe_divide, validate_ohlcv, extract_ohlcv, normalize_date)
- 缓存管理 (cache)
- IC计算 (ic_core) — 统一的截面IC计算及统计函数（懒加载）

注意: AbstractDataSource 和 DataSourceContext 定义在 data.abstract_data_source 中，
此处为方便调用而重导出。
"""

from __future__ import annotations

import importlib as _importlib

# 集中式配置
from . import config, config_base, eval_config

# IC计算核心模块 — 懒加载（scipy.stats 导入慢，按需加载）
_LAZY_MODULES = {"ic_core"}

# AbstractDataSource/DataSourceContext 在 __getattr__ 中惰性重导出
# （避免 core/__init__.py 导入时触发循环导入）

# cache_manager 兼容别名
from .cache.manager import FactorCacheManager as CacheManager
from .factor_cache import FactorCache
from .field_mapping import (
    FIELD_TYPES,
    FIELD_UNITS,
    STANDARD_COLUMNS,
    apply_field_mapping,
    get_df_column_set,
    get_missing_columns,
    get_optional_columns,
    require_columns,
    resolve_volume_or_amount,
    standardize_ohlcva,
    validate_ohlcva_columns,
)

# 策略配置
from .strategy_config import StrategyConfig

# 数据结构
from .types import (
    # 类型别名（原在 data.abstract_data_source）
    AdjustType,
    FinancialTable,
    IndustryLevel,
    MinuteFreq,
    ReportPeriod,
    # 原 types 导出
    OHLCV,
    BacktestEngine,
    # Integration types (formerly types_integration)
    BacktestResult,
    BarEvent,
    CompilationResult,
    DataSourceProtocol,
    DrawdownResult,
    # Enums
    EventType,
    FactorGenerator,
    FactorMiner,
    FactorQualitySummary,
    FactorValue,
    FormulaCompiler,
    GenerationResult,
    IndicatorResult,
    MiningResult,
    MonitorProtocol,
    Position,
    PositionRule,
    PositionUpdate,
    QuoteEvent,
    ResonanceResult,
    ScanResult,
    SharedAnalysisConfig,
    Signal,
    # Engine types
    SignalResult,
    StrategyProtocol,
    # Real-time types
    TickEvent,
    TradingDecision,
    VolatilityResult,
    VoteSummary,
    VoteThresholds,
)

# 工具函数
from .utils import (
    compute_returns,
    ensure_dataframe,
    extract_ohlcv,
    normalize_date,
    rolling_window,
    safe_divide,
    validate_ohlcv,
)


def __getattr__(name):
    if name in _LAZY_MODULES:
        mod = _importlib.import_module(f".{name}", __package__)
        globals()[name] = mod
        return mod
    # 惰性重导出 AbstractDataSource / DataSourceContext
    if name in ("AbstractDataSource", "DataSource", "DataSourceContext"):
        from ..data.abstract_data_source import (
            AbstractDataSource as _ADS,
            DataSourceContext as _DSC,
        )
        if name == "DataSourceContext":
            globals()["DataSourceContext"] = _DSC
            return _DSC
        globals()["AbstractDataSource"] = _ADS
        globals()["DataSource"] = _ADS
        return _ADS
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    # 配置模块
    "config",
    "config_base",
    "eval_config",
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
    "apply_field_mapping",
    "get_df_column_set",
    "require_columns",
    "get_missing_columns",
    "get_optional_columns",
    "resolve_volume_or_amount",
    "validate_ohlcva_columns",
    "standardize_ohlcva",
    "STANDARD_COLUMNS",
    "FactorCache",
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
    "FactorQualitySummary",
    "FormulaCompiler",
    "MonitorProtocol",
    "SharedAnalysisConfig",
    "StrategyProtocol",
    "DataSourceProtocol",
]
