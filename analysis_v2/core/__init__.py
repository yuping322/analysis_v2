"""
Core 模块 - 工具函数、类型定义、配置

包含:
- 集中式配置 (config)
- 数据结构 (types)
- 工具函数 (safe_divide, validate_ohlcv, extract_ohlcv, normalize_date)
- 缓存管理 (cache)
- IC计算 (ic_core) — 统一的截面IC计算及统计函数（懒加载）

`DataSourceContext` 住在 `data/context.py`，调用方请直接
`from analysis_v2.data.context import DataSourceContext`（或包级
`from analysis_v2.data import DataSourceContext`）。

2026-08-15 从 `core/data_context.py` 搬回 data 层：P6-A3 当时把它迁进 core，
是为了让 `core/stock_pools.py` 不必绕道 `analysis_v2.data` 拉指数成份股，
代价是 core 多了 4 条对 data 的反向依赖（`build_production_view` /
`SessionDataSource` / `MootdxLiveSource`）。那 4 处延迟 import 是
`get_data_source()` 的**装配动作本身**，注册制换不掉；但把 DataSourceContext
连同 stock_pools 一起搬回 data 之后，装配动作原地不动就变成了包内调用，
core 彻底不再依赖 data。
旧栈 `AbstractDataSource` 已于 2026-08-13 随 abstract_data_source.py 删除，
数据源句柄的类型标注位见 `core/types.py::DataSourceLike`。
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
    # 原 types 导出
    OHLCV,
    # 类型别名（原在 data.abstract_data_source）
    AdjustType,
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
    FinancialTable,
    FormulaCompiler,
    GenerationResult,
    IndicatorResult,
    IndustryLevel,
    MiningResult,
    MinuteFreq,
    MonitorProtocol,
    Position,
    PositionRule,
    PositionUpdate,
    QuoteEvent,
    ReportPeriod,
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
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    # 配置模块
    "config",
    "config_base",
    "eval_config",
    # 接口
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
