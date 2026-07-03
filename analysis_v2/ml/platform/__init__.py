"""Platform — composable strategy component framework.

Sub-packages
------------
- ``primitives`` — pure-function building blocks (ma, percentile, returns, expression)
- ``evaluators`` — factor grading, evaluation, backtesting (absorbed from alpha_lab)
- ``mining`` — GA-based factor mining (absorbed from alpha_lab)
- ``data`` — panel loading, stock pool resolution (absorbed from alpha_lab)
- ``pipeline`` — pipeline builder and alpha_lab runner
- ``reporting`` — report generation (absorbed from alpha_lab)
- ``registry`` — domain-specific registries (absorbed from alpha_lab)
- ``protocols`` — component interfaces (Component, Context, etc.)
- ``components`` — concrete Component implementations
- ``ml`` — ML pipeline components
- ``scenarios`` — scenario loaders and demo components
- ``adapters`` — data adapters (parquet, etc.)
"""

from __future__ import annotations

from analysis_v2.ml.platform.adapters import ParquetAdapter, parquet_reader
from analysis_v2.ml.platform.data import (
    build_wide_panel,
    get_pool_symbols,
    list_available_factors,
    list_pools,
    load_factor_panel,
    multiindex_to_wide,
)
from analysis_v2.ml.platform.evaluators import (
    APlusCriteria,
    APlusScore,
    A_PLUS_THRESHOLD,
    AlphaLabConfig,
    AntiOverfitSummary,
    BacktestSummary,
    FactorEvalResult,
    PeriodICStats,
    PoolScore,
    WalkForwardSummary,
    compute_period_stats,
    evaluate_factor,
    evaluate_pools,
    get_grade,
    grade_a_plus,
    run_backtest,
    run_anti_overfit,
    walk_forward_eval,
)
from analysis_v2.ml.platform.mining import (
    GARunResult,
    MultiPeriodGAResult,
    _prepare_mining_panel,
    run_ga,
    run_multi_period_ga,
)
from analysis_v2.ml.platform.ml import LabelBuilder, MLPipeline, TrainScorePipeline
from analysis_v2.ml.platform.pipeline import (
    PipelineBuilder,
    PipelineBuildError,
    PipelineRunError,
    Step,
)
from analysis_v2.ml.platform.primitives import (
    count_expression_complexity,
    cross_sectional_rank,
    ema,
    expr_depth,
    is_simple_expression,
    log_return,
    pct_change,
    rolling_max,
    rolling_mean,
    rolling_min,
    rolling_rank,
    rolling_std,
    rolling_sum,
    rolling_volatility,
    rolling_zscore,
    safe_eval_factor,
    safe_eval_series,
    safe_eval_wide,
    sma,
    wma,
)
from analysis_v2.ml.platform.protocols import (
    CalendarProtocol,
    Component,
    ComponentBase,
    ComponentMeta,
    Context,
    FieldSpec,
    Lifecycle,
    Order,
    OrderType,
    PanelMeta,
    RegimeState,
    Side,
    TargetPosition,
    component,
)
from analysis_v2.ml.platform.registry import (
    ComponentRegistry,
    RegistryError,
    registry,
)
from analysis_v2.ml.platform.registry.a_plus_registry import (
    ALChampionRegistry,
    APlusChampionFactor,
)
from analysis_v2.ml.platform.reporting import (
    generate_alpha_lab_report,
)
from analysis_v2.ml.platform.scenarios import ScenarioError, ScenarioLoader, loader
from analysis_v2.ml.platform.bridge import PipelineBacktest

#: Singleton backtest instance, usable as ``from analysis_v2.ml.platform import backtest``.
backtest: PipelineBacktest = PipelineBacktest()


__all__ = [
    "ALChampionRegistry",
    "APlusChampionFactor",
    "APlusCriteria",
    "APlusScore",
    "A_PLUS_THRESHOLD",
    "AlphaLabConfig",
    "AntiOverfitSummary",
    "BacktestSummary",
    "CalendarProtocol",
    "Component",
    "ComponentBase",
    "ComponentMeta",
    "ComponentRegistry",
    "Context",
    "FactorEvalResult",
    "FieldSpec",
    "GARunResult",
    "LabelBuilder",
    "Lifecycle",
    "MLPipeline",
    "MultiPeriodGAResult",
    "Order",
    "OrderType",
    "PanelMeta",
    "ParquetAdapter",
    "PeriodICStats",
    "PipelineBuildError",
    "PipelineBuilder",
    "PipelineBacktest",
    "PipelineRunError",
    "PoolScore",
    "RegimeState",
    "RegistryError",
    "ScenarioError",
    "ScenarioLoader",
    "Side",
    "Step",
    "TargetPosition",
    "TrainScorePipeline",
    "WalkForwardSummary",
    "_prepare_mining_panel",
    "build_wide_panel",
    "component",
    "compute_period_stats",
    "count_expression_complexity",
    "cross_sectional_rank",
    "ema",
    "evaluate_factor",
    "evaluate_pools",
    "expr_depth",
    "generate_alpha_lab_report",
    "get_grade",
    "get_pool_symbols",
    "grade_a_plus",
    "is_simple_expression",
    "list_available_factors",
    "list_pools",
    "load_factor_panel",
    "log_return",
    "loader",
    "multiindex_to_wide",
    "parquet_reader",
    "pct_change",
    "registry",
    "rolling_max",
    "rolling_mean",
    "rolling_min",
    "rolling_rank",
    "rolling_std",
    "rolling_sum",
    "rolling_volatility",
    "rolling_zscore",
    "run_backtest",
    "run_anti_overfit",
    "run_ga",
    "run_multi_period_ga",
    "safe_eval_factor",
    "safe_eval_series",
    "safe_eval_wide",
    "sma",
    "walk_forward_eval",
    "wma",
]
