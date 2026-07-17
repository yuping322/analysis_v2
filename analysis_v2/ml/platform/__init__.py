"""
Lazy-loading hub for the platform module.

Lightweight sub-packages (adapters, protocols, registry, data, pipeline,
primitives, scenarios) are loaded eagerly. Heavy sub-packages
(evaluators, ml, bridge) are loaded on first access via __getattr__.

Sub-packages
------------
- primitives -- pure-function building blocks (ma, percentile, returns)
- evaluators -- ML backtest metrics and stability diagnostics
- data -- panel loading, stock pool resolution
- pipeline -- pipeline builder
- registry -- Component registry singleton
- protocols -- component interfaces (Component, Context, etc.)
- components -- concrete Component implementations
- ml -- ML pipeline components
- scenarios -- scenario loaders and demo components
- adapters -- data adapters (parquet, etc.)

GA-based factor mining, the alpha-lab pipeline, and champion registries were
retired 2026-07-17 (see docs/design/foundation_consolidation_plan_20260717.md).
Factor discovery now happens in the separate qsearch project; IC-level
walk-forward validation lives in
``analysis_v2.evaluation.statistics.robustness.walk_forward_ic``.
"""

from __future__ import annotations

import importlib
import sys
from typing import Any

# ---- Lightweight imports (eager) ------------------------------------------

from analysis_v2.ml.platform.adapters import ParquetAdapter, parquet_reader

from analysis_v2.ml.platform.data import (
    build_wide_panel,
    get_pool_symbols,
    list_available_factors,
    list_pools,
    load_factor_panel,
    multiindex_to_wide,
)

from analysis_v2.ml.platform.pipeline import (
    PipelineBuilder,
    PipelineBuildError,
    PipelineRunError,
    Step,
)

from analysis_v2.ml.platform.primitives import (
    cross_sectional_rank,
    ema,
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

from analysis_v2.ml.platform.scenarios import ScenarioError, ScenarioLoader, loader

# ---- Heavy sub-modules loaded lazily --------------------------------------

_LAZY_NAMES: dict[str, str] = {
    # evaluators
    "compute_all_metrics": "analysis_v2.ml.platform.evaluators",
    "compute_annualized_return": "analysis_v2.ml.platform.evaluators",
    "compute_ic_series": "analysis_v2.ml.platform.evaluators",
    "compute_ic_summary": "analysis_v2.ml.platform.evaluators",
    "compute_sharpe": "analysis_v2.ml.platform.evaluators",
    "compute_stability_score": "analysis_v2.ml.platform.evaluators",
    "rolling_metrics": "analysis_v2.ml.platform.evaluators",
    # ml
    "LabelBuilder": "analysis_v2.ml.platform.ml",
    "MLPipeline": "analysis_v2.ml.platform.ml",
    "TrainScorePipeline": "analysis_v2.ml.platform.ml",
    # bridge
    "PipelineBacktest": "analysis_v2.ml.platform.bridge",
}


def __getattr__(name: str) -> Any:
    """Lazy-load heavy sub-module attributes on first access.

    After first access the attribute is cached on the module's __dict__
    so subsequent lookups bypass __getattr__ entirely.
    """
    if name == "backtest":
        from analysis_v2.ml.platform.bridge import PipelineBacktest as _PPBT
        bt = _PPBT()
        setattr(sys.modules[__name__], "backtest", bt)
        return bt
    if name in _LAZY_NAMES:
        mod = importlib.import_module(_LAZY_NAMES[name])
        if hasattr(mod, name):
            attr = getattr(mod, name)
            setattr(sys.modules[__name__], name, attr)
            return attr
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Custom dir() that includes lazy-loaded names."""
    return sorted(set(__all__ + list(_LAZY_NAMES.keys()) + ["backtest"]))


__all__ = [
    "CalendarProtocol",
    "Component",
    "ComponentBase",
    "ComponentMeta",
    "ComponentRegistry",
    "Context",
    "FieldSpec",
    "LabelBuilder",
    "Lifecycle",
    "MLPipeline",
    "Order",
    "OrderType",
    "PanelMeta",
    "ParquetAdapter",
    "PipelineBuildError",
    "PipelineBuilder",
    "PipelineBacktest",
    "PipelineRunError",
    "RegimeState",
    "RegistryError",
    "ScenarioError",
    "ScenarioLoader",
    "Side",
    "Step",
    "TargetPosition",
    "TrainScorePipeline",
    "build_wide_panel",
    "component",
    "compute_all_metrics",
    "compute_annualized_return",
    "compute_ic_series",
    "compute_ic_summary",
    "compute_sharpe",
    "compute_stability_score",
    "cross_sectional_rank",
    "ema",
    "get_pool_symbols",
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
    "rolling_metrics",
    "rolling_min",
    "rolling_rank",
    "rolling_std",
    "rolling_sum",
    "rolling_volatility",
    "rolling_zscore",
    "sma",
    "wma",
]
