"""Platform — composable strategy component framework."""

from analysis_v2.ml.platform.adapters import ParquetAdapter, parquet_reader
from analysis_v2.ml.platform.alpha_lab import (
    APlusGradingComponent,
    GAMiningComponent,
    SafeEvalComponent,
    WalkForwardComponent,
)
from analysis_v2.ml.platform.bridge import PipelineBacktest, backtest
from analysis_v2.ml.platform.ml import LabelBuilder, MLPipeline, TrainScorePipeline
from analysis_v2.ml.platform.pipeline import (
    PipelineBuilder,
    PipelineBuildError,
    PipelineRunError,
    Step,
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
from analysis_v2.ml.platform.registry import ComponentRegistry, RegistryError, registry
from analysis_v2.ml.platform.scenarios import ScenarioError, ScenarioLoader, loader

__all__ = [
    "APlusGradingComponent",
    "GAMiningComponent",
    "SafeEvalComponent",
    "WalkForwardComponent",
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
    "PipelineBacktest",
    "PipelineBuildError",
    "PipelineBuilder",
    "PipelineRunError",
    "RegimeState",
    "RegistryError",
    "ScenarioError",
    "ScenarioLoader",
    "Side",
    "Step",
    "TargetPosition",
    "TrainScorePipeline",
    "backtest",
    "component",
    "loader",
    "parquet_reader",
    "registry",
]
