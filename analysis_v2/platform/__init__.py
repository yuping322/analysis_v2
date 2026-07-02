"""Platform — composable strategy component framework."""

from analysis_v2.platform.adapters import ParquetAdapter, parquet_reader
from analysis_v2.platform.pipeline import (
    PipelineBuilder,
    PipelineBuildError,
    PipelineRunError,
    Step,
)
from analysis_v2.platform.protocols import (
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
from analysis_v2.platform.registry import ComponentRegistry, RegistryError, registry

__all__ = [
    "CalendarProtocol",
    "Component",
    "ComponentBase",
    "ComponentMeta",
    "ComponentRegistry",
    "Context",
    "FieldSpec",
    "Lifecycle",
    "Order",
    "OrderType",
    "PanelMeta",
    "ParquetAdapter",
    "PipelineBuildError",
    "PipelineBuilder",
    "PipelineRunError",
    "RegimeState",
    "RegistryError",
    "Side",
    "Step",
    "TargetPosition",
    "component",
    "parquet_reader",
    "registry",
]
