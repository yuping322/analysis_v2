"""Component protocol — re-export shim.

The canonical definitions moved to ``analysis_v2.core.component`` (Layer 0)
so that any layer (strategies, backtesting, platform) may implement the
Component interface without depending on ml.platform.
"""

from __future__ import annotations

from analysis_v2.core.component import (
    Component,
    ComponentBase,
    ComponentMeta,
    FieldSpec,
    Lifecycle,
    _validate_meta,  # noqa: F401  (re-exported for existing tests/callers)
    component,
)

__all__ = [
    "Component",
    "ComponentBase",
    "ComponentMeta",
    "FieldSpec",
    "Lifecycle",
    "component",
]
