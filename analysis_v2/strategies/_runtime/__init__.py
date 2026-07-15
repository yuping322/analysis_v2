"""Strategy shell runtime — declarative strategy compilation and execution.

This package implements the declarative strategy shell proposed in
``docs/refactor/strategy_shell_upgrade_tech_spec.md`` (v2).

Layering (top-down):

    strategies/compiler.py  -> build_strategy(meta, providers) -> Strategy
        |
        v
    strategies/_runtime/
        fields.py       FieldSpec registry + validate_meta
        registry.py     ComposeOp + overlay registries (separate from ml.platform)
        weight/         Factor blending (equal / ic_weighted / ir_weighted / ...)
        standardize.py  Cross-section transformation (raw / zscore / rank_pct)
        selection.py    Top-K -> weight matrix
        rebalance.py    Periodic sampling
        conditional/    Regime / market-state lazy dispatch (I3)
        overlays/       Calendar / regime-cash / breadth / universe / industry / limit-up

The package **does not import** ``analysis_v2.ml.platform``: per tech spec
§3.6, the strategy layer is forbidden from depending on the ML/Platform
layer. ML score panels are injected via ``StrategyContext.ml_score_panel``.
"""

from analysis_v2.strategies._runtime.fields import (
    FieldSpec,
    _FIELD_REGISTRY,
    all_registered_fields,
    get_fields_in_phase,
    register_field,
    validate_meta,
)
from analysis_v2.strategies._runtime.registry import (
    ComposeOpRegistry,
    OverlayRegistry,
    get_compose_op,
    get_overlay,
    list_compose_ops,
    list_overlays,
    register_compose,
    register_overlay,
)

__all__ = [
    "ComposeOpRegistry",
    "FieldSpec",
    "OverlayRegistry",
    "_FIELD_REGISTRY",
    "all_registered_fields",
    "get_compose_op",
    "get_fields_in_phase",
    "get_overlay",
    "list_compose_ops",
    "list_overlays",
    "register_compose",
    "register_field",
    "register_overlay",
    "validate_meta",
]
