"""Composite factor builders: gated composites, multi-factor combinations."""

from .gated_builder import (
    CompositeSearchConfig,
    GateCondition,
    GatedCompositeBuilder,
    GatedConfig,
    build_composite_from_config,
    search_composite_factors,
)

__all__ = [
    "GateCondition",
    "GatedConfig",
    "GatedCompositeBuilder",
    "CompositeSearchConfig",
    "build_composite_from_config",
    "search_composite_factors",
]
