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
    "CompositeSearchConfig",
    "GateCondition",
    "GatedCompositeBuilder",
    "GatedConfig",
    "build_composite_from_config",
    "search_composite_factors",
]
