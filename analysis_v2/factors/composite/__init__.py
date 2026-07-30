"""Composite factor builders: gated composites, multi-factor combinations.

Submodules:
    - gated_builder: GatedCompositeBuilder / GatedConfig / search_composite_factors
    - fscore_quality: composite_fscore_quality (F-Score 质量复合因子)
    - regime_alpha: composite_regime_alpha (regime-aware 复合 alpha)
    - dedup_research: dedup_strategies (因子去重研究辅助)

import 本包会触发三个子模块的加载，让 FactorRegistry.register 调用生效。
各子模块的因子类仍可通过全路径显式 import（如
``from analysis_v2.factors.composite.fscore_quality import composite_fscore_quality``）。
"""

from . import dedup_research, fscore_quality, regime_alpha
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
