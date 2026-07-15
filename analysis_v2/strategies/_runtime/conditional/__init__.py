"""Conditional factor-set dispatch (improvement I3).

``ConditionalFactorSets`` enables a strategy to switch between branch
specs based on a regime / market-state label. Memory model: per-branch
op-call (not per-day loop); NaN-initialized composite; cross-section
chunked dispatch.
"""

from analysis_v2.strategies._runtime.conditional.dispatch import (
    ConditionalFactorSets,
    CrossSectionConditionalSets,
    BranchSpec,
    generate_conditional,
    generate_cross_section_conditional,
)

__all__ = [
    "BranchSpec",
    "ConditionalFactorSets",
    "CrossSectionConditionalSets",
    "generate_conditional",
    "generate_cross_section_conditional",
]
