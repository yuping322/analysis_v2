"""alpha_lab bridge — alpha_lab domain components as platform Components.

This package wraps alpha_lab's GA mining, A+ grading, safe expression
evaluation, and walk-forward validation into :class:`~.ComponentBase`
subclasses that can be composed in a :class:`~.PipelineBuilder`.

Components
----------
- :class:`~.adapters.GAMiningComponent`
- :class:`~.adapters.APlusGradingComponent`
- :class:`~.adapters.SafeEvalComponent`
- :class:`~.adapters.WalkForwardComponent`
"""

from __future__ import annotations

from analysis_v2.ml.platform.alpha_lab.adapters import (
    APlusGradingComponent,
    GAMiningComponent,
    SafeEvalComponent,
    WalkForwardComponent,
)

__all__ = [
    "APlusGradingComponent",
    "GAMiningComponent",
    "SafeEvalComponent",
    "WalkForwardComponent",
]
