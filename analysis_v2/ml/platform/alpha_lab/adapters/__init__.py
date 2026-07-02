"""alpha_lab bridge components — wrap alpha_lab functions as platform Components."""

from __future__ import annotations

from analysis_v2.ml.platform.alpha_lab.adapters.ga_mining import GAMiningComponent
from analysis_v2.ml.platform.alpha_lab.adapters.a_plus_grading import (
    APlusGradingComponent,
)
from analysis_v2.ml.platform.alpha_lab.adapters.safe_eval import SafeEvalComponent
from analysis_v2.ml.platform.alpha_lab.adapters.walk_forward import (
    WalkForwardComponent,
)

__all__ = [
    "APlusGradingComponent",
    "GAMiningComponent",
    "SafeEvalComponent",
    "WalkForwardComponent",
]
