"""analysis_v2.ml.models — ML model implementations.

Two production-ready models backed by validated research:
- Logistic4FModel: 4-factor quarterly walk-forward LR (57.35% cum / 88.9% win rate baseline).
- ConformalXGBModel: 5-fold conformal XGBoost regression (jk2bt 49号 strategy).
"""

from analysis_v2.ml.models.conformal_xgb import (
    ConformalFoldResult,
    ConformalXGBConfig,
    ConformalXGBModel,
    ConformalXGBTrainer,
)
from analysis_v2.ml.models.logistic_4f import (
    FoldResult,
    Logistic4FConfig,
    Logistic4FModel,
    Logistic4FTrainer,
)

__all__ = [
    "ConformalFoldResult",
    "ConformalXGBConfig",
    "ConformalXGBModel",
    "ConformalXGBTrainer",
    "FoldResult",
    "Logistic4FConfig",
    "Logistic4FModel",
    "Logistic4FTrainer",
]
