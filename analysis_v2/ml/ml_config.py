from __future__ import annotations

import warnings

from dataclasses import dataclass


@dataclass
class MLConfig:
    model_dir: str = "data_cache/ml_models"
    factors_dir: str = "data_cache/ml_data/factors"
    model_type: str = "ridge"
    top_k: int = 50
    ema_halflife: int = 5
    turnover_cap: float = 0.3
    hold_days: int = 3
    train_window: int = 252
    test_window: int = 63


warnings.warn(
    "MLConfig is deprecated — migrate to platform/ml config.",
    DeprecationWarning,
    stacklevel=2,
)
DEFAULT_ML_CONFIG = MLConfig()
