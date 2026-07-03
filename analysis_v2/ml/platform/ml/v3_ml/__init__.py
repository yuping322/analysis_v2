"""V3 ML 模块平台本地副本（从 v3/ml/ 迁移）。"""

from __future__ import annotations

from analysis_v2.ml.platform.ml.v3_ml.feature_store import FeatureStore
from analysis_v2.ml.platform.ml.v3_ml.label_builder import (
    build_labels,
    build_multi_horizon_labels,
)
from analysis_v2.ml.platform.ml.v3_ml.model_inference import (
    ensemble_score,
    load_ensemble_models,
    load_model_and_score,
    score_cross_section,
    score_with_family_weights,
)
from analysis_v2.ml.platform.ml.v3_ml.model_training import (
    TrainingConfig,
    TrainingResult,
    load_model,
    train_model,
)

__all__ = [
    "FeatureStore",
    "TrainingConfig",
    "TrainingResult",
    "build_labels",
    "build_multi_horizon_labels",
    "ensemble_score",
    "load_ensemble_models",
    "load_model",
    "load_model_and_score",
    "score_cross_section",
    "score_with_family_weights",
    "train_model",
]
