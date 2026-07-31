"""ML model factories, including the causal-mainline estimator factory."""

from analysis_v2.ml.models.ensemble import (
    build_stacking_ensemble,
    build_voting_ensemble,
)
from analysis_v2.ml.models.factory import build_estimator
from analysis_v2.ml.models.lightgbm import (
    build_lgbm_classifier,
    build_lgbm_regressor,
)
from analysis_v2.ml.models.linear import (
    build_logistic_classifier,
    build_ridge_regressor,
)
from analysis_v2.ml.models.sklearn import (
    build_rf_classifier,
    build_rf_regressor,
    build_svm_classifier,
)
from analysis_v2.ml.models.xgboost import (
    build_xgb_classifier,
    build_xgb_regressor,
)

__all__ = [
    "build_estimator",
    "build_lgbm_classifier",
    "build_lgbm_regressor",
    "build_logistic_classifier",
    "build_rf_classifier",
    "build_rf_regressor",
    "build_ridge_regressor",
    "build_stacking_ensemble",
    "build_svm_classifier",
    "build_voting_ensemble",
    "build_xgb_classifier",
    "build_xgb_regressor",
]
