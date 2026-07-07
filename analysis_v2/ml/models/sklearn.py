from __future__ import annotations

from typing import Any

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.svm import SVC


def build_rf_regressor(
    n_estimators: int = 200,
    max_depth: int = 6,
    min_samples_leaf: int = 5,
    random_state: int = 42,
    n_jobs: int = -1,
    **kwargs: Any,
) -> Any:
    return RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        random_state=random_state,
        n_jobs=n_jobs,
        **kwargs,
    )


def build_rf_classifier(
    n_estimators: int = 200,
    max_depth: int = 6,
    min_samples_leaf: int = 5,
    random_state: int = 42,
    n_jobs: int = -1,
    **kwargs: Any,
) -> Any:
    return RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        random_state=random_state,
        n_jobs=n_jobs,
        **kwargs,
    )


def build_svm_classifier(
    kernel: str = "rbf",
    C: float = 1.0,
    probability: bool = True,
    random_state: int = 42,
    **kwargs: Any,
) -> Any:
    """SVM 分类器

    注意: SVM 不适合大样本（>10k），大样本请用 RF/XGBoost。
    """
    return SVC(
        kernel=kernel, C=C, probability=probability, random_state=random_state, **kwargs
    )
