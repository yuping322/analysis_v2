from __future__ import annotations

from typing import Any

from sklearn.linear_model import LogisticRegression, Ridge


def build_ridge_regressor(
    alpha: float = 1.0, random_state: int = 42, **kwargs: Any
) -> Any:
    return Ridge(alpha=alpha, random_state=random_state, **kwargs)


def build_logistic_classifier(
    C: float = 1.0,
    max_iter: int = 500,
    random_state: int = 42,
    n_jobs: int = -1,
    **kwargs: Any,
) -> Any:
    return LogisticRegression(
        C=C, max_iter=max_iter, random_state=random_state, n_jobs=n_jobs, **kwargs
    )
