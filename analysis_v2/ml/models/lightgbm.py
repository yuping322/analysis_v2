from __future__ import annotations

from typing import Any


def build_lgbm_regressor(
    n_estimators: int = 200,
    learning_rate: float = 0.05,
    max_depth: int = 6,
    num_leaves: int = 32,
    min_child_samples: int = 20,
    subsample: float = 0.8,
    colsample_bytree: float = 0.8,
    reg_alpha: float = 0.0,
    reg_lambda: float = 1.0,
    random_state: int = 42,
    n_jobs: int = -1,
    **kwargs: Any,
) -> Any:
    try:
        import lightgbm as lgb
    except ImportError as e:
        msg = "lightgbm is required — install via `uv sync --extra ml`"
        raise ImportError(
            msg
        ) from e
    return lgb.LGBMRegressor(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        num_leaves=num_leaves,
        min_child_samples=min_child_samples,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        reg_alpha=reg_alpha,
        reg_lambda=reg_lambda,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=-1,
        **kwargs,
    )


def build_lgbm_classifier(
    n_estimators: int = 200,
    learning_rate: float = 0.05,
    max_depth: int = 6,
    num_leaves: int = 32,
    min_child_samples: int = 20,
    subsample: float = 0.8,
    colsample_bytree: float = 0.8,
    reg_alpha: float = 0.0,
    reg_lambda: float = 1.0,
    random_state: int = 42,
    n_jobs: int = -1,
    **kwargs: Any,
) -> Any:
    try:
        import lightgbm as lgb
    except ImportError as e:
        msg = "lightgbm is required — install via `uv sync --extra ml`"
        raise ImportError(
            msg
        ) from e
    return lgb.LGBMClassifier(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        num_leaves=num_leaves,
        min_child_samples=min_child_samples,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        reg_alpha=reg_alpha,
        reg_lambda=reg_lambda,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=-1,
        **kwargs,
    )
