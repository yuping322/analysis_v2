from __future__ import annotations

from typing import Any


def build_xgb_regressor(
    n_estimators: int = 200,
    learning_rate: float = 0.05,
    max_depth: int = 6,
    subsample: float = 0.8,
    colsample_bytree: float = 0.8,
    reg_alpha: float = 0.0,
    reg_lambda: float = 1.0,
    random_state: int = 42,
    n_jobs: int = -1,
    **kwargs: Any,
) -> Any:
    try:
        import xgboost as xgb
    except ImportError as e:
        msg = "xgboost is required — install via `uv sync --extra ml`"
        raise ImportError(
            msg
        ) from e
    return xgb.XGBRegressor(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        reg_alpha=reg_alpha,
        reg_lambda=reg_lambda,
        random_state=random_state,
        n_jobs=n_jobs,
        verbosity=0,
        **kwargs,
    )


def build_xgb_classifier(
    n_estimators: int = 200,
    learning_rate: float = 0.05,
    max_depth: int = 6,
    subsample: float = 0.8,
    colsample_bytree: float = 0.8,
    random_state: int = 42,
    n_jobs: int = -1,
    **kwargs: Any,
) -> Any:
    try:
        import xgboost as xgb
    except ImportError as e:
        msg = "xgboost is required — install via `uv sync --extra ml`"
        raise ImportError(
            msg
        ) from e
    return xgb.XGBClassifier(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        random_state=random_state,
        n_jobs=n_jobs,
        use_label_encoder=False,
        eval_metric="logloss",
        verbosity=0,
        **kwargs,
    )
