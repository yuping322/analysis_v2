from __future__ import annotations

from typing import Any

from sklearn.ensemble import (
    StackingClassifier,
    StackingRegressor,
    VotingClassifier,
    VotingRegressor,
)


def build_voting_ensemble(
    estimators: list[tuple[str, Any]], voting: str = "hard", **kwargs: Any
) -> Any:
    if voting in ("hard", "soft"):
        return VotingClassifier(estimators=estimators, voting=voting, **kwargs)
    return VotingRegressor(estimators=estimators, **kwargs)


def build_stacking_ensemble(
    estimators: list[tuple[str, Any]],
    final_estimator: Any | None = None,
    cv: int = 5,
    stack_method: str = "auto",
    **kwargs: Any,
) -> Any:
    from sklearn.linear_model import LogisticRegression, Ridge

    if final_estimator is None:
        is_clf = hasattr(estimators[0][1], "predict_proba")
        final_estimator = (
            LogisticRegression(max_iter=500, random_state=42)
            if is_clf
            else Ridge(random_state=42)
        )

    Cls = (
        StackingClassifier
        if hasattr(estimators[0][1], "predict_proba")
        else StackingRegressor
    )
    params = {
        "estimators": estimators,
        "final_estimator": final_estimator,
        "cv": cv,
        **kwargs,
    }
    if Cls is StackingClassifier:
        params["stack_method"] = stack_method
    return Cls(**params)
