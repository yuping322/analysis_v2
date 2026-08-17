"""Estimator factory for the supported mainline models."""

from __future__ import annotations

from typing import Any

from analysis_v2.ml.contracts import EstimatorSpec


def build_estimator(spec: EstimatorSpec) -> Any:
    if spec.kind == "ridge":
        from sklearn.linear_model import Ridge

        params = {"alpha": 1.0, **spec.params}
        return Ridge(**params)
    if spec.kind == "lightgbm":
        try:
            from lightgbm import LGBMRegressor
        except ImportError as exc:  # pragma: no cover - optional environment
            msg = "lightgbm is required for estimator=lightgbm"
            raise RuntimeError(msg) from exc

        params = {
            "n_estimators": 200,
            "learning_rate": 0.05,
            "max_depth": 4,
            "num_leaves": 15,
            "min_child_samples": 50,
            "verbosity": -1,
            "random_state": spec.random_seed,
            **spec.params,
        }
        return LGBMRegressor(**params)
    raise ValueError(f"unsupported estimator: {spec.kind}")
