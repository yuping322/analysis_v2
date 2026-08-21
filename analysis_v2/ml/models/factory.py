"""Estimator factory for the supported mainline models."""

from __future__ import annotations

from typing import Any

from analysis_v2.core.exceptions import ModelBackendUnavailable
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
    if spec.kind == "gru":
        # 未装 torch 时必须抛 ModelBackendUnavailable，不静默换成其他模型
        # （T8 §3.1 / CLAUDE.md 规则）。
        try:
            from analysis_v2.ml.models.torch_backend.trainer import (
                TorchSequenceTrainer,
                TrainerConfig,
            )
        except ImportError as exc:
            msg = (
                "torch is required for estimator=gru — install via `uv sync --extra dl`"
            )
            raise ModelBackendUnavailable(msg) from exc

        config = TrainerConfig(seed=spec.random_seed, **spec.params)
        return TorchSequenceTrainer(config)
    raise ValueError(f"unsupported estimator: {spec.kind}")
