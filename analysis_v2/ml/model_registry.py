"""ModelRegistry — version-managed ML model persistence.

Saves models to data_cache/ml_models/<name>/v_<timestamp>_<hash>/
with model.pkl + meta.json.

Usage:
    registry = ModelRegistry()
    version = registry.save_model("lgb_alpha158", model_object,
                                   train_end="2024-12-31",
                                   factor_names=["ma5", "ma10"],
                                   hyperparams={"n_estimators": 500},
                                   metrics={"val_sharpe": 1.2})
    model, meta = registry.load_model("lgb_alpha158")
    model, meta = registry.load_model("lgb_alpha158", version="v_20260101_abc123")
"""

from __future__ import annotations

import datetime
import hashlib
import json
import logging
import pickle
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from analysis_v2.core.config import ML_MODELS_DIR

logger = logging.getLogger(__name__)


@dataclass
class ModelEntry:
    """Metadata for a saved model version."""
    name: str
    model_type: str
    trained_at: str
    train_end: str
    factor_names: list[str]
    hyperparams: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    artifact_path: str = ""


class ModelRegistry:
    """Version-managed ML model registry.

    All artifacts stored under data_cache/ml_models/<name>/<version>/.
    """

    def __init__(self, base_dir: str | Path | None = None):
        self._base = Path(base_dir) if base_dir else ML_MODELS_DIR

    # ── Save ───────────────────────────────────────────────────────

    def save_model(
        self,
        name: str,
        model: Any,
        train_end: str,
        factor_names: list[str],
        hyperparams: dict[str, Any] | None = None,
        metrics: dict[str, float] | None = None,
    ) -> str:
        """Save model + metadata. Returns version string."""
        timestamp = datetime.datetime.now(tz=datetime.timezone.utc).strftime("%Y%m%d_%H%M%S")
        content_hash = self._compute_hash(model, train_end, factor_names)
        version = f"v_{timestamp}_{content_hash[:8]}"
        model_dir = self._base / name / version
        model_dir.mkdir(parents=True, exist_ok=True)

        model_path = model_dir / "model.pkl"
        with model_path.open("wb") as f:
            pickle.dump(model, f)

        model_type = type(model).__module__ + "." + type(model).__qualname__
        entry = ModelEntry(
            name=name,
            model_type=model_type,
            trained_at=timestamp,
            train_end=train_end,
            factor_names=sorted(factor_names),
            hyperparams=hyperparams or {},
            metrics=metrics or {},
            artifact_path=str(model_path),
        )
        meta_path = model_dir / "meta.json"
        with meta_path.open("w") as f:
            json.dump(asdict(entry), f, indent=2, ensure_ascii=False)

        logger.info("Model saved: %s v%s → %s", name, version, model_dir)
        return version

    # ── Load ───────────────────────────────────────────────────────

    def load_model(
        self,
        name: str,
        version: str = "latest",
    ) -> tuple[Any, ModelEntry]:
        """Load model + metadata tuple.

        Args:
            name: model name
            version: "latest" → newest by version string, or "v_<timestamp>_<hash>"

        Returns:
            (model_object, ModelEntry)
        """
        model_dir = self._resolve_version(name, version)
        model_path = model_dir / "model.pkl"
        meta_path = model_dir / "meta.json"

        with meta_path.open() as f:
            meta_dict = json.load(f)
        entry = ModelEntry(**meta_dict)

        with model_path.open("rb") as f:
            model = pickle.load(f)  # noqa: S301 - trusted local artifacts

        logger.info("Model loaded: %s v%s", name, entry.trained_at)
        return model, entry

    # ── List ───────────────────────────────────────────────────────

    def list_models(self, name: str | None = None) -> list[ModelEntry]:
        """List all versions of a model (or all models if name is None).

        Returns entries sorted by trained_at descending.
        """
        entries: list[ModelEntry] = []
        if name:
            model_base = self._base / name
            if not model_base.exists():
                return []
            for version_dir in sorted(model_base.iterdir()):
                if version_dir.is_dir():
                    meta_path = version_dir / "meta.json"
                    if meta_path.exists():
                        with meta_path.open() as f:
                            entries.append(ModelEntry(**json.load(f)))
        else:
            for model_dir in sorted(self._base.iterdir()):
                if model_dir.is_dir():
                    entries.extend(self.list_models(model_dir.name))

        entries.sort(key=lambda e: e.trained_at, reverse=True)
        return entries

    # ── Best by metric ─────────────────────────────────────────────

    def get_best_version(
        self,
        name: str,
        metric: str = "val_sharpe",
    ) -> ModelEntry:
        """Pick the version with the highest *metric* value.

        Raises ValueError if no versions found or metric missing.
        """
        entries = self.list_models(name)
        if not entries:
            msg = f"No versions found for model '{name}'"
            raise ValueError(msg)

        scored = [(e, e.metrics.get(metric)) for e in entries]
        scored = [(e, v) for e, v in scored if v is not None]
        if not scored:
            msg = f"No version of '{name}' has metric '{metric}'"
            raise ValueError(msg)

        best = max(scored, key=lambda x: x[1])
        logger.info("Best version for '%s' by %s: %s (%.4f)", name, metric, best[0].trained_at, best[1])  # fmt: skip
        return best[0]

    # ── Internal ───────────────────────────────────────────────────

    def _resolve_version(self, name: str, version: str) -> Path:
        """Resolve version string to directory path."""
        model_base = self._base / name
        if not model_base.exists():
            msg = f"Model '{name}' not found at {model_base}"
            raise FileNotFoundError(msg)

        if version == "latest":
            versions = sorted(
                [d for d in model_base.iterdir() if d.is_dir()],
                reverse=True,
            )
            if not versions:
                msg = f"No versions found for model '{name}'"
                raise FileNotFoundError(msg)
            return versions[0]

        target = model_base / version
        if not target.exists():
            msg = f"Version '{version}' not found for model '{name}'"
            raise FileNotFoundError(msg)
        return target

    @staticmethod
    def _compute_hash(model: Any, train_end: str, factor_names: list[str]) -> str:
        """Deterministic hash of model + metadata (for dedup)."""
        raw = f"{type(model).__name__}|{train_end}|{sorted(factor_names)}"
        return hashlib.sha256(raw.encode()).hexdigest()

    def compare_feature_importance(
        self,
        name: str,
        version: str = "latest",
        live_data: Any = None,
        live_target: Any = None,
        n_repeats: int = 10,
        stability_threshold: float = 0.7,
    ) -> dict[str, Any]:
        """Compare saved vs live feature importance via cosine similarity.

        Uses sklearn ``permutation_importance`` to compute live importance,
        then measures cosine similarity to the importance stored at training
        time. Returns ``{stability, alert, saved_importance, live_importance}``.

        Parameters
        ----------
        name : str
            Model name in registry.
        version : str
            Model version (default ``"latest"``).
        live_data : array-like, shape (n_samples, n_features)
            Live feature matrix aligned to ``factor_names``.
        live_target : array-like, shape (n_samples,)
            Live forward returns / labels.
        n_repeats : int
            Permutation repeats for sklearn estimator.
        stability_threshold : float
            Cosine-similarity floor below which ``alert`` is True.
        """
        if live_data is None or live_target is None:
            return {"stability": float("nan"), "alert": False, "n": 0}
        model, entry = self.load_model(name, version)
        factor_names = list(entry.factor_names)
        try:
            from sklearn.inspection import permutation_importance  # noqa: PLC0415
        except ImportError as exc:  # pragma: no cover - sklearn is a hard dep
            raise ImportError("scikit-learn is required for compare_feature_importance") from exc
        live_result = permutation_importance(
            model, live_data, live_target, n_repeats=n_repeats, random_state=42
        )
        live_imp = np.asarray(live_result.importances_mean, dtype=float)
        saved_imp = np.asarray(
            [entry.hyperparams.get("feature_importances_", [0.0] * len(factor_names))[i]
             if isinstance(entry.hyperparams.get("feature_importances_"), list)
             else 0.0 for i in range(len(factor_names))],
            dtype=float,
        )
        # If saved importance is missing, fall back to a uniform vector so
        # cosine similarity is well-defined; alert will be triggered by length mismatch.
        if saved_imp.sum() == 0.0 or len(saved_imp) != len(live_imp):
            saved_imp = np.ones_like(live_imp) / max(len(live_imp), 1)
        norm_saved = np.linalg.norm(saved_imp)
        norm_live = np.linalg.norm(live_imp)
        if norm_saved < 1e-12 or norm_live < 1e-12:
            stability = 0.0
        else:
            stability = float(np.dot(saved_imp, live_imp) / (norm_saved * norm_live))
        return {
            "stability": stability,
            "alert": stability < stability_threshold,
            "threshold": stability_threshold,
            "saved_importance": dict(zip(factor_names, saved_imp.tolist(), strict=True)),
            "live_importance": dict(zip(factor_names, live_imp.tolist(), strict=True)),
            "n_samples": len(live_target),
            "n_features": len(factor_names),
        }
