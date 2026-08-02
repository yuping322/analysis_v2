"""Application service for training, evaluating, and registering ML factors."""

from __future__ import annotations

import hashlib

import pandas as pd

from analysis_v2.ml.artifacts import current_git_sha, write_training_artifacts
from analysis_v2.ml.contracts import MLTrainResult, TrainingSpec
from analysis_v2.ml.dataset import MLDatasetBuilder
from analysis_v2.ml.inference import ModelBundle
from analysis_v2.ml.model_registry import ModelRegistry
from analysis_v2.ml.trainer import MLTrainer


class MLService:
    """Orchestrate the one supported ML mainline."""

    def __init__(
        self,
        dataset_builder: MLDatasetBuilder | None = None,
        registry: ModelRegistry | None = None,
    ) -> None:
        self.dataset_builder = dataset_builder or MLDatasetBuilder()
        self.registry = registry or ModelRegistry()

    def train(self, spec: TrainingSpec, run_id: str = "local") -> MLTrainResult:
        frame = self.dataset_builder.build(spec.dataset)
        output = MLTrainer().fit(frame, spec)
        artifact_dir = write_training_artifacts(output, spec, run_id=run_id)
        fingerprint = self._fingerprint(frame, spec)
        bundle = ModelBundle(
            model=output.model,
            preprocessor=output.preprocessor,
            schema=output.schema,
        )
        version = self.registry.save_bundle(
            spec.name,
            bundle,
            train_end=str(spec.dataset.end),
            factor_names=spec.dataset.factors,
            hyperparams=spec.estimator.params,
            metrics={
                k: float(v)
                for k, v in output.metrics.items()
                if isinstance(v, (int, float))
            },
            data_fingerprint=fingerprint,
            code_sha=current_git_sha(),
        )
        return MLTrainResult(
            run_id=run_id,
            name=spec.name,
            status="success",
            fold_count=len(output.folds),
            oof_start=output.oof["feature_date"].min().date(),
            oof_end=output.oof["feature_date"].max().date(),
            metrics=output.metrics,
            artifact_dir=str(artifact_dir),
            candidate_version=version,
        )

    @staticmethod
    def _fingerprint(frame: pd.DataFrame, spec: TrainingSpec) -> str:
        digest = hashlib.sha256(spec.model_dump_json().encode())
        fingerprint_columns = [
            "feature_date",
            "symbol",
            *spec.dataset.factors,
            "label",
            "raw_label",
            "label_end",
        ]
        values = pd.util.hash_pandas_object(
            frame[fingerprint_columns],
            index=False,
            categorize=True,
        )
        digest.update(values.to_numpy().tobytes())
        return digest.hexdigest()
