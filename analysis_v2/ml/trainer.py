"""Causal fold training and OOF prediction generation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.evaluation.statistics import FactorEval
from analysis_v2.ml.contracts import FeatureSchema, FoldBoundary, TrainingSpec
from analysis_v2.ml.exceptions import MLInsufficientSamplesError, MLTrainingError
from analysis_v2.ml.models import build_estimator
from analysis_v2.ml.preprocessing import CausalPreprocessor
from analysis_v2.ml.splitting import PurgedWalkForward


@dataclass
class TrainingOutput:
    model: Any
    preprocessor: CausalPreprocessor
    schema: FeatureSchema
    oof: pd.DataFrame
    folds: list[FoldBoundary]
    metrics: dict[str, Any]


class MLTrainer:
    """Train one estimator with one splitter and return only auditable output."""

    def fit(self, frame: pd.DataFrame, spec: TrainingSpec) -> TrainingOutput:
        feature_names = list(spec.dataset.factors)
        required = set(feature_names) | {"label", "label_end", "feature_date", "symbol"}
        missing = required - set(frame.columns)
        if missing:
            raise MLInsufficientSamplesError(
                f"dataset missing columns: {sorted(missing)}"
            )
        frame = frame.copy()
        frame["feature_date"] = pd.to_datetime(frame["feature_date"])
        frame["label_end"] = pd.to_datetime(frame["label_end"])
        frame = frame.dropna(subset=["label", "label_end"])
        folds = PurgedWalkForward(spec.split).split(frame)
        oof_parts: list[pd.DataFrame] = []
        boundaries: list[FoldBoundary] = []

        for boundary, train_idx, test_idx in folds:
            train = frame.loc[train_idx]
            test = frame.loc[test_idx]
            if len(train) < spec.min_train_rows or len(test) < spec.min_test_rows:
                raise MLInsufficientSamplesError(
                    f"fold {boundary.fold_id} has train={len(train)}, test={len(test)}"
                )
            preprocessor = CausalPreprocessor(feature_names, transform_mode="rank").fit(
                train
            )
            train_x = preprocessor.transform(train)[feature_names]
            test_x = preprocessor.transform(test)[feature_names]
            model = build_estimator(spec.estimator)
            try:
                model.fit(train_x.to_numpy(), train["label"].to_numpy(dtype=float))
                prediction = model.predict(test_x.to_numpy())
            except Exception as exc:  # rethrow with fold context, never skip
                raise MLTrainingError(f"fold {boundary.fold_id} failed") from exc
            oof_parts.append(
                pd.DataFrame(
                    {
                        "feature_date": test["feature_date"].to_numpy(),
                        "symbol": test["symbol"].to_numpy(),
                        "label": test["label"].to_numpy(dtype=float),
                        "raw_label": test.get("raw_label", test["label"]).to_numpy(
                            dtype=float
                        ),
                        "prediction": np.asarray(prediction, dtype=float),
                        "fold_id": boundary.fold_id,
                    },
                    index=test.index,
                )
            )
            boundaries.append(boundary)

        oof = pd.concat(oof_parts, ignore_index=True)
        key_count = oof.duplicated(["feature_date", "symbol"]).sum()
        if key_count:
            raise MLTrainingError(
                f"OOF contains {key_count} duplicate date/symbol rows"
            )
        metrics = self._metrics(oof, spec.min_stocks_for_ic)

        final_preprocessor = CausalPreprocessor(
            feature_names, transform_mode="rank"
        ).fit(frame)
        final_x = final_preprocessor.transform(frame)[feature_names]
        final_model = build_estimator(spec.estimator)
        try:
            final_model.fit(final_x.to_numpy(), frame["label"].to_numpy(dtype=float))
        except Exception as exc:
            msg = "final model fit failed"
            raise MLTrainingError(msg) from exc

        return TrainingOutput(
            model=final_model,
            preprocessor=final_preprocessor,
            schema=final_preprocessor.schema(),
            oof=oof.sort_values(["feature_date", "symbol"]).reset_index(drop=True),
            folds=boundaries,
            metrics=metrics,
        )

    @staticmethod
    def _metrics(oof: pd.DataFrame, min_stocks: int) -> dict[str, Any]:
        score = oof.pivot(index="feature_date", columns="symbol", values="prediction")
        label = oof.pivot(index="feature_date", columns="symbol", values="raw_label")
        ic = FactorEval.ic(score, label, min_stocks=min_stocks)
        summary = FactorEval.ic_summary(ic)
        clean = ic.dropna()
        std = float(clean.std()) if len(clean) > 1 else 0.0
        counts = oof.groupby("feature_date")["symbol"].nunique()
        coverage = (
            float(counts.mean() / counts.max()) if len(counts) and counts.max() else 0.0
        )
        return {
            **summary,
            "icir_annual": float(clean.mean() / std * np.sqrt(252)) if std > 0 else 0.0,
            "oof_rows": len(oof),
            "oof_dates": int(oof["feature_date"].nunique()),
            "oof_coverage": float(
                oof.groupby("feature_date")["symbol"].nunique().mean()
            ),
            "coverage": coverage,
        }
