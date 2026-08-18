"""Regression tests for the causal ML mainline."""

from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass

from analysis_v2.ml.contracts import (
    EstimatorSpec,
    DatasetSpec,
    LabelSpec,
    SplitSpec,
    TrainingSpec,
)
from analysis_v2.ml.labels import build_forward_labels
from analysis_v2.ml.model_registry import ModelRegistry
from analysis_v2.ml.preprocessing import CausalPreprocessor
from analysis_v2.ml.splitting import PurgedWalkForward
from analysis_v2.ml.trainer import MLTrainer


@dataclass
class RegistryBundle:
    value: int = 1


def test_forward_label_uses_entry_and_exit_price() -> None:
    dates = pd.date_range("2024-01-01", periods=5, freq="D")
    close = pd.DataFrame({"A": [100, 110, 121, 133.1, 146.41]}, index=dates)
    labels, entries, ends = build_forward_labels(
        close,
        LabelSpec(horizon=2, execution_delay=1, transform="raw", clip_quantiles=None),
    )
    assert labels.loc[dates[0], "A"] == 133.1 / 110 - 1
    assert entries.loc[dates[0], "A"] == dates[1]
    assert ends.loc[dates[0], "A"] == dates[3]
    assert pd.isna(labels.loc[dates[-1], "A"])


def test_purged_walk_forward_removes_overlapping_labels() -> None:
    dates = pd.date_range("2024-01-01", periods=12, freq="D")
    frame = pd.DataFrame(
        {
            "feature_date": dates,
            "label_end": dates + pd.Timedelta(days=2),
        }
    )
    spec = SplitSpec(min_train_days=5, test_days=2, step_days=2, min_folds=1)
    folds = PurgedWalkForward(spec).split(frame)
    assert folds
    for boundary, train_idx, _ in folds:
        assert pd.to_datetime(frame.loc[train_idx, "label_end"]).max() < pd.Timestamp(
            boundary.test_start
        )


def test_walk_forward_embargo_delays_test_window() -> None:
    dates = pd.date_range("2024-01-01", periods=12, freq="D")
    frame = pd.DataFrame(
        {"feature_date": dates, "label_end": dates + pd.Timedelta(days=1)}
    )
    spec = SplitSpec(
        min_train_days=5,
        embargo_days=2,
        test_days=2,
        step_days=2,
        min_folds=1,
    )
    first, *_ = PurgedWalkForward(spec).split(frame)
    boundary, _, _ = first
    assert pd.Timestamp(boundary.test_start) == dates[7]


def test_rank_preprocessor_uses_rank_scale_fallback() -> None:
    train = pd.DataFrame(
        {
            "feature_date": ["2024-01-01", "2024-01-01"],
            "f1": [100.0, 200.0],
        }
    )
    scoring = pd.DataFrame({"feature_date": ["2024-01-02"], "f1": [np.nan]})
    preprocessor = CausalPreprocessor(["f1"], transform_mode="rank").fit(train)
    transformed = preprocessor.transform(scoring)
    assert transformed.loc[0, "f1"] == 0.5


def test_trainer_returns_unique_oof_predictions() -> None:
    dates = pd.date_range("2024-01-01", periods=24, freq="D")
    rows = []
    for i, date in enumerate(dates):
        for j in range(8):
            rows.append(
                {
                    "feature_date": date,
                    "symbol": f"S{j}",
                    "f1": float(j) + i / 100,
                    "f2": float(np.cos(i + j)),
                    "label": float(j) / 8,
                    "raw_label": float(j) / 8,
                    "label_end": date + pd.Timedelta(days=1),
                }
            )
    frame = pd.DataFrame(rows)
    spec = TrainingSpec(
        name="synthetic",
        dataset=DatasetSpec(
            factors=["f1", "f2"],
            start=dates[0].date(),
            end=dates[-1].date(),
            min_cross_section_size=2,
        ),
        split=SplitSpec(min_train_days=8, test_days=3, step_days=3, min_folds=2),
        estimator=EstimatorSpec(kind="ridge"),
        min_train_rows=10,
        min_test_rows=2,
        min_stocks_for_ic=2,
    )
    output = MLTrainer().fit(frame, spec)
    assert not output.oof.empty
    assert not output.oof.duplicated(["feature_date", "symbol"]).any()
    assert output.metrics["oof_dates"] == output.oof["feature_date"].nunique()


def test_bundle_registry_round_trip_and_champion() -> None:
    import tempfile

    with tempfile.TemporaryDirectory() as directory:
        registry = ModelRegistry(directory)
        version = registry.save_bundle(
            "synthetic",
            RegistryBundle(),
            train_end="2024-01-01",
            factor_names=["f1"],
            data_fingerprint="data-hash",
        )
        registry.promote("synthetic", version)
        _, entry = registry.load_bundle("synthetic")
        assert entry.status == "champion"
        assert entry.data_fingerprint == "data-hash"


def test_registry_list_is_empty_before_directory_exists(tmp_path) -> None:
    registry = ModelRegistry(tmp_path / "missing")
    assert registry.list_models() == []


def test_registry_missing_version_has_clear_error(tmp_path) -> None:
    registry = ModelRegistry(tmp_path)
    try:
        registry.get_entry("missing", "v_missing")
    except FileNotFoundError as exc:
        assert "missing" in str(exc)
    else:  # pragma: no cover - assertion guard
        msg = "expected FileNotFoundError"
        raise AssertionError(msg)
