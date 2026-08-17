"""Tests for ml/pipelines/classification.py"""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from analysis_v2.ml.pipelines.classification import (
    ClassificationFoldResult,
    WalkForwardClassifier,
)
from analysis_v2.ml.pipelines.walk_forward import WalkForwardConfig


class _DummyModel:
    """Deterministic predict for reproducible test."""

    def fit(self, X, y):
        pass

    def predict(self, X):
        return np.ones(len(X))


def _df(n_dates=80, n_symbols=5):
    dates = pd.date_range("2026-03-01", periods=n_dates, freq="D")
    np.random.seed(42)
    rows = [
        {
            "trade_date": d,
            "symbol": f"S{si}",
            "f1": np.random.rand(),
            "f2": np.random.rand(),
            "target": np.random.rand(),
        }
        for d in dates
        for si in range(n_symbols)
    ]
    return pd.DataFrame(rows)


def test_classifier_binary():
    df = _df()
    cfg = WalkForwardConfig(
        strategy="expanding",
        n_splits=2,
        train_size=0.6,
        step_size=0.25,
        min_train_dates=10,
    )
    clf = WalkForwardClassifier(cfg, label_strategy="binary")
    results = clf.run(
        df,
        models={"lr": LinearRegression()},
        features=["f1"],
        label="target",
    )
    assert "lr" in results
    assert len(results["lr"]) > 0
    for r in results["lr"]:
        assert isinstance(r, ClassificationFoldResult)
        assert r.metrics.get("n_dates", 0) >= 0


def test_classifier_multiclass():
    df = _df()
    cfg = WalkForwardConfig(
        strategy="expanding",
        n_splits=2,
        train_size=0.6,
        step_size=0.25,
        min_train_dates=10,
    )
    clf = WalkForwardClassifier(cfg, label_strategy="multiclass")
    results = clf.run(
        df,
        models={"lr": LinearRegression()},
        features=["f1"],
        label="target",
    )
    assert "lr" in results


def test_classifier_raw():
    df = _df()
    df["raw_label"] = (df["target"] > 0.5).astype(int)
    cfg = WalkForwardConfig(
        strategy="expanding",
        n_splits=2,
        train_size=0.6,
        step_size=0.25,
        min_train_dates=10,
    )
    clf = WalkForwardClassifier(cfg, label_strategy="raw")
    results = clf.run(
        df,
        models={"lr": LinearRegression()},
        features=["f1"],
        label="raw_label",
    )
    assert "lr" in results


def test_classifier_invalid_strategy():
    with pytest.raises(ValueError, match="label_strategy"):
        WalkForwardClassifier(WalkForwardConfig(), label_strategy="invalid")


def test_classifier_empty_models():
    cfg = WalkForwardConfig(min_train_dates=10)
    clf = WalkForwardClassifier(cfg)
    with pytest.raises(ValueError, match="cannot be empty"):
        clf.run(pd.DataFrame(), models={}, features=[], label=None)
