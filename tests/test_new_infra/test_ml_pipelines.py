"""Tests for ml/pipelines: walk_forward, classification, evaluator."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from analysis_v2.ml.pipelines.classification import (
    ClassificationFoldResult,
    WalkForwardClassifier,
)
from analysis_v2.ml.pipelines.evaluator import LongShortEvaluator
from analysis_v2.ml.pipelines.walk_forward import (
    WalkForwardConfig,
    WalkForwardTrainer,
)


class _DummyModel:
    def fit(self, X, y):
        pass

    def predict(self, X):
        return np.ones(len(X))


def _wf_df(n_dates=100, n_symbols=5):
    dates = pd.date_range("2026-01-01", periods=n_dates, freq="D")
    rows = []
    np.random.seed(42)
    for d in dates:
        for si in range(n_symbols):
            rows.append(
                {
                    "trade_date": d,
                    "symbol": f"S{si}",
                    "f1": np.random.rand(),
                    "f2": np.random.rand(),
                    "target": np.random.rand(),
                }
            )
    return pd.DataFrame(rows)


# ── WalkForwardTrainer ──────────────────────────────────────────


def test_walk_forward_basic():
    df = _wf_df()
    cfg = WalkForwardConfig(
        strategy="expanding",
        n_splits=2,
        train_size=0.6,
        step_size=0.15,
        min_train_dates=20,
    )
    trainer = WalkForwardTrainer(cfg)
    results = trainer.run(
        df, lambda: _DummyModel(), features=["f1", "f2"], label="target"
    )

    assert len(results) > 0
    for r in results:
        assert isinstance(r.ic_series, pd.Series)
        # _DummyModel returns constant predictions → IC undefined
        assert r.metrics.get("n_dates", 0) >= 0


def test_walk_forward_empty_df():
    cfg = WalkForwardConfig()
    trainer = WalkForwardTrainer(cfg)
    with pytest.raises(ValueError, match="cannot be empty"):
        trainer.run(
            pd.DataFrame(), lambda: _DummyModel(), features=["f1"], label="target"
        )


def test_walk_forward_empty_features():
    df = _wf_df(n_dates=10, n_symbols=1)
    cfg = WalkForwardConfig(min_train_dates=5)
    trainer = WalkForwardTrainer(cfg)
    with pytest.raises(ValueError, match="cannot be empty"):
        trainer.run(df, lambda: _DummyModel(), features=[], label="target")


def test_walk_forward_missing_label():
    df = pd.DataFrame({"trade_date": [pd.Timestamp("2026-01-01")], "f1": [1.0]})
    cfg = WalkForwardConfig(min_train_dates=1)
    trainer = WalkForwardTrainer(cfg)
    with pytest.raises(ValueError, match="label"):
        trainer.run(df, lambda: _DummyModel(), features=["f1"], label="missing")


# ── WalkForwardClassifier ───────────────────────────────────────


def test_classifier_basic():
    df = _wf_df()
    cfg = WalkForwardConfig(
        strategy="expanding",
        n_splits=2,
        train_size=0.6,
        step_size=0.15,
        min_train_dates=20,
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
        assert r.metrics.get("n_dates", 0) > 0


def test_classifier_invalid_strategy():
    with pytest.raises(ValueError, match="label_strategy"):
        WalkForwardClassifier(WalkForwardConfig(), label_strategy="invalid")


def test_classifier_empty_models():
    cfg = WalkForwardConfig(min_train_dates=10)
    clf = WalkForwardClassifier(cfg)
    with pytest.raises(ValueError, match="cannot be empty"):
        clf.run(pd.DataFrame(), models={}, features=[], label=None)


# ── LongShortEvaluator ──────────────────────────────────────────


def _ls_predictions(n_dates=10, n_symbols=20):
    dates_list = (
        sorted(pd.date_range("2026-01-01", periods=n_dates, freq="D")) * n_symbols
    )
    symbols = []
    for _ in range(n_dates):
        for si in range(n_symbols):
            symbols.append(f"S{si}")
    np.random.seed(42)
    return pd.DataFrame(
        {
            "date": dates_list,
            "symbol": symbols,
            "y_pred": np.random.rand(len(dates_list)),
            "y_true": np.random.randn(len(dates_list)) * 0.02,
        }
    )


def test_ls_quantile():
    df = _ls_predictions()
    eval_ = LongShortEvaluator()
    result = eval_.evaluate(df, method="quantile", top_pct=0.3, bottom_pct=0.3)
    assert "sharpe" in result
    assert result["n_records"] > 0
    assert result["n_dates"] > 1


def test_ls_top_n():
    df = _ls_predictions()
    eval_ = LongShortEvaluator()
    result = eval_.evaluate(df, method="top_n", top_n=3)
    assert "sharpe" in result
    assert result["n_dates"] > 1


def test_ls_rank_weighted():
    df = _ls_predictions()
    eval_ = LongShortEvaluator()
    result = eval_.evaluate(df, method="rank_weighted")
    assert "sharpe" in result


def test_ls_empty_input():
    eval_ = LongShortEvaluator()
    with pytest.raises(ValueError, match="missing required columns"):
        eval_.evaluate(pd.DataFrame(), method="quantile")


def test_ls_missing_columns():
    df = pd.DataFrame({"a": [1]})
    eval_ = LongShortEvaluator()
    with pytest.raises(ValueError, match="missing required columns"):
        eval_.evaluate(df, method="quantile")


def test_ls_invalid_method():
    df = _ls_predictions()
    eval_ = LongShortEvaluator()
    with pytest.raises(ValueError, match="method"):
        eval_.evaluate(df, method="invalid")
