"""compare_feature_importance returns a stability score and an alert flag."""

import tempfile
from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression

from analysis_v2.ml.model_registry import ModelRegistry


@pytest.fixture
def trained_model():
    rng = np.random.default_rng(0)
    x_train = rng.normal(size=(200, 4))
    y = (
        x_train[:, 0]
        + 0.3 * x_train[:, 1]
        - 0.5 * x_train[:, 2]
        + rng.normal(scale=0.1, size=200)
    )
    model = LinearRegression()
    model.fit(x_train, y)
    return model, x_train, y, ["f0", "f1", "f2", "f3"]


def test_compare_returns_dict(trained_model):
    model, x_train, y, names = trained_model
    with tempfile.TemporaryDirectory() as d:
        reg = ModelRegistry(base_dir=d)
        reg.save_model(
            "linreg",
            model,
            train_end="2024-01-01",
            factor_names=names,
        )
        out = reg.compare_feature_importance("linreg", live_data=x_train, live_target=y)
    assert "stability" in out
    assert "alert" in out
    assert "live_importance" in out
    assert "saved_importance" in out


def test_compare_alert_threshold(trained_model):
    model, x_train, y, names = trained_model
    with tempfile.TemporaryDirectory() as d:
        reg = ModelRegistry(base_dir=d)
        reg.save_model("linreg", model, train_end="2024-01-01", factor_names=names)
        out = reg.compare_feature_importance(
            "linreg",
            live_data=x_train,
            live_target=y,
            stability_threshold=0.999,
        )
    # Threshold 0.999 should trigger alert (cosine sim rarely that high)
    assert out["alert"] is True


def test_compare_no_data_returns_nan():
    with tempfile.TemporaryDirectory() as d:
        reg = ModelRegistry(base_dir=d)
        out = reg.compare_feature_importance(
            "nonexistent", live_data=None, live_target=None
        )
    assert "stability" in out
    assert "alert" in out
    assert out["alert"] is False
