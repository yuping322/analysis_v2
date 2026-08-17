"""ConformalXGBTrainer.track_coverage computes realised coverage correctly."""

import numpy as np
import pandas as pd
import pytest

from analysis_v2.ml.models.conformal_xgb import ConformalXGBConfig, ConformalXGBTrainer


def test_track_coverage_perfect_interval():
    trainer = ConformalXGBTrainer(ConformalXGBConfig(significance=0.05))
    y_true = np.array([0.0, 0.1, -0.1, 0.05, -0.05])
    y_pred = pd.DataFrame(
        {
            "ml_score": y_true,
            "lower": y_true - 1.0,
            "upper": y_true + 1.0,
            "score_rank": [1, 2, 3, 4, 5],
        }
    )
    out = trainer.track_coverage(y_true, y_pred)
    assert out["coverage_rate"] == pytest.approx(1.0)
    assert out["alert"] is False
    assert out["n"] == 5


def test_track_coverage_empty():
    trainer = ConformalXGBTrainer()
    out = trainer.track_coverage(np.array([]), pd.DataFrame(columns=["lower", "upper"]))
    assert out["n"] == 0
    assert out["alert"] is False


def test_track_coverage_triggers_alert():
    trainer = ConformalXGBTrainer(ConformalXGBConfig(significance=0.05))  # target 0.95
    y_true = np.linspace(-10, 10, 50)
    y_pred = pd.DataFrame(
        {
            "ml_score": np.zeros(50),
            "lower": np.zeros(50),  # intervals of size 0
            "upper": np.zeros(50),
            "score_rank": np.arange(50),
        }
    )
    out = trainer.track_coverage(y_true, y_pred)
    assert out["coverage_rate"] < 0.05
    assert out["alert"] is True
    assert out["gap"] > 0.05


def test_track_coverage_target_default():
    trainer = ConformalXGBTrainer(ConformalXGBConfig(significance=0.10))  # target 0.90
    y_true = np.array([0.0, 0.1])
    y_pred = pd.DataFrame(
        {
            "lower": y_true - 0.05,
            "upper": y_true + 0.05,
            "ml_score": y_true,
            "score_rank": [1, 2],
        }
    )
    out = trainer.track_coverage(y_true, y_pred)
    assert out["target"] == pytest.approx(0.90)
    assert out["coverage_rate"] == pytest.approx(1.0)
