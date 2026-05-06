"""Tests for weight calculation."""
import numpy as np
import pandas as pd
import pytest

from analysis_v2.backtesting.weights import (
    equal_weights, normalize_weight_scores,
    inverse_volatility_weights, inverse_covariance_weights,
)


def test_equal_weights():
    w = equal_weights(["A", "B", "C"])
    assert abs(sum(w.values()) - 1.0) < 0.01
    assert w["A"] == w["B"]
    assert w["B"] == w["C"]


def test_equal_weights_empty():
    w = equal_weights([])
    assert w == {}


def test_equal_weights_single():
    w = equal_weights(["A"])
    assert w["A"] == 1.0


def test_normalize_weight_scores():
    scores = {"A": 10, "B": 20, "C": 30}
    normalized = normalize_weight_scores(scores)
    assert abs(sum(normalized.values()) - 1.0) < 0.01


def test_normalize_weight_scores_single():
    normalized = normalize_weight_scores({"A": 100})
    assert normalized["A"] == 1.0


def test_normalize_weight_scores_empty():
    normalized = normalize_weight_scores({})
    assert normalized == {}


def test_inverse_volatility_weights():
    vols = {"A": 0.2, "B": 0.4}
    w = inverse_volatility_weights(vols)
    assert w["A"] > w["B"]
    assert abs(sum(w.values()) - 1.0) < 0.01


def test_inverse_volatility_weights_single():
    w = inverse_volatility_weights({"A": 0.2})
    assert w["A"] == 1.0


def test_inverse_volatility_weights_empty():
    w = inverse_volatility_weights({})
    assert w == {}


def test_inverse_covariance_weights():
    cov = pd.DataFrame([[0.04, 0.01], [0.01, 0.09]], index=["A", "B"], columns=["A", "B"])
    w = inverse_covariance_weights(cov)
    assert abs(sum(w.values()) - 1.0) < 0.01
