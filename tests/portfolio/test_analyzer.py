"""Tests for portfolio analysis module."""
import numpy as np
import pandas as pd
import pytest

from analysis_v2.backtesting.analyzer import (
    calculate_industry_exposure,
    calculate_factor_exposure,
    optimize_weights,
    calculate_concentration,
)


def test_industry_exposure():
    positions = pd.DataFrame({
        "stock": ["A", "B", "C"],
        "weight": [0.4, 0.35, 0.25],
        "industry": ["Tech", "Finance", "Tech"],
    })
    exp = calculate_industry_exposure(positions)
    assert abs(exp.get("Tech", 0) - 0.65) < 0.01
    assert abs(exp.get("Finance", 0) - 0.35) < 0.01


def test_factor_exposure():
    positions = pd.DataFrame({
        "stock": ["A", "B", "C"],
        "weight": [0.5, 0.3, 0.2],
    })
    factor_data = {
        "momentum": pd.Series({"A": 0.1, "B": 0.2, "C": 0.3}),
        "value": pd.Series({"A": 0.5, "B": 0.3, "C": 0.2}),
    }
    exp = calculate_factor_exposure(positions, factor_data)
    assert "momentum" in exp
    assert "value" in exp
    assert abs(exp["momentum"] - (0.5 * 0.1 + 0.3 * 0.2 + 0.2 * 0.3)) < 0.01


def test_optimize_weights_icir():
    returns = pd.DataFrame({
        "A": np.random.normal(0.001, 0.02, 252),
        "B": np.random.normal(0.002, 0.025, 252),
        "C": np.random.normal(0.0015, 0.02, 252),
    })
    weights = optimize_weights(returns, method="ic_ir")
    assert np.isclose(sum(weights.values()), 1.0, atol=0.01)
    assert all(w >= 0 for w in weights.values())


def test_optimize_weights_equal():
    returns = pd.DataFrame({
        "A": np.random.normal(0.001, 0.02, 252),
        "B": np.random.normal(0.002, 0.025, 252),
    })
    weights = optimize_weights(returns, method="equal")
    assert np.isclose(sum(weights.values()), 1.0)
    assert all(w == pytest.approx(0.5, abs=0.01) for w in weights.values())


def test_concentration():
    weights = {"A": 0.5, "B": 0.3, "C": 0.1, "D": 0.05, "E": 0.05}
    conc = calculate_concentration(weights)
    assert "top1" in conc
    assert "top3" in conc
    assert "hhi" in conc
    assert conc["top1"] == 0.5
    assert abs(conc["top3"] - 0.9) < 0.01


def test_empty_positions():
    empty = pd.DataFrame()
    exp = calculate_industry_exposure(empty)
    assert exp == {}


def test_empty_factor_exposure():
    positions = pd.DataFrame({"stock": ["A"], "weight": [1.0]})
    exp = calculate_factor_exposure(positions, {})
    assert exp == {}
