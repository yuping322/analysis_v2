"""Tests for risk decomposition."""
import numpy as np
import pandas as pd
import pytest

from analysis_v2.backtesting.risk_decomp import (
    RiskDecomposition, StressTestResult,
    decompose_risk, factor_risk_decomposition, run_stress_test, monte_carlo_var,
)


def test_risk_decomposition():
    rd = RiskDecomposition(total_risk=0.2, risk_contributions={"A": 0.1, "B": 0.1},
                           risk_contribution_pct={"A": 0.5, "B": 0.5})
    assert rd.total_risk == 0.2


def test_stress_test_result():
    r = StressTestResult(scenario_name="crash", portfolio_return=-0.3,
                         max_drawdown=-0.5, var_95=-0.2, cvar_95=-0.25)
    assert r.portfolio_return == -0.3


def test_decompose_risk():
    cov = pd.DataFrame([[0.04, 0.01], [0.01, 0.09]], index=["A", "B"], columns=["A", "B"])
    result = decompose_risk({"A": 0.6, "B": 0.4}, cov)
    assert isinstance(result, RiskDecomposition)
    assert result.total_risk > 0


def test_factor_risk_decomposition():
    weights = {"A": 0.6, "B": 0.4}
    loadings = pd.DataFrame({"market": [0.8, 0.9]}, index=["A", "B"])
    factor_cov = pd.DataFrame([[0.04]], index=["market"], columns=["market"])
    specific = pd.Series({"A": 0.2, "B": 0.3})
    result = factor_risk_decomposition(weights, loadings, factor_cov, specific)
    assert "total_risk" in result
    assert "factor_risk" in result


def test_run_stress_test():
    weights = {"A": 0.5, "B": 0.5}
    scenarios = {
        "crash": pd.DataFrame(
            {"A": np.random.randn(100) * 0.05, "B": np.random.randn(100) * 0.05}
        ),
    }
    results = run_stress_test(weights, scenarios)
    assert len(results) == 1
    assert isinstance(results[0], StressTestResult)


def test_monte_carlo_var():
    weights = {"A": 0.5, "B": 0.5}
    returns = pd.DataFrame({
        "A": np.random.randn(200) * 0.01,
        "B": np.random.randn(200) * 0.01,
    })
    result = monte_carlo_var(weights, returns, n_simulations=500, confidence=0.95)
    assert "var" in result
    assert result["var"] < 0
