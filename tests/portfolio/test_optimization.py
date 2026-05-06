"""Tests for portfolio optimization."""
import numpy as np
import pandas as pd
import pytest

from analysis_v2.backtesting.optimization import (
    OptimizationConstraints, OptimizationResult,
    mean_variance_optimization, risk_parity_optimization,
    compute_efficient_frontier,
)


def test_optimization_constraints():
    c = OptimizationConstraints()
    assert c.weight_bounds == (0.0, 1.0)


def test_optimization_result():
    r = OptimizationResult(weights={"A": 0.6, "B": 0.4}, expected_return=0.1,
                           expected_volatility=0.2, sharpe_ratio=0.5,
                           converged=True, n_iterations=10)
    assert abs(sum(r.weights.values()) - 1.0) < 0.01


def test_mean_variance_two_assets():
    np.random.seed(42)
    returns = pd.DataFrame({
        "A": np.random.randn(100) * 0.01,
        "B": np.random.randn(100) * 0.01,
    })
    result = mean_variance_optimization(returns)
    assert abs(sum(result.weights.values()) - 1.0) < 0.01
    assert result.converged


def test_risk_parity_two_assets():
    np.random.seed(42)
    returns = pd.DataFrame({
        "A": np.random.randn(100) * 0.01,
        "B": np.random.randn(100) * 0.02,
    })
    result = risk_parity_optimization(returns)
    assert abs(sum(result.weights.values()) - 1.0) < 0.01


def test_compute_efficient_frontier_returns_list():
    np.random.seed(42)
    returns = pd.DataFrame({
        "A": np.random.randn(50) * 0.01,
        "B": np.random.randn(50) * 0.01,
    })
    frontier = compute_efficient_frontier(returns, n_portfolios=5)
    assert isinstance(frontier, list)
    assert all("volatility" in p for p in frontier)
