"""Tests for factor discovery and robust genetic miner."""

import numpy as np
import pandas as pd

from analysis_v2.mining.discovery import (
    compute_factor_values,
    dedup_by_correlation,
    detect_regime,
    evaluate_ic,
)
from analysis_v2.mining.robust_miner import (
    count_factor_refs,
    count_nodes,
    expr_depth,
)


def test_detect_regime_uptrend():
    dates = pd.date_range("2024-01-01", periods=100, freq="D")
    prices = pd.Series(np.linspace(100, 200, 100), index=dates)
    regime = detect_regime(prices)
    assert "uptrend" in regime.values


def test_detect_regime_downtrend():
    dates = pd.date_range("2024-01-01", periods=100, freq="D")
    prices = pd.Series(np.linspace(200, 100, 100), index=dates)
    regime = detect_regime(prices)
    assert "downtrend" in regime.values


def test_evaluate_ic_basic():
    dates = pd.date_range("2024-01-01", periods=5, freq="D")
    factor_values = {"A": pd.Series([1, 2, 3, 4, 5], index=dates)}
    stock_data = {
        "A": pd.DataFrame({"returns": [0.1, 0.2, 0.3, 0.4, 0.5]}, index=dates)
    }
    result = evaluate_ic(factor_values, stock_data, return_col="returns")
    assert isinstance(result, pd.Series)


def test_compute_factor_values_basic():
    dates = pd.date_range("2024-01-01", periods=5, freq="D")
    stock_data = {"A": pd.DataFrame({"close": [100, 101, 102, 103, 104]}, index=dates)}
    result = compute_factor_values("close + 1", stock_data)
    assert isinstance(result, dict)
    assert "A" in result


def test_dedup_by_correlation_empty():
    result = dedup_by_correlation({}, pd.DataFrame())
    assert result == ([], {})


def test_count_nodes():
    assert count_nodes("close + volume") > 0
    assert count_nodes("close") >= 1


def test_expr_depth():
    depth = expr_depth("(close + volume)")
    assert depth > 0


def test_count_factor_refs():
    refs = count_factor_refs("close + volume", {"close", "volume"})
    assert refs == 2
