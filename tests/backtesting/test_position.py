"""Tests for position analysis."""
import pandas as pd

from analysis_v2.backtesting.position import (
    PositionAnalysisResult, compute_top_n_concentration, compute_concentration_series,
    compute_turnover_series, compute_exposure_series, compute_position_count,
)


def test_position_analysis_result():
    r = PositionAnalysisResult()
    assert r.total_trades == 0
    assert r.max_concentration == 0.0


def test_compute_top_n_concentration():
    weights = pd.Series({"A": 0.5, "B": 0.3, "C": 0.2})
    result = compute_top_n_concentration(weights, n=2)
    assert abs(result - 0.8) < 0.01


def test_compute_concentration_series():
    holdings = pd.DataFrame({"A": [0.5, 0.6], "B": [0.5, 0.4]})
    result = compute_concentration_series(holdings, top_n=1)
    assert len(result) == 2


def test_compute_position_count():
    holdings = pd.DataFrame({"A": [0.5, 0.0], "B": [0.5, 1.0]})
    result = compute_position_count(holdings)
    assert len(result) == 2
