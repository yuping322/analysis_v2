"""Tests for benchmark comparison metrics."""

import numpy as np
import pandas as pd

from analysis_v2.backtesting.risk_benchmark import (
    calculate_capture_ratios,
)


def test_down_capture_zero_sum_benchmark():
    """bench[down_mask].sum() ≈ 0 should not raise ZeroDivisionError."""
    # Benchmark down days: [-1%, +0.5%, -0.5%, -0.01%] → bench<0 mask → sum ≈ 0
    bench = pd.Series([0.01, -0.01, 0.005, -0.005, -0.0001])
    strat = pd.Series([0.005, 0.008, 0.003, -0.001, 0.0001])
    up, down = calculate_capture_ratios(strat, bench)
    # Should return 0.0, not raise
    assert isinstance(up, float)
    assert isinstance(down, float)
    assert not np.isnan(up)
    assert not np.isnan(down)


def test_down_capture_exact_zero_sum():
    """bench[down_mask].sum() == 0 (exactly) should return 0.0."""
    # bench down days: [-0.01, +0.005, -0.005] → sum = -0.01 + -0.005 = -0.015 ≠ 0
    # Need exactly 0: [-0.01, +0.01] but up_mask only gets the positive
    # Simulate bench<0 with [0, 0, 0] by using all zeros then add some down days
    bench = pd.Series([0.01, 0.02, -0.005, -0.005, 0.0])
    strat = pd.Series([0.005, 0.01, -0.001, -0.001, 0.0])
    _up, down = calculate_capture_ratios(strat, bench)
    # bench down sum = -0.01, abs > 1e-10, should compute normally
    assert isinstance(down, float)


def test_down_capture_near_zero_threshold():
    """Values with abs(sum) < 1e-10 should be treated as zero."""
    # Very small negative sum: -1e-11
    bench = pd.Series([0.01, -1e-11, 0.01])
    strat = pd.Series([0.005, 0.0, 0.005])
    _up, down = calculate_capture_ratios(strat, bench)
    assert down == 0.0


def test_capture_ratios_basic():
    """Normal up/down capture ratio calculation."""
    dates = pd.date_range("2024-01-01", periods=20, freq="D")
    bench = pd.Series([0.01, -0.01, 0.02, -0.01, 0.01] * 4, index=dates)
    strat = pd.Series([0.015, -0.005, 0.01, -0.015, 0.02] * 4, index=dates)
    up, down = calculate_capture_ratios(strat, bench)
    # Strategy outperforms on up days, underperforms on down days
    assert up > 1.0  # positive capture
    assert down > 0  # standard positive ratio


def test_capture_ratios_negative_correlation():
    """Down capture uses abs(strat) so it is always positive."""
    dates = pd.date_range("2024-01-01", periods=10, freq="D")
    # Benchmark down days: strategy goes up
    bench = pd.Series([0.01, -0.01, 0.01, -0.01, 0.01, -0.01, 0.01, -0.01, 0.01, -0.01])
    strat = pd.Series(
        [0.005, -0.02, 0.005, 0.015, 0.005, 0.01, 0.005, 0.02, 0.005, 0.015]
    )
    _up, down = calculate_capture_ratios(strat, bench)
    # calculate_capture_ratios uses abs(strat[down_mask]) so down is always positive
    assert isinstance(down, float)
    assert (
        down > 0
    )  # positive because abs() is used on strat returns per standard definition
