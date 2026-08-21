"""Unit tests for the T0 baseline-diagnostic "B tier" metrics
(``docs/plans/backend_tasks/T0_baseline_diagnostic.md``).

Every test constructs a small, hand-computable net-value / weight series
and asserts the function output against a manual calculation.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from analysis_v2.backtesting.metrics import (
    calculate_effective_holdings,
    calculate_excess_period_win_rate,
    calculate_excess_recovery_days,
    calculate_market_cap_tier_weights,
)

# ── calculate_excess_recovery_days ──────────────────────────────────────


def test_recovery_days_basic_dip_then_recover():
    """Excess dips to a trough on day 2, then closes back above the
    pre-dip peak exactly 1 trading day later (day 3)."""
    dates = pd.bdate_range("2024-01-01", periods=6)
    bench = pd.Series(0.0, index=dates)
    # excess == strategy returns since bench is all zero
    strat = pd.Series([0.02, -0.05, -0.03, 0.10, 0.0, 0.0], index=dates)
    days = calculate_excess_recovery_days(strat, bench)
    assert days == 1.0


def test_recovery_days_never_recovers():
    """Excess draws down and never gets back to the prior peak by the
    end of the series -> NaN."""
    dates = pd.bdate_range("2024-01-01", periods=6)
    bench = pd.Series(0.0, index=dates)
    strat = pd.Series([0.0, -0.10, -0.05, 0.05, 0.0, 0.0], index=dates)
    days = calculate_excess_recovery_days(strat, bench)
    assert math.isnan(days)


def test_recovery_days_no_drawdown():
    """Monotonically non-decreasing excess equity -> 0 recovery days."""
    dates = pd.bdate_range("2024-01-01", periods=3)
    bench = pd.Series(0.0, index=dates)
    strat = pd.Series([0.01, 0.01, 0.01], index=dates)
    assert calculate_excess_recovery_days(strat, bench) == 0.0


def test_recovery_days_insufficient_data():
    dates = pd.bdate_range("2024-01-01", periods=1)
    strat = pd.Series([0.01], index=dates)
    bench = pd.Series([0.0], index=dates)
    assert math.isnan(calculate_excess_recovery_days(strat, bench))


# ── calculate_excess_period_win_rate ────────────────────────────────────


def test_period_win_rate_all_positive():
    dates = pd.to_datetime(["2024-01-31", "2024-02-29", "2024-03-29"])
    strat = pd.Series([0.01, 0.02, 0.03], index=dates)
    bench = pd.Series(0.0, index=dates)
    assert calculate_excess_period_win_rate(strat, bench, freq="ME") == 1.0


def test_period_win_rate_all_negative():
    dates = pd.to_datetime(["2024-01-31", "2024-02-29", "2024-03-29"])
    strat = pd.Series([-0.01, -0.02, -0.03], index=dates)
    bench = pd.Series(0.0, index=dates)
    assert calculate_excess_period_win_rate(strat, bench, freq="ME") == 0.0


def test_period_win_rate_mixed_with_zero():
    """Zero-excess periods do not count as a win: 1 win / 3 periods."""
    dates = pd.to_datetime(["2024-01-31", "2024-02-29", "2024-03-29"])
    strat = pd.Series([0.01, -0.01, 0.0], index=dates)
    bench = pd.Series(0.0, index=dates)
    rate = calculate_excess_period_win_rate(strat, bench, freq="ME")
    assert rate == pytest.approx(1.0 / 3.0)


def test_period_win_rate_weekly():
    # Three dates on three distinct ISO weeks (Mondays).
    dates = pd.to_datetime(["2024-01-01", "2024-01-08", "2024-01-15"])
    strat = pd.Series([0.02, -0.01, 0.03], index=dates)
    bench = pd.Series(0.0, index=dates)
    rate = calculate_excess_period_win_rate(strat, bench, freq="W")
    assert rate == pytest.approx(2.0 / 3.0)


def test_period_win_rate_requires_datetime_index():
    strat = pd.Series([0.01, -0.01])
    bench = pd.Series([0.0, 0.0])
    with pytest.raises(TypeError):
        calculate_excess_period_win_rate(strat, bench)


# ── calculate_effective_holdings ────────────────────────────────────────


def test_effective_holdings_series():
    weights = pd.Series({"A": 0.005, "B": 0.0009, "C": 0.02, "D": 0.001, "E": -0.002})
    # threshold uses strict > and abs(): A, C, E qualify; B and D (== threshold) don't.
    assert calculate_effective_holdings(weights) == 3.0


def test_effective_holdings_dataframe():
    dates = pd.bdate_range("2024-01-01", periods=2)
    weights = pd.DataFrame(
        {
            "A": [0.005, 0.0],
            "B": [0.0009, 0.0005],
            "C": [0.02, 0.02],
        },
        index=dates,
    )
    counts = calculate_effective_holdings(weights)
    assert isinstance(counts, pd.Series)
    # date0: A(0.005),C(0.02) qualify, B(0.0009) doesn't -> 2
    # date1: only C(0.02) qualifies -> 1
    assert counts.tolist() == [2.0, 1.0]


def test_effective_holdings_custom_threshold():
    weights = pd.Series({"A": 0.05, "B": 0.005})
    assert calculate_effective_holdings(weights, threshold=0.01) == 1.0


# ── calculate_market_cap_tier_weights ───────────────────────────────────


def test_market_cap_tier_weights_basic():
    dates = pd.bdate_range("2024-01-01", periods=1)
    symbols = ["A", "B", "C", "D", "E"]
    # Ranks (pct, no ties): 0.2, 0.4, 0.6, 0.8, 1.0
    market_cap = pd.DataFrame([[10, 20, 30, 40, 50]], index=dates, columns=symbols)
    weights = pd.DataFrame(
        [[0.10, 0.20, 0.30, 0.15, 0.25]], index=dates, columns=symbols
    )
    tiers = calculate_market_cap_tier_weights(weights, market_cap)
    row = tiers.iloc[0]
    # small = (0, 0.7] -> A+B+C = 0.6; mid = (0.7, 0.9] -> D = 0.15;
    # large = (0.9, 1.0] -> E = 0.25
    assert row["small"] == pytest.approx(0.6)
    assert row["mid"] == pytest.approx(0.15)
    assert row["large"] == pytest.approx(0.25)
    assert row.sum() == pytest.approx(1.0)


def test_market_cap_tier_weights_missing_cap_excluded():
    dates = pd.bdate_range("2024-01-01", periods=1)
    market_cap = pd.DataFrame([[10, 20, np.nan]], index=dates, columns=["A", "B", "C"])
    weights = pd.DataFrame([[0.3, 0.3, 0.4]], index=dates, columns=["A", "B", "C"])
    tiers = calculate_market_cap_tier_weights(
        weights, market_cap, tiers=(0.5,), labels=("small", "large")
    )
    row = tiers.iloc[0]
    # C has no market-cap value -> excluded from every tier; row sums to
    # 0.6 (A+B), not the full 1.0 portfolio weight.
    assert row.sum() == pytest.approx(0.6)


def test_market_cap_tier_weights_label_count_mismatch_raises():
    dates = pd.bdate_range("2024-01-01", periods=1)
    market_cap = pd.DataFrame([[10, 20]], index=dates, columns=["A", "B"])
    weights = pd.DataFrame([[0.5, 0.5]], index=dates, columns=["A", "B"])
    with pytest.raises(ValueError, match="labels"):
        calculate_market_cap_tier_weights(
            weights, market_cap, tiers=(0.5,), labels=("small", "mid", "large")
        )
