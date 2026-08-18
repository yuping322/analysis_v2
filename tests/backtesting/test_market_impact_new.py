"""Tests for market_impact.py — backward-compatible + Almgren-Chriss models."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.backtesting.market_impact import (
    almgren_chriss_impact_bps,
    compute_turnover_cost,
    estimate_capacity,
    estimate_market_impact,
    estimate_market_impact_series,
)


# ── estimate_market_impact ────────────────────────────────────────────


class TestEstimateMarketImpact:
    def test_normal_case(self):
        result = estimate_market_impact(100000, 50000000, 0.25)
        assert result > 0
        assert result < 0.1  # should be fractional, < 10%

    def test_zero_adv_returns_zero(self):
        assert estimate_market_impact(100000, 0, 0.25) == 0.0

    def test_zero_trade_value_returns_zero(self):
        assert estimate_market_impact(0, 50000000, 0.25) == 0.0

    def test_large_participation_clips(self):
        # trade_value > adv → participation = 1.0
        result = estimate_market_impact(200000000, 100000000, 0.25)
        expected = (0.25 / np.sqrt(252)) * np.sqrt(1.0)
        assert result == pytest.approx(expected, rel=1e-10)

    def test_series_equivalent_to_scalar(self):
        s = estimate_market_impact_series(
            pd.Series([100000], index=["A"]),
            pd.Series([50000000], index=["A"]),
            pd.Series([0.25], index=["A"]),
        )
        scalar = estimate_market_impact(100000, 50000000, 0.25)
        assert s.iloc[0] == pytest.approx(scalar, rel=1e-10)

    def test_series_handles_zero_adv(self):
        s = estimate_market_impact_series(
            pd.Series([100000, 200000], index=["A", "B"]),
            pd.Series([0, 50000000], index=["A", "B"]),
            pd.Series([0.25, 0.30], index=["A", "B"]),
        )
        assert np.isnan(s["A"]) or s["A"] == 0.0
        assert s["B"] > 0

    def test_series_clips_participation(self):
        s = estimate_market_impact_series(
            pd.Series([200000000], index=["A"]),
            pd.Series([100000000], index=["A"]),
            pd.Series([0.25], index=["A"]),
        )
        # participation clipped to 1.0
        expected = (0.25 / np.sqrt(252)) * np.sqrt(1.0)
        assert s.iloc[0] == pytest.approx(expected, rel=1e-10)


# ── almgren_chriss_impact_bps ─────────────────────────────────────────


class TestAlmgrenChrissImpactBps:
    def test_normal_case_returns_positive(self):
        result = almgren_chriss_impact_bps(100000, 50000000, 0.02)
        assert result > 0
        assert result < 100  # For a small trade, impact should be modest

    def test_zero_adv_returns_zero(self):
        assert almgren_chriss_impact_bps(100000, 0, 0.02) == 0.0

    def test_zero_trade_value_returns_zero(self):
        assert almgren_chriss_impact_bps(0, 50000000, 0.02) == 0.0

    def test_larger_trade_higher_impact(self):
        small = almgren_chriss_impact_bps(100000, 50000000, 0.02)
        large = almgren_chriss_impact_bps(5000000, 50000000, 0.02)
        assert large > small

    def test_higher_vol_higher_impact(self):
        low_vol = almgren_chriss_impact_bps(100000, 50000000, 0.01)
        high_vol = almgren_chriss_impact_bps(100000, 50000000, 0.05)
        assert high_vol > low_vol

    def test_custom_eta_gamma(self):
        r_default = almgren_chriss_impact_bps(100000, 50000000, 0.02)
        r_custom = almgren_chriss_impact_bps(
            100000, 50000000, 0.02, eta=0.3, gamma=1e-5
        )
        assert r_custom != r_default


# ── compute_turnover_cost ─────────────────────────────────────────────


class TestComputeTurnoverCost:
    def test_basic_rebalance(self):
        w_before = pd.Series({"A": 0.4, "B": 0.6})
        w_after = pd.Series({"A": 0.3, "B": 0.7})
        prices = pd.Series({"A": 50.0, "B": 30.0})
        adv20 = pd.Series({"A": 1e8, "B": 5e7})
        vol = pd.Series({"A": 0.02, "B": 0.03})
        cost = compute_turnover_cost(w_before, w_after, prices, adv20, vol, 1e6)
        assert cost > 0
        assert cost < 100  # Should be moderate for small AUM

    def test_no_change_returns_zero(self):
        w = pd.Series({"A": 0.5, "B": 0.5})
        prices = pd.Series({"A": 50.0, "B": 30.0})
        adv20 = pd.Series({"A": 1e8, "B": 5e7})
        vol = pd.Series({"A": 0.02, "B": 0.03})
        cost = compute_turnover_cost(w, w, prices, adv20, vol, 1e6)
        assert cost == 0.0

    def test_full_turnover_higher_cost(self):
        w_before = pd.Series({"A": 1.0, "B": 0.0})
        w_after = pd.Series({"A": 0.0, "B": 1.0})
        prices = pd.Series({"A": 50.0, "B": 30.0})
        adv20 = pd.Series({"A": 1e8, "B": 5e7})
        vol = pd.Series({"A": 0.02, "B": 0.03})
        cost = compute_turnover_cost(w_before, w_after, prices, adv20, vol, 1e6)
        assert cost > 0

    def test_new_symbol_added(self):
        w_before = pd.Series({"A": 0.5, "B": 0.5})
        w_after = pd.Series({"A": 0.3, "C": 0.7})
        prices = pd.Series({"A": 50.0, "C": 100.0})
        adv20 = pd.Series({"A": 1e8, "C": 2e8})
        vol = pd.Series({"A": 0.02, "C": 0.025})
        cost = compute_turnover_cost(w_before, w_after, prices, adv20, vol, 1e6)
        assert cost > 0


# ── estimate_capacity ─────────────────────────────────────────────────


class TestEstimateCapacity:
    def test_no_decay_returns_none(self):
        result = estimate_capacity(1.0, [1e6, 1e7, 1e8], [0.99, 0.98, 0.95])
        assert result is None

    def test_decay_returns_interpolated(self):
        # At 1e8, Sharpe drops to 0.60 → 40% decay > 30% threshold
        result = estimate_capacity(1.0, [1e6, 1e7, 1e8], [0.95, 0.85, 0.60])
        assert result is not None
        assert 0 < result < 1e8

    def test_first_scenario_crosses_threshold(self):
        result = estimate_capacity(1.0, [1e6, 1e7], [0.55, 0.40])
        assert result == 1e6

    def test_custom_decay_pct(self):
        result_20pct = estimate_capacity(
            1.0, [1e6, 1e7, 1e8], [0.95, 0.85, 0.60], max_decay_pct=0.20
        )
        assert result_20pct is not None
        assert result_20pct < 1e8  # More conservative with tighter threshold
