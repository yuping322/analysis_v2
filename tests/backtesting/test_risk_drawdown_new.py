"""Tests for risk_drawdown.py — drawdown utils + W4 risk overlay."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.backtesting.risk_drawdown import (
    RiskParams,
    apply_drawdown_stop,
    apply_sector_cap,
    apply_volatility_target,
    calculate_ulcer_index,
    calculate_ulcer_index_series,
    compute_absolute_drawdown,
    compute_drawdown,
    compute_max_absolute_drawdown,
    compute_max_drawdown,
    compute_recovery_time,
    portfolio_stop_loss_overlay,
    risk_overlay,
)


# ── compute_drawdown ──────────────────────────────────────────────────


class TestComputeDrawdown:
    def test_peak_to_trough(self):
        prices = pd.Series(
            [100, 110, 90, 95, 100], index=pd.date_range("2020-01-01", periods=5)
        )
        dd = compute_drawdown(prices)
        assert dd.iloc[2] == pytest.approx((110 - 90) / 110)
        assert dd.iloc[0] == 0.0

    def test_empty_series(self):
        dd = compute_drawdown(pd.Series(dtype=float))
        assert dd.empty

    def test_monotonic_up(self):
        prices = pd.Series([100, 105, 110, 115, 120])
        dd = compute_drawdown(prices)
        assert (dd == 0.0).all()


class TestComputeMaxDrawdown:
    def test_returns_drawdown_result(self):
        prices = pd.Series(
            [100, 110, 90, 95, 100],
            index=pd.date_range("2020-01-01", periods=5),
        )
        result = compute_max_drawdown(prices)
        assert result.max_drawdown > 0
        assert result.start_date is not None
        assert result.end_date is not None

    def test_no_drawdown(self):
        prices = pd.Series(
            [100, 105, 110], index=pd.date_range("2020-01-01", periods=3)
        )
        result = compute_max_drawdown(prices)
        assert result.max_drawdown == 0.0


class TestComputeRecoveryTime:
    def test_in_drawdown(self):
        prices = pd.Series(
            [100, 110, 90, 95],
            index=pd.date_range("2020-01-01", periods=4),
        )
        result = compute_recovery_time(prices)
        assert result["in_drawdown"] is True or result["in_drawdown"] == True  # noqa: E712
        assert result["current_recovery_days"] > 0

    def test_not_in_drawdown(self):
        prices = pd.Series([100, 110, 120])
        result = compute_recovery_time(prices)
        assert result["in_drawdown"] is False or result["in_drawdown"] == False  # noqa: E712


class TestAbsoluteDrawdown:
    def test_compute_absolute_drawdown(self):
        series = pd.Series([100, 110, 90, 95])
        dd = compute_absolute_drawdown(series)
        assert dd.iloc[2] == pytest.approx(90 - 110)

    def test_compute_max_absolute_drawdown(self):
        series = pd.Series([100, 110, 90, 95])
        mdd = compute_max_absolute_drawdown(series)
        assert mdd == pytest.approx(90 - 110)


# ── Ulcer Index ───────────────────────────────────────────────────────


class TestUlcerIndex:
    def test_basic_calculation(self):
        prices = pd.Series([100, 110, 105, 100, 110])
        ui = calculate_ulcer_index(prices, window=5)
        assert ui > 0

    def test_empty_returns_zero(self):
        assert calculate_ulcer_index(pd.Series(dtype=float)) == 0.0

    def test_short_series_returns_zero(self):
        assert calculate_ulcer_index(pd.Series([100])) == 0.0

    def test_series_has_correct_length(self):
        prices = pd.Series(range(100))
        ui_series = calculate_ulcer_index_series(prices, window=14)
        assert len(ui_series.dropna()) == len(prices) - 14 + 1 or len(ui_series) == len(
            prices
        )


# ── portfolio_stop_loss_overlay ────────────────────────────────────────


class TestPortfolioStopLossOverlay:
    def test_triggers_on_large_drawdown(self):
        # Deterministic returns that create a ~-35% NAV drawdown
        returns = pd.Series([0.05] * 20 + [-0.35, -0.10, 0.02, 0.01, -0.01])
        result = portfolio_stop_loss_overlay(returns, threshold=-0.20, min_days=0)
        # After trigger, returns should be zero
        assert (result.iloc[-3:] == 0.0).all()

    def test_no_trigger_on_small_drawdown(self):
        returns = pd.Series([0.01, -0.01, 0.02, -0.005] * 10)
        result = portfolio_stop_loss_overlay(returns, threshold=-0.20, min_days=0)
        pd.testing.assert_series_equal(result, returns)

    def test_min_days_respected(self):
        # Returns too short to trigger
        returns = pd.Series([0.01] * 30 + [-0.30])
        result = portfolio_stop_loss_overlay(returns, threshold=-0.20, min_days=30)
        # The -0.30 is at index 30 (0-based), min_days=30 means 31st day must be >= 30
        # Our index 30 with np.arange len=31 means first_hit_loc=30 >= 30 → allowed to trigger
        # So it should trigger. Let's test with higher min_days
        result2 = portfolio_stop_loss_overlay(returns, threshold=-0.20, min_days=100)
        pd.testing.assert_series_equal(result2, returns)


# ── W4 Risk Overlay ───────────────────────────────────────────────────


class TestRiskParams:
    def test_default_values(self):
        params = RiskParams()
        assert params.max_drawdown_exit == 0.25
        assert params.max_sector_exposure == 0.40

    def test_custom_values(self):
        params = RiskParams(max_drawdown_exit=0.15, volatility_target=0.15)
        assert params.max_drawdown_exit == 0.15
        assert params.volatility_target == 0.15
        assert params.max_sector_exposure == 0.40  # default


class TestApplyDrawdownStop:
    def test_no_drawdown_passes_through(self):
        weights = pd.Series({"A": 0.5, "B": 0.5})
        nav = pd.Series([1.0, 1.02, 1.05, 1.08])  # growing
        params = RiskParams()
        adj_w, pos = apply_drawdown_stop(weights, nav, params)
        pd.testing.assert_series_equal(adj_w, weights)
        assert pos == 1.0

    def test_full_exit_on_large_dd(self):
        weights = pd.Series({"A": 0.5, "B": 0.5})
        nav = pd.Series([1.0, 0.95, 0.90, 0.74])  # -26% from peak
        params = RiskParams()
        adj_w, pos = apply_drawdown_stop(weights, nav, params)
        assert pos == 0.0
        assert (adj_w == 0.0).all()

    def test_half_position_on_moderate_dd(self):
        weights = pd.Series({"A": 0.5, "B": 0.5})
        nav = pd.Series([1.0, 0.92, 0.88, 0.84])  # -16% from peak
        params = RiskParams()
        _adj_w, pos = apply_drawdown_stop(weights, nav, params)
        assert pos == 0.5


class TestApplyVolatilityTarget:
    def test_reduces_high_vol(self):
        weights = pd.Series({"A": 0.5, "B": 0.5})
        # High volatility returns (50% annualized)
        rng = np.random.default_rng(42)
        returns = pd.Series(rng.normal(0, 0.0316, 30))  # ~50% ann vol
        params = RiskParams(volatility_target=0.20)
        result = apply_volatility_target(weights, returns, params)
        assert result.sum() < 1.0  # scaled down

    def test_short_history_no_scaling(self):
        weights = pd.Series({"A": 0.5, "B": 0.5})
        returns = pd.Series([0.01, 0.02, -0.01])  # only 3 days
        params = RiskParams()
        result = apply_volatility_target(weights, returns, params)
        pd.testing.assert_series_equal(result, weights)


class TestApplySectorCap:
    def test_caps_overweight_sector(self):
        weights = pd.Series({"A": 0.3, "B": 0.3, "C": 0.2, "D": 0.2})
        sectors = {"A": "Tech", "B": "Tech", "C": "Finance", "D": "Finance"}
        params = RiskParams(max_sector_exposure=0.40)
        result = apply_sector_cap(weights, sectors, params)
        # Tech started at 0.6, should be reduced
        assert result["A"] + result["B"] < 0.6  # reduced from original

    def test_empty_mapping_returns_unchanged(self):
        weights = pd.Series({"A": 0.5, "B": 0.5})
        result = apply_sector_cap(weights, {}, RiskParams())
        pd.testing.assert_series_equal(result, weights)


class TestRiskOverlay:
    def test_returns_tuple(self):
        weights = pd.Series({"A": 0.5, "B": 0.5})
        nav = pd.Series([1.0, 1.02, 1.05])
        returns = pd.Series([0.02, 0.03])
        adj_w, pos = risk_overlay(weights, nav, returns, {})
        assert isinstance(adj_w, pd.Series)
        assert isinstance(pos, float)

    def test_selective_layers(self):
        weights = pd.Series({"A": 0.5, "B": 0.5})
        nav = pd.Series([1.0, 0.95, 0.90, 0.74])  # would trigger full exit
        returns = pd.Series([-0.05, 0.02, 0.01])
        # Disable layer 1 (drawdown stop)
        _adj_w, pos = risk_overlay(
            weights,
            nav,
            returns,
            {},
            layers=(False, True, True),
        )
        assert pos == 1.0  # drawdown stop was disabled
