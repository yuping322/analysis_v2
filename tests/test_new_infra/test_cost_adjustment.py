"""Tests for evaluation/cost_adjustment.py."""

import numpy as np
import pandas as pd
import pytest

from analysis_v2.evaluation.statistics.cost_adjustment import (
    GapCostConfig,
    GapCostModel,
    evaluate_signal_net_of_gap,
)


# ── GapCostConfig ───────────────────────────────────────────────


def test_gap_cost_config_defaults():
    cfg = GapCostConfig()
    assert cfg.gap_bps == 10
    assert cfg.slippage_bps == 5
    assert cfg.total_fixed_bps == 20  # commission(10) + stamp(10)


# ── GapCostModel ────────────────────────────────────────────────


def test_gap_cost_model_estimate_gap():
    close = pd.Series(
        [100.0, 101.0, 102.0], index=pd.date_range("2026-01-01", periods=3)
    )
    open_ = pd.Series(
        [101.0, 102.5, 101.0], index=pd.date_range("2026-01-01", periods=3)
    )
    model = GapCostModel()
    gap = model.estimate_gap(close, open_)
    expected = abs((open_ - close) / close * 10000)
    assert gap.equals(expected)


def test_gap_cost_model_adjust_returns():
    returns = pd.Series(
        [0.01, 0.02, -0.01], index=pd.date_range("2026-01-01", periods=3)
    )
    gap = pd.Series([10.0, 20.0, 5.0], index=returns.index)
    model = GapCostModel(
        GapCostConfig(gap_bps=10, slippage_bps=5, commission_bps=10, stamp_bps=10)
    )
    adjusted = model.adjust_returns(returns, gap)
    expected = returns - (gap + 5).clip(lower=1).add(20) / 10000.0
    assert np.allclose(adjusted.values, expected.values)


def test_gap_cost_model_cost_bps_per_trade():
    model = GapCostModel(
        GapCostConfig(
            gap_bps=10, slippage_bps=5, min_cost_bps=1, commission_bps=10, stamp_bps=10
        )
    )
    cost = model.cost_bps_per_trade(gap_bps=15.0)
    # max(15+5, 1) + 20 = 40
    assert cost == 40.0

    cost_min = model.cost_bps_per_trade(gap_bps=0.0)
    # max(0+5, 1) + 20 = 25
    assert cost_min == 25.0


def test_gap_cost_model_adjust_empty_gap():
    returns = pd.Series([0.01], index=pd.date_range("2026-01-01", periods=1))
    gap = pd.Series([np.nan], index=returns.index)
    model = GapCostModel()
    adjusted = model.adjust_returns(returns, gap)
    assert not adjusted.isna().all()


# ── evaluate_signal_net_of_gap ──────────────────────────────────


def test_evaluate_signal_basic():
    np.random.seed(42)
    dates = pd.date_range("2026-01-01", periods=252, freq="D")
    returns = pd.Series(np.random.randn(252) * 0.02, index=dates)

    result = evaluate_signal_net_of_gap(returns)
    assert "gross_sharpe" in result
    assert "net_sharpe" in result
    assert "avg_cost_bps" in result
    assert isinstance(result["alpha_survives"], bool)


def test_evaluate_signal_too_short():
    returns = pd.Series(
        [0.01, 0.02, 0.03], index=pd.date_range("2026-01-01", periods=3)
    )
    result = evaluate_signal_net_of_gap(returns)
    assert result["gross_sharpe"] == 0.0
    assert result["alpha_survives"] is False


def test_evaluate_signal_with_close_open():
    dates = pd.date_range("2026-01-01", periods=100, freq="D")
    returns = pd.Series(np.random.randn(100) * 0.02, index=dates)
    close = pd.Series(np.random.rand(100) * 100 + 50, index=dates)
    open_ = close * (1 + np.random.randn(100) * 0.005)

    result = evaluate_signal_net_of_gap(returns, close=close, open_=open_)
    assert "avg_cost_bps" in result
    assert result["avg_cost_bps"] > 0
