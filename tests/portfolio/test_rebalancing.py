"""Tests for portfolio rebalancing."""
import pandas as pd
import pytest

from analysis_v2.backtesting.rebalancing import (
    RebalancingConfig, RebalancingTrade, RebalancingResult,
    calculate_rebalancing_trades, apply_rebalancing_schedule, threshold_rebalance,
)


def test_rebalancing_config():
    c = RebalancingConfig()
    assert c.frequency == "monthly"
    assert c.threshold == 0.05


def test_rebalancing_trade():
    t = RebalancingTrade(asset="A", current_weight=0.5, target_weight=0.3, trade_amount=0.2, trade_cost=0.001)
    assert t.asset == "A"
    assert t.current_weight == 0.5


def test_rebalancing_result():
    r = RebalancingResult(trades=[], total_cost=0.0, turnover=0.0, n_trades=0, cost_as_pct_of_portfolio=0.0)
    assert r.turnover == 0.0


def test_calculate_rebalancing_trades_same():
    cfg = RebalancingConfig(min_trade_size=0.001)
    result = calculate_rebalancing_trades(
        {"A": 0.5, "B": 0.5}, {"A": 0.5, "B": 0.5},
        portfolio_value=100000, config=cfg,
    )
    assert len(result.trades) == 0
    assert result.turnover == 0.0


def test_calculate_rebalancing_trades_change():
    cfg = RebalancingConfig(min_trade_size=0.001)
    result = calculate_rebalancing_trades(
        {"A": 0.5, "B": 0.5}, {"A": 0.3, "B": 0.7},
        portfolio_value=100000, config=cfg,
    )
    assert len(result.trades) > 0
    assert result.turnover > 0


def test_apply_rebalancing_schedule():
    cfg = RebalancingConfig(min_trade_size=0.001)
    dates = ["2024-01-01", "2024-02-01", "2024-03-01"]
    schedule = [{"A": 0.5, "B": 0.5}, {"A": 0.5, "B": 0.5}, {"A": 0.5, "B": 0.5}]
    port_values = pd.Series([100000, 101000, 102000], index=pd.to_datetime(dates))
    results = apply_rebalancing_schedule(dates, schedule, port_values, cfg)
    assert len(results) == 2


def test_threshold_rebalance_no_change():
    cfg = RebalancingConfig(threshold=0.05)
    triggered, result = threshold_rebalance(
        {"A": 0.5, "B": 0.5}, {"A": 0.51, "B": 0.49}, config=cfg,
    )
    assert not triggered
    assert result is None
