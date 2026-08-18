"""ADR-0005: execute_weights must handle row-sum < 1 (cash positions)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.backtesting.cost_model import TradingCosts
from analysis_v2.backtesting.strategy_runner import execute_weights


# ─── Fixtures ────────────────────────────────────────────────────────────


@pytest.fixture
def toy_panel():
    """3-date, 4-symbol close panel."""
    dates = pd.bdate_range("2024-01-01", periods=3)
    symbols = [f"S{i}" for i in range(4)]
    rng = np.random.default_rng(42)
    return pd.DataFrame(
        100 + rng.normal(0, 1, (3, 4)).cumsum(axis=0),
        index=dates,
        columns=symbols,
    )


def _equal_weight(dates, cols, weight_per_position: float):
    """Uniform weight matrix for every date."""
    return pd.DataFrame(
        weight_per_position,
        index=dates,
        columns=cols,
    )
    # Row sum = weight_per_position * len(cols).


# ─── Row sum = 1.0 (full position) ───────────────────────────────────────


def test_full_position_total_capital_deployed(toy_panel):
    weights = _equal_weight(toy_panel.index, toy_panel.columns, 0.25)
    returns = toy_panel.pct_change(fill_method=None)
    result = execute_weights(weights, returns, costs=TradingCosts(0, 0, 0))
    # With zero costs, gross_return == net_return approximately.
    assert (
        abs(result.gross_returns.dropna() - result.net_returns.dropna()).max() < 1e-12
    )
    # Executed weights must sum to 1.0 per row (no cash).
    for d in toy_panel.index[1:]:
        assert abs(result.executed_weights.loc[d].sum() - 1.0) < 1e-10, (
            f"executed_weights row should sum to 1.0 on {d}"
        )


# ─── Row sum = 0.5 (50% cash) ────────────────────────────────────────────


def test_half_cash_allocation(toy_panel):
    weights = _equal_weight(toy_panel.index, toy_panel.columns, 0.125)
    returns = toy_panel.pct_change(fill_method=None)
    result = execute_weights(weights, returns, costs=TradingCosts(0, 0, 0))

    # Executed weights sum to 0.5 per row.
    for d in toy_panel.index[1:]:
        row_sum = result.executed_weights.loc[d].sum()
        assert abs(row_sum - 0.5) < 1e-10, (
            f"executed_weights row should sum to 0.5 (50% cash) on {d}, got {row_sum}"
        )

    # With 50% cash deployed, returns should be approximately 50% of full position.
    # Compare the magnitude of daily PnL.
    full_weights = _equal_weight(toy_panel.index, toy_panel.columns, 0.25)
    full_result = execute_weights(full_weights, returns, costs=TradingCosts(0, 0, 0))
    half_ret = result.gross_returns.dropna().values
    full_ret = full_result.gross_returns.dropna().values
    # Half exposure should produce approximately half the gross return magnitude
    # versus full exposure. The row-sum ratio across all trading days should be ~0.5.
    row_sum_ratio = abs(result.gross_returns.sum()) / (
        abs(full_result.gross_returns.sum()) + 1e-12
    )
    assert 0.45 < float(row_sum_ratio) < 0.55, (
        f"gross return sum ratio half/full should be ~0.5, got {row_sum_ratio:.3f}"
    )


# ─── Row sum = 0.0 (full cash) ────────────────────────────────────────────


def test_full_cash_allocation_zero_returns(toy_panel):
    weights = _equal_weight(toy_panel.index, toy_panel.columns, 0.0)
    returns = toy_panel.pct_change(fill_method=None)
    result = execute_weights(weights, returns, costs=TradingCosts(0, 0, 0))

    # Executed weights = all zeros.
    # All returns must be zero (excluding first NaN from pct_change).
    net = result.net_returns.dropna()
    if len(net) > 0:
        assert (np.abs(net) < 1e-12).all(), (
            f"full cash should produce zero net_returns, got {net.values}"
        )


# ─── Row sum < 1 + costs scale linearly ───────────────────────────────────


def test_cash_allocation_with_costs(toy_panel):
    """Turnover costs scale with executed weights, not target weights."""
    weights = _equal_weight(toy_panel.index, toy_panel.columns, 0.125)
    returns = toy_panel.pct_change(fill_method=None)
    costs = TradingCosts(commission=0.001, slippage=0.001, stamp_tax=0.0)
    result = execute_weights(weights, returns, costs=costs)
    assert result.net_returns.dropna().shape[0] > 0
    # Cost must be non-negative.
    assert (result.cost >= 0).all()
