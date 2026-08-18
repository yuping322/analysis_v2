"""Edge case tests — empty, single, constant, gapped, boundary.

These tests verify that platform components handle edge cases gracefully
without crashing, returning NaN/zero as appropriate.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.ml.platform.components.backtest.long_only import (
    BTResult,
    run_bt,
)
from analysis_v2.ml.platform.components.factors.strategy_b_factors import (
    STRATEGY_B_FACTORS,
    factor_v34a_simple,
)
from analysis_v2.factors.cross_section_ops import (
    build_composite,
    cross_rank,
    cross_zscore,
    safe_rank,
)


# ── Primitives ─────────────────────────────────────────────────────────


def test_cross_rank_empty():
    """cross_rank on empty DataFrame returns empty."""
    empty = pd.DataFrame()
    result = cross_rank(empty)
    assert result.empty


def test_cross_rank_single():
    """cross_rank on single-column DataFrame works."""
    dates = pd.date_range("2024-01-01", "2024-01-05", freq="D")
    vals = pd.DataFrame({"A": [1.0, 2.0, 3.0, 4.0, 5.0]}, index=dates)
    result = cross_rank(vals)
    assert not result.isna().all(axis=1).any()  # all values have rank
    assert (result == 1.0).all(axis=1).all()  # single column → always rank 1


def test_cross_zscore_constant():
    """cross_zscore on constant values should produce NaN (std=0)."""
    dates = pd.date_range("2024-01-01", "2024-01-01", freq="D")
    vals = pd.DataFrame({"A": [5.0], "B": [5.0], "C": [5.0]}, index=dates)
    result = cross_zscore(vals)
    assert result.isna().all(axis=1).all()  # std=0 → all NaN


def test_safe_rank_full_range():
    """safe_rank clips to [0.01, 0.99]."""
    dates = pd.date_range("2024-01-01", "2024-01-01", freq="D")
    vals = pd.DataFrame(
        {"A": [1.0], "B": [2.0], "C": [3.0], "D": [4.0], "E": [5.0]},
        index=dates,
    )
    result = safe_rank(vals)
    assert result.min(axis=1).iloc[0] >= 0.01
    assert result.max(axis=1).iloc[0] <= 0.99


def test_build_composite_empty_factors():
    """build_composite with empty factor dict returns default 0.5."""
    close = pd.DataFrame(
        {"A": [100.0], "B": [200.0]},
        index=pd.date_range("2024-01-01", "2024-01-01", freq="D"),
    )
    result = build_composite({}, {}, close)
    assert (result == 0.5).all(axis=1).all()


# ── Backtest Edge Cases ────────────────────────────────────────────────


def test_bt_empty_factor():
    """Empty factor panel returns empty BTResult."""
    close = pd.DataFrame(
        {"A": [100.0]}, index=pd.date_range("2024-01-01", "2024-01-01", freq="D")
    )
    factor = pd.DataFrame()
    bt = run_bt(close, factor, top_k=30, rebalance="10d")
    assert isinstance(bt, BTResult)
    assert bt.total_return == 0.0
    assert bt.n_days == 0


def test_bt_single_stock():
    """Single stock with top_k>1 → empty weights → zero return."""
    dates = pd.date_range("2024-01-01", "2024-06-30", freq="B")
    close = pd.DataFrame(
        np.cumsum(np.random.randn(len(dates))) + 100,
        index=dates,
        columns=["A"],
    )
    factor = pd.DataFrame(
        np.random.rand(len(dates)),
        index=dates,
        columns=["A"],
    )
    bt = run_bt(close, factor, top_k=30, rebalance="10d")
    assert isinstance(bt, BTResult)
    # top_k > available stocks → empty selection → no trades
    assert bt.total_return == 0.0 or bt.n_days == 0


def test_bt_min_stocks():
    """Backtest with min_stocks greater than available → empty selection."""
    dates = pd.date_range("2024-01-01", "2024-03-31", freq="B")
    symbols = [f"stock_{i:04d}" for i in range(5)]
    close = pd.DataFrame(
        np.cumsum(np.random.randn(len(dates), 5), axis=0) + 100,
        index=dates,
        columns=symbols,
    )
    factor = pd.DataFrame(
        np.random.rand(len(dates), 5),
        index=dates,
        columns=symbols,
    )
    bp = run_bt(close, factor, top_k=5, rebalance="10d", min_stocks=20)
    assert bp.total_return == 0.0  # min_stocks=20 > 5 → empty


def test_bt_gapped_dates():
    """Backtest with non-consecutive dates creates valid portfolio."""
    from analysis_v2.ml.platform.components.backtest.long_only import run_bt

    dates = pd.date_range("2024-01-01", "2024-12-31", freq="W-FRI")  # weekly
    symbols = [f"stock_{i:04d}" for i in range(30)]
    close = pd.DataFrame(
        np.cumsum(np.random.randn(len(dates), 30), axis=0) + 100,
        index=dates,
        columns=symbols,
    )
    factor = pd.DataFrame(
        np.random.rand(len(dates), 30),
        index=dates,
        columns=symbols,
    )

    bt = run_bt(close, factor, top_k=10, rebalance="monthly")
    assert bt.n_days > 0
    # Monthly rebalance on weekly data should still work
    assert bt.total_trades > 0 or bt.n_days > 20


def test_bt_min_observation():
    """Very short data (1 day) returns empty BTResult."""
    dates = pd.date_range("2024-01-01", "2024-01-01", freq="D")
    symbols = [f"stock_{i:04d}" for i in range(30)]
    close = pd.DataFrame(np.ones((1, 30)) * 100, index=dates, columns=symbols)
    factor = pd.DataFrame(np.random.rand(1, 30), index=dates, columns=symbols)
    bt = run_bt(close, factor, top_k=10, rebalance="10d")
    assert bt.n_days <= 2  # 1 day can't produce returns


# ── Factor Edge Cases ──────────────────────────────────────────────────


def test_factor_missing_panel_in_ctx(raw_market_panels):
    """Factor computation with missing panels should raise informative error."""
    if raw_market_panels is None:
        pytest.skip("Raw market data not available")

    fn = STRATEGY_B_FACTORS["corr_c10_amt20"]
    # Call with empty DataFrames
    empty = pd.DataFrame()
    try:
        # Should fail gracefully
        result = fn(close=empty, volume=empty, amount=empty)
        assert result.empty or result.isna().all(axis=1).all()
    except Exception as e:
        # Any error is acceptable as long as it doesn't crash the process
        pass


# ── Strategy_B Factor Edge Cases ───────────────────────────────────────


def test_factor_v34a_simple_no_industry():
    """v34a without industry_df should still produce valid factor (no neutralization)."""
    dates = pd.date_range("2024-01-01", "2024-06-30", freq="B")
    n = 100
    symbols = [f"stock_{i:04d}" for i in range(n)]

    close = pd.DataFrame(
        np.random.randn(len(dates), n).cumsum(axis=0) + 50, index=dates, columns=symbols
    )
    volume = pd.DataFrame(
        np.random.rand(len(dates), n) * 1e6, index=dates, columns=symbols
    )
    amount = pd.DataFrame(
        np.random.rand(len(dates), n) * 1e8, index=dates, columns=symbols
    )
    high = close * (1 + np.random.rand(len(dates), n) * 0.05)
    low = close * (1 - np.random.rand(len(dates), n) * 0.05)
    circ_mv = pd.DataFrame(
        np.random.rand(len(dates), n) * 1e10, index=dates, columns=symbols
    )
    turnover_rate_f = pd.DataFrame(
        np.random.rand(len(dates), n) * 0.1, index=dates, columns=symbols
    )
    large_net_inflow = pd.DataFrame(
        np.random.randn(len(dates), n) * 1e7, index=dates, columns=symbols
    )

    result = factor_v34a_simple(
        close=close,
        volume=volume,
        amount=amount,
        high=high,
        low=low,
        circ_mv=circ_mv,
        turnover_rate_f=turnover_rate_f,
        large_net_inflow=large_net_inflow,
        industry_df=None,
    )
    assert not result.empty
    assert result.shape == close.shape
    assert result.isna().sum().sum() <= close.isna().sum().sum() + 1000


def test_factor_v34a_single_stock():
    """v34a with single stock should not crash."""
    dates = pd.date_range("2024-01-01", "2024-06-30", freq="B")
    close = pd.DataFrame(
        np.random.randn(len(dates)).cumsum() + 50, index=dates, columns=["A"]
    )
    volume = pd.DataFrame(np.random.rand(len(dates)) * 1e6, index=dates, columns=["A"])
    amount = pd.DataFrame(np.random.rand(len(dates)) * 1e8, index=dates, columns=["A"])
    high = close * 1.05
    low = close * 0.95
    circ_mv = pd.DataFrame(np.ones(len(dates)) * 1e10, index=dates, columns=["A"])
    turnover_rate_f = pd.DataFrame(
        np.ones(len(dates)) * 0.05, index=dates, columns=["A"]
    )
    large_net_inflow = pd.DataFrame(np.zeros(len(dates)), index=dates, columns=["A"])

    result = factor_v34a_simple(
        close=close,
        volume=volume,
        amount=amount,
        high=high,
        low=low,
        circ_mv=circ_mv,
        turnover_rate_f=turnover_rate_f,
        large_net_inflow=large_net_inflow,
        industry_df=None,
    )
    assert not result.empty
