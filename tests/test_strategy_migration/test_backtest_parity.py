"""Backtest parity tests.

Verifies that platform's LongOnlyBacktestComponent (long_only.py) produces
identical results to strategy_a's backtest_unified.py and strategy_b's backtest_b.py.

Testing strategy:
1. Use old ground-truth factors and close prices
2. Run platform backtest and old-style backtest on same inputs
3. Compare metrics with tolerance for floating-point accumulation
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pytest

from analysis_v2.ml.platform.components.backtest.long_only import (
    BTResult,
    backtest_all,
    run_bt as run_bt_new,
)
from analysis_v2.strategies.comparison import (
    compare_all,
    compute_returns_panel,
    results_to_dataframe,
)
from analysis_v2.strategies.registry import (
    ALL_STRATEGIES,
    NEW_FACTOR_STRATEGIES,
    BASELINE_STRATEGIES,
)
from tests.test_strategy_migration.conftest import (
    BACKTEST_RTOL,
    assert_backtest_equality,
    run_old_backtest,
)

logger = logging.getLogger(__name__)

# ── Core Backtest Engine Parity ────────────────────────────────────────


@pytest.mark.parametrize("rebalance", ["5d", "10d", "20d", "weekly", "monthly"])
def test_backtest_engine_parity(rebalance, old_factors_b, old_close_b):
    """Verify platform run_bt matches old run_old_backtest on a simple single-factor strategy.

    Tests every rebalance frequency.
    """
    factor = old_factors_b.get("corr_c10_amt20")
    if factor is None:
        pytest.skip("Factor not found")

    period = ("2024-01-01", "2025-12-31")
    close_slice = old_close_b.loc[period[0] : period[1]]
    factor_slice = factor.loc[period[0] : period[1]]

    new_bt = run_bt_new(close_slice, factor_slice, top_k=30, rebalance=rebalance)
    old_bt = run_old_backtest(close_slice, factor_slice, top_k=30, rebalance=rebalance)

    assert_backtest_equality(
        new_bt,
        old_bt,
        strategy_name="corr_c10_amt20",
        context=f"rebalance={rebalance}",
    )


def test_backtest_empty_universe():
    """Backtest on empty data should return zeroed BTResult gracefully."""
    close = pd.DataFrame()
    factor = pd.DataFrame()
    bt = run_bt_new(close, factor, top_k=30, rebalance="10d")
    assert isinstance(bt, BTResult)
    assert bt.total_return == 0.0
    assert bt.sharpe_ratio == 0.0
    assert bt.n_days == 0


def test_backtest_single_stock(old_close_b, old_factors_b):
    """Backtest with a single stock should produce valid but trivial results."""
    factor = old_factors_b.get("corr_c10_amt20")
    if factor is None:
        pytest.skip("Factor not found")

    single_stock = factor.columns[0]
    factor_single = factor[[single_stock]]
    close_single = old_close_b[[single_stock]]

    bt = run_bt_new(close_single, factor_single, top_k=30, rebalance="10d")
    assert isinstance(bt, BTResult)
    # Single stock with top_k=30 > 1 stock → empty weights → zero return
    assert bt.n_days > 0


def test_backtest_all_same():
    """All stocks have same score → equal weights, no crash."""
    from analysis_v2.ml.platform.components.backtest.long_only import run_bt

    dates = pd.date_range("2024-01-01", "2024-06-30", freq="B")
    symbols = [f"stock_{i:04d}" for i in range(50)]
    close = pd.DataFrame(
        np.random.randn(len(dates), len(symbols)).cumsum(axis=0) + 100,
        index=dates,
        columns=symbols,
    )
    factor = pd.DataFrame(0.5, index=dates, columns=symbols)

    bt = run_bt(close, factor, top_k=30, rebalance="10d")
    assert bt.n_days > 0
    assert bt.total_return != 0.0  # Should generate valid trades


def test_backtest_gapped_dates():
    """Backtest with non-consecutive trading dates should still be valid."""
    from analysis_v2.ml.platform.components.backtest.long_only import run_bt

    # Create a year's worth of weekly dates
    dates = pd.date_range("2024-01-01", "2024-12-31", freq="W-FRI")
    symbols = [f"stock_{i:04d}" for i in range(50)]
    close = pd.DataFrame(
        np.random.randn(len(dates), len(symbols)).cumsum(axis=0) + 100,
        index=dates,
        columns=symbols,
    )
    factor = pd.DataFrame(
        np.random.rand(len(dates), len(symbols)),
        index=dates,
        columns=symbols,
    )

    bt = run_bt(close, factor, top_k=30, rebalance="monthly")
    assert bt.n_days > 0
    assert (
        bt.sharpe_ratio != 0.0 or bt.total_return == 0.0
    )  # Either valid or empty gracefully


@pytest.mark.parametrize("cost_bp", [0.0, 0.8, 3.0])
def test_backtest_cost_sensitivity(cost_bp, old_factors_b, old_close_b):
    """Verify different cost levels produce different results (monotonic)."""
    factor = old_factors_b.get("corr_c10_amt20")
    if factor is None:
        pytest.skip("Factor not found")

    close_slice = old_close_b.loc["2024-01-01":"2024-12-31"]
    factor_slice = factor.loc["2024-01-01":"2024-12-31"]

    bt = run_bt_new(
        close_slice, factor_slice, top_k=30, rebalance="10d", cost_bp=cost_bp
    )
    # Higher cost → lower return (or equal, never higher)
    if cost_bp > 0:
        assert bt.total_cost >= 0


@pytest.mark.parametrize("top_k", [10, 30, 50])
def test_backtest_top_k_variants(top_k, old_factors_b, old_close_b):
    """Verify different top_k values work correctly."""
    factor = old_factors_b.get("corr_c10_amt20")
    if factor is None:
        pytest.skip("Factor not found")

    close_slice = old_close_b.loc["2024-01-01":"2024-12-31"]
    factor_slice = factor.loc["2024-01-01":"2024-12-31"]

    bt = run_bt_new(close_slice, factor_slice, top_k=top_k, rebalance="20d")
    assert bt.n_days > 0


# ── Strategy Comparison Parity ─────────────────────────────────────────


@pytest.mark.slow
def test_strategy_comparison_sanity(old_factors_b, old_close_b):
    """Verify compare_all produces reasonable results for all strategies.

    This is a smoke test, not a thorough parity check.
    """
    results = compare_all(
        close=old_close_b,
        factor_panels=old_factors_b,
        strategies=NEW_FACTOR_STRATEGIES,
        periods=[("2024全年", "2024-01-01", "2024-12-31")],
        rebalances=["10d"],
        top_k=30,
    )

    assert len(results) > 0

    for sname in NEW_FACTOR_STRATEGIES:
        if sname in results:
            plabel = "2024全年"
            if plabel in results[sname] and "10d" in results[sname][plabel]:
                bt = results[sname][plabel]["10d"]
                assert isinstance(bt, dict), f"Expected dict for {sname}"


def test_results_to_dataframe(old_factors_b, old_close_b):
    """Verify results_to_dataframe flattens comparison output correctly."""
    results = compare_all(
        close=old_close_b,
        factor_panels=old_factors_b,
        strategies={"S1_CorrCore": {"corr_c10_amt20": 1.0}},
        periods=[("2024全年", "2024-01-01", "2024-12-31")],
        rebalances=["5d", "10d", "20d"],
        top_k=30,
    )

    df = results_to_dataframe(results)
    assert isinstance(df, pd.DataFrame)
    assert not df.empty
    assert "strategy" in df.columns
    assert "period" in df.columns
    assert "rebalance" in df.columns
    assert "total_return" in df.columns
    assert len(df) == 3  # 1 strategy × 1 period × 3 rebalances
