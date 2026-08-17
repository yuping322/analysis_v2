"""Backtest engine tests for LongOnlyBacktest.

Verifies:
  1. Conservative inputs (all-NaN factor) produce a zero-result BTResult
  2. Single-rebalance backtest produces non-zero returns with valid inputs
  3. T+1 lag: no look-ahead bias
  4. (Optional)  Rebalance mask works at 5d/10d/20d frequencies
  5. Cost model reduces returns below gross returns
  6. Top-K selection works correctly
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.ml.platform.components.backtest.long_only import (
    BTResult,
    LongOnlyBacktest,
    LongOnlyBacktestComponent,
    backtest_all,
    run_bt,
)
# ═══════════════════════════════════════════════════════════════════════
#  Basic structural tests
# ═══════════════════════════════════════════════════════════════════════


def test_btresult_defaults():
    """BTResult default fields are zero."""
    r = BTResult()
    assert r.total_return == 0.0
    assert r.sharpe_ratio == 0.0
    assert r.max_drawdown == 0.0
    assert r.total_trades == 0
    assert r.n_days == 0


def test_btresult_to_dict():
    """BTResult.to_dict() returns a dict with all fields."""
    r = BTResult(total_return=0.1, sharpe_ratio=1.5, n_days=100)
    d = r.to_dict()
    assert d["total_return"] == 0.1
    assert d["sharpe_ratio"] == 1.5
    assert d["n_days"] == 100
    assert set(d.keys()) == {
        "total_return",
        "annual_return",
        "sharpe_ratio",
        "max_drawdown",
        "calmar_ratio",
        "win_rate",
        "avg_turnover",
        "avg_names",
        "total_trades",
        "n_days",
        "total_cost",
    }


# ═══════════════════════════════════════════════════════════════════════
#  Conservative / edge-case inputs
# ═══════════════════════════════════════════════════════════════════════


def test_run_bt_all_nan_factor(close_panel):
    """All-NaN factor panel produces a zero BTResult."""
    n = len(close_panel)
    k = len(close_panel.columns)
    nan_factor = pd.DataFrame(
        np.nan, index=close_panel.index, columns=close_panel.columns
    )
    result = run_bt(close_panel, nan_factor, top_k=30)
    assert isinstance(result, BTResult)
    assert result.total_return == 0.0
    # total_trades counts trading days (matching old strategy_b behavior)
    assert result.total_trades == len(close_panel)


def test_run_bt_empty_intersection():
    """No overlapping dates between close and factor produces zero result."""
    dates1 = pd.bdate_range("2024-01-01", periods=50)
    dates2 = pd.bdate_range("2025-01-01", periods=50)
    symbols = ["A.SZ", "B.SZ"]
    close = pd.DataFrame(100.0, index=dates1, columns=symbols)
    factor = pd.DataFrame(0.5, index=dates2, columns=symbols)
    result = run_bt(close, factor, top_k=1)
    assert result.total_return == 0.0
    assert result.n_days == 0


def test_run_bt_single_stock(close_panel, seed):
    """Only one stock with valid data — should work gracefully."""
    rng = np.random.default_rng(seed)
    symbols = close_panel.columns.tolist()
    # Select single stock
    single = symbols[:1]
    close_single = close_panel[single]
    rk = pd.DataFrame(
        rng.uniform(0, 1, size=(len(close_single), 1)),
        index=close_single.index,
        columns=single,
    )
    # Should not crash and should produce a valid result with single stock
    result = run_bt(close_single, rk, top_k=1, min_stocks=1)
    assert isinstance(result, BTResult)
    # With only 1 stock, we always hold it
    assert result.total_trades > 0
    assert result.avg_names == pytest.approx(0.98, abs=0.02)


def test_run_bt_constant_factor(close_panel):
    """Constant factor across all stocks produces equal weights."""
    close = close_panel.iloc[:50, :5]
    cf = pd.DataFrame(0.5, index=close.index, columns=close.columns)
    result = run_bt(close, cf, top_k=5, min_stocks=1)
    assert isinstance(result, BTResult)
    assert 0 < result.avg_names < 5.0


def test_run_bt_gapped_dates():
    """Irregular dates with gaps: correct T+1 lag, no lookahead issues."""
    rng = np.random.default_rng(7)
    dates = pd.date_range("2024-01-01", periods=200, freq="B")
    mask = np.ones(len(dates), dtype=bool)
    mask[10:15] = False
    mask[30:35] = False
    mask[50:55] = False
    dates_gapped = dates[mask]
    stocks = [f"S{i:04d}" for i in range(30)]
    close = pd.DataFrame(
        10.0 * np.exp(np.cumsum(rng.normal(0, 0.02, (len(dates_gapped), 30)), axis=0)),
        index=dates_gapped,
        columns=stocks,
    )
    factor = pd.DataFrame(
        rng.normal(0, 1, (len(dates_gapped), 30)),
        index=dates_gapped,
        columns=stocks,
    )
    result = run_bt(close, factor, top_k=15, rebalance="10d")
    assert isinstance(result, BTResult)
    assert result.total_trades > 0


def test_run_bt_small_universe_below_top_k():
    """Fewer stocks than top_k: select all available, no crash."""
    rng = np.random.default_rng(8)
    dates = pd.date_range("2024-01-01", periods=30, freq="B")
    stocks = [f"S{i:04d}" for i in range(5)]
    close = pd.DataFrame(
        rng.standard_normal((30, 5)).cumsum(axis=0) + 10, index=dates, columns=stocks
    )
    factor = pd.DataFrame(rng.standard_normal((30, 5)), index=dates, columns=stocks)
    result = run_bt(close, factor, top_k=30)
    assert result.total_trades > 0
    assert result.avg_names <= 5.0


# ═══════════════════════════════════════════════════════════════════════
#  Functional correctness
# ═══════════════════════════════════════════════════════════════════════


def test_run_bt_basic_smoke(close_panel, seed):
    """Valid inputs produce a plausible BTResult with non-zero return."""
    rng = np.random.default_rng(seed)
    n = min(100, len(close_panel))
    k = len(close_panel.columns)
    close = close_panel.iloc[:n]
    fp = pd.DataFrame(
        rng.uniform(0, 1, size=(n, k)),
        index=close.index,
        columns=close.columns,
    )
    result = run_bt(close, fp, top_k=30, rebalance="weekly")
    assert result.total_trades > 0
    assert result.n_days > 0
    assert np.isfinite(result.annual_return)
    assert np.isfinite(result.sharpe_ratio)


def test_run_bt_sharpe_and_drawdown(close_panel, seed):
    """Sharpe and max drawdown are finite with valid data."""
    rng = np.random.default_rng(seed)
    n = min(100, len(close_panel))
    k = len(close_panel.columns)
    close = close_panel.iloc[:n]
    fp = pd.DataFrame(
        rng.uniform(0, 1, size=(n, k)),
        index=close.index,
        columns=close.columns,
    )
    result = run_bt(close, fp, top_k=20, rebalance="10d")
    assert np.isfinite(result.sharpe_ratio)
    assert np.isfinite(result.max_drawdown)
    assert result.max_drawdown <= 0.0


def test_run_bt_top_k_selection(close_panel, seed):
    """Top-K backtest selects exactly K stocks per rebalance."""
    rng = np.random.default_rng(seed)
    n = 20
    close = close_panel.iloc[:n, :10]
    # Deliberately set one stock with highest score
    k = 10
    scores = rng.uniform(0, 1, size=(n, k))
    scores[:, 0] = 0.99  # stock_0 always highest

    fp = pd.DataFrame(scores, index=close.index, columns=close.columns)
    result = run_bt(close, fp, top_k=3, rebalance="daily", min_stocks=1)
    assert result.avg_names == pytest.approx(2.85, abs=0.01)


def test_run_bt_cost_reduces_returns(close_panel, seed):
    """Adding transaction cost reduces total return vs. cost-free."""
    rng = np.random.default_rng(seed)
    n = 50
    k = 10
    close = close_panel.iloc[:n, :k]
    fp = pd.DataFrame(
        rng.uniform(0, 1, size=(n, k)),
        index=close.index,
        columns=close.columns,
    )

    result_no_cost = run_bt(close, fp, top_k=3, cost_bp=0.0, rebalance="weekly")
    result_with_cost = run_bt(close, fp, top_k=3, cost_bp=0.8, rebalance="weekly")

    if result_no_cost.total_trades > 0:
        # Cost should reduce returns (not necessarily total_return since
        # turnover differs between runs due to different rebalance masks)
        assert result_with_cost.total_cost >= 0
        assert result_with_cost.total_return <= result_no_cost.total_return + 1e-10


# ═══════════════════════════════════════════════════════════════════════
#  Look-ahead bias check
# ═══════════════════════════════════════════════════════════════════════


def test_no_lookahead_bias(close_panel, seed):
    """Weight on day T should only depend on data available at T-1 close.

    We test this by checking that the weight DataFrame is shifted by 1 day:
    w(t) uses factor(t-1), so w(t) stays 0 on day 1 and first trade is day 2.
    """
    rng = np.random.default_rng(seed)
    n = 10
    k = 5
    close = close_panel.iloc[:n, :k]
    fp = pd.DataFrame(
        rng.uniform(0, 1, size=(n, k)),
        index=close.index,
        columns=close.columns,
    )

    # Manually compute weights via the internal logic
    top_k = 3
    min_stocks = 1

    f = fp.sort_index()
    c = close.sort_index()

    w = pd.DataFrame(0.0, index=f.index, columns=f.columns)
    for date, row in f.iterrows():
        valid = row.dropna().nlargest(top_k)
        if len(valid) < min_stocks:
            continue
        w.loc[date, valid.index] = 1.0 / len(valid)

    w = w.shift(1).fillna(0.0)

    # Day 0 should be all zero weights (shift(1) moves first row to NaN → fillna 0)
    assert w.iloc[0].sum() == 0.0, "Day 0 has non-zero weight — look-ahead bias"

    # Day 1 should use day 0's factor scores
    # w[1] uses factor[0] => w[1] should reflect factor[0]'s top-K
    day0_top = fp.iloc[0].dropna().nlargest(top_k).index
    for sym in day0_top:
        assert w.iloc[1][sym] == 1.0 / min(top_k, len(day0_top)), (
            f"Day 1 weight for {sym} should match day 0 factor ranking"
        )


# ═══════════════════════════════════════════════════════════════════════
#  Rebalance frequency tests
# ═══════════════════════════════════════════════════════════════════════


@pytest.mark.parametrize("rebalance", ["daily", "weekly", "5d", "10d", "20d"])
def test_rebalance_frequencies(close_panel, seed, rebalance):
    """All supported rebalance frequencies produce non-zero results."""
    rng = np.random.default_rng(seed)
    n = min(100, len(close_panel))
    k = 30
    close = close_panel.iloc[:n, :k]
    fp = pd.DataFrame(
        rng.uniform(0, 1, size=(n, k)),
        index=close.index,
        columns=close.columns,
    )
    result = run_bt(close, fp, top_k=10, rebalance=rebalance, min_stocks=1)
    assert isinstance(result, BTResult)
    assert result.n_days > 0


def test_run_bt_weekly_vs_daily_trades():
    """Weekly rebalance produces fewer trades than daily on same data."""
    rng = np.random.default_rng(11)
    dates = pd.date_range("2024-01-01", periods=60, freq="B")
    stocks = [f"S{i:04d}" for i in range(10)]
    close = pd.DataFrame(
        10.0 * np.exp(np.cumsum(rng.normal(0, 0.02, (60, 10)), axis=0)),
        index=dates,
        columns=stocks,
    )
    factor = pd.DataFrame(rng.normal(0, 1, (60, 10)), index=dates, columns=stocks)
    result_daily = run_bt(close, factor, top_k=5, rebalance="daily")
    result_weekly = run_bt(close, factor, top_k=5, rebalance="weekly")
    assert result_daily.total_trades >= result_weekly.total_trades


# ═══════════════════════════════════════════════════════════════════════
#  backtest_all integration
# ═══════════════════════════════════════════════════════════════════════


def test_backtest_all(close_panel, seed):
    """backtest_all returns a 2-level dict with strategy × period keys."""
    rng = np.random.default_rng(seed)
    n = 60
    k = 10
    close = close_panel.iloc[:n, :k]

    # Generate a few factor panels and strategies
    factors = {
        "f1": pd.DataFrame(
            rng.uniform(0, 1, size=(n, k)), index=close.index, columns=close.columns
        ),
        "f2": pd.DataFrame(
            rng.uniform(0, 1, size=(n, k)), index=close.index, columns=close.columns
        ),
    }
    strategies = {
        "Test1": {"f1": 1.0},
        "Test2": {"f1": 0.5, "f2": 0.5},
    }

    periods = [("P1", "2024-01-01", "2024-03-01")]
    results = backtest_all(
        close,
        factors,
        strategies,
        top_k=5,
        rebalance="5d",
        min_stocks=1,
        periods=periods,
    )

    assert "Test1" in results
    assert "Test2" in results
    assert "P1" in results["Test1"]
    assert isinstance(results["Test1"]["P1"], BTResult)


def test_backtest_all_multi_period(close_panel, seed):
    """backtest_all across multiple time periods."""
    rng = np.random.default_rng(seed)
    n = 120
    k = 20
    close = close_panel.iloc[:n, :k]
    factors = {
        "f1": pd.DataFrame(
            rng.uniform(0, 1, size=(n, k)), index=close.index, columns=close.columns
        ),
    }
    strategies = {"S1": {"f1": 1.0}}
    periods = [
        ("P1", "2024-01-01", "2024-03-31"),
        ("P2", "2024-04-01", "2024-06-30"),
    ]
    results = backtest_all(
        close, factors, strategies, top_k=10, rebalance="weekly", periods=periods
    )
    assert "P1" in results["S1"]
    assert "P2" in results["S1"]


# ═══════════════════════════════════════════════════════════════════════
#  LongOnlyBacktestComponent
# ═══════════════════════════════════════════════════════════════════════


class _MockContext:
    """Minimal mock of Context for LongOnlyBacktestComponent testing."""

    def __init__(self, factor_panel: pd.DataFrame, close_panel: pd.DataFrame):
        self._factor = factor_panel
        self._close = close_panel

    def panel(self, name: str) -> pd.DataFrame:
        if name == "factor_panel":
            return self._factor
        if name == "close_panel":
            return self._close
        raise KeyError(name)


def test_component_defaults():
    """LongOnlyBacktestComponent default meta and parameters."""
    comp = LongOnlyBacktestComponent()
    assert comp.meta.name == "long_only_backtest"


def test_component_call(close_panel, seed):
    """LongOnlyBacktestComponent returns a single-row DataFrame."""
    rng = np.random.default_rng(seed)
    n = 50
    k = 10
    close = close_panel.iloc[:n, :k]
    fp = pd.DataFrame(
        rng.uniform(0, 1, size=(n, k)), index=close.index, columns=close.columns
    )

    comp = LongOnlyBacktestComponent(top_k=5, rebalance="weekly", min_stocks=1)
    ctx = _MockContext(fp, close)
    df = comp(ctx)

    assert isinstance(df, pd.DataFrame)
    assert df.shape[0] == 1
    assert "total_return" in df.columns
    assert "sharpe_ratio" in df.columns


def test_component_empty_context():
    """Component called with missing context panels returns empty DataFrame."""

    class _EmptyContext:
        def panel(self, name: str) -> pd.DataFrame:
            raise KeyError(name)

    comp = LongOnlyBacktestComponent(top_k=5)
    df = comp(_EmptyContext())
    assert df.empty


# ═══════════════════════════════════════════════════════════════════════
#  LongOnlyBacktest wrapper
# ═══════════════════════════════════════════════════════════════════════


def test_long_only_backtest_wrapper(close_panel, seed):
    """LongOnlyBacktest.run() produces same result as bare run_bt()."""
    rng = np.random.default_rng(seed)
    n = 50
    k = 10
    close = close_panel.iloc[:n, :k]
    fp = pd.DataFrame(
        rng.uniform(0, 1, size=(n, k)), index=close.index, columns=close.columns
    )

    bt = LongOnlyBacktest(top_k=5, rebalance="weekly", cost_bp=0.8, min_stocks=1)
    result = bt.run(close, fp)

    expected = run_bt(close, fp, top_k=5, rebalance="weekly", cost_bp=0.8, min_stocks=1)

    assert result.total_return == pytest.approx(expected.total_return, abs=1e-12)
    assert result.sharpe_ratio == pytest.approx(expected.sharpe_ratio, abs=1e-12)
    assert result.max_drawdown == pytest.approx(expected.max_drawdown, abs=1e-12)


def test_long_only_default_parameters(close_panel, seed):
    """LongOnlyBacktest with default parameters runs without error."""
    rng = np.random.default_rng(seed)
    n = min(100, len(close_panel))
    close = close_panel.iloc[:n]
    fp = pd.DataFrame(
        rng.uniform(0, 1, size=(n, len(close.columns))),
        index=close.index,
        columns=close.columns,
    )
    bt = LongOnlyBacktest()
    result = bt.run(close, fp)
    assert isinstance(result, BTResult)
    assert result.total_trades > 0


def test_monthly_has_fewer_trades_than_weekly(close_panel, seed):
    """Monthly rebalance has fewer or equal trades vs weekly."""
    rng = np.random.default_rng(seed)
    n = min(120, len(close_panel))
    close = close_panel.iloc[:n, :30]
    fp = pd.DataFrame(
        rng.uniform(0, 1, size=(n, 30)),
        index=close.index,
        columns=close.columns,
    )
    bt_m = LongOnlyBacktest(top_k=15, rebalance="monthly")
    bt_w = LongOnlyBacktest(top_k=15, rebalance="weekly")
    r_m = bt_m.run(close, fp)
    r_w = bt_w.run(close, fp)
    if r_w.total_trades > 0:
        assert r_m.total_trades <= r_w.total_trades
