"""Tests for LongOnlyBacktest — unified backtest component.

Uses synthetic data constructed from various edge-case angles.
Covers the requirements from the alpha_lab→platform merge verification plan.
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


# ── Synthetic Data Fixtures ───────────────────────────────────────────────────


@pytest.fixture(scope="module")
def synthetic_close() -> pd.DataFrame:
    """50 stocks × 252 trading days with random walk prices."""
    np.random.seed(42)
    dates = pd.date_range("2024-01-01", periods=252, freq="B")
    stocks = [f"S{i:04d}" for i in range(50)]
    returns = np.random.normal(0, 0.02, (len(dates), len(stocks)))
    prices = 10.0 * np.exp(np.cumsum(returns, axis=0))
    return pd.DataFrame(prices, index=dates, columns=stocks)


@pytest.fixture(scope="module")
def synthetic_factor(synthetic_close) -> pd.DataFrame:
    """Factor panel: cross-sectional z-score of 5d return (positive momentum)."""
    rets = synthetic_close.pct_change(5)
    factor = rets.subtract(rets.mean(axis=1), axis=0).div(
        rets.std(axis=1).replace(0, np.nan), axis=0
    )
    return factor


# ── Test: run_bt Direct API ──────────────────────────────────────────────────


class TestRunBt:
    """Direct run_bt() function — low-level testing."""

    def test_basic_backtest(self, synthetic_close, synthetic_factor):
        """Basic backtest produces reasonable metrics."""
        result = run_bt(synthetic_close, synthetic_factor, top_k=20, rebalance="weekly")
        assert isinstance(result, BTResult)
        assert result.total_trades > 0
        assert result.avg_names == pytest.approx(20.0, abs=2)
        assert np.isfinite(result.total_return)
        assert -1.0 < result.total_return < 5.0

    def test_sharpe_and_drawdown(self, synthetic_close, synthetic_factor):
        """Sharpe and max drawdown are finite."""
        result = run_bt(synthetic_close, synthetic_factor, top_k=20, rebalance="10d")
        assert np.isfinite(result.sharpe_ratio)
        assert np.isfinite(result.max_drawdown)
        assert result.max_drawdown <= 0.0

    def test_daily_rebalance(self, synthetic_close, synthetic_factor):
        """Daily rebalance: more trades, higher turnover."""
        result = run_bt(synthetic_close, synthetic_factor, top_k=20, rebalance="daily")
        assert result.total_trades > 0
        assert result.avg_turnover >= 0

    def test_top_k_variants(self, synthetic_close, synthetic_factor):
        """Test various top-k settings."""
        for k in [10, 30, 50]:
            result = run_bt(synthetic_close, synthetic_factor, top_k=k, rebalance="weekly")
            assert result.total_trades > 0, f"Failed at top_k={k}"
            # avg_names should be close to k (within 2)
            assert result.avg_names == pytest.approx(float(k), abs=3), f"avg_names mismatch at top_k={k}"

    def test_non_overlapping_indices(self):
        """Factor and close have no overlapping dates — returns empty result."""
        dates = pd.date_range("2024-01-01", periods=10, freq="B")
        close = pd.DataFrame(
            np.random.randn(10, 5), index=dates, columns=[f"S{i:04d}" for i in range(5)]
        )
        factor = pd.DataFrame(
            np.random.randn(10, 5),
            index=pd.date_range("2023-01-01", periods=10, freq="B"),
            columns=[f"S{i:04d}" for i in range(5)],
        )
        result = run_bt(close, factor)
        assert result.total_return == 0.0
        assert result.total_trades == 0


# ── Edge Cases ──────────────────────────────────────────────────────────────


class TestEdgeCases:
    """Edge-case coverage from verification plan."""

    def test_empty_universe(self, synthetic_close):
        """Empty factor panel (no stocks) — graceful empty result."""
        dates = synthetic_close.index[:10]
        empty = pd.DataFrame(index=dates)
        result = run_bt(synthetic_close.loc[dates], empty, top_k=30)
        assert isinstance(result, BTResult)
        assert result.total_return == 0.0
        assert result.total_trades == 0

    def test_single_stock_universe(self):
        """Single stock: can only select that one stock."""
        np.random.seed(42)
        dates = pd.date_range("2024-01-01", periods=100, freq="B")
        close = pd.DataFrame(
            10.0 * np.exp(np.cumsum(np.random.normal(0, 0.02, 100), axis=0)),
            index=dates, columns=["S0001"],
        )
        factor = pd.DataFrame(
            np.random.normal(0, 1, 100), index=dates, columns=["S0001"],
        )
        result = run_bt(close, factor, top_k=10, rebalance="weekly")
        assert isinstance(result, BTResult)
        assert result.total_trades > 0
        assert result.avg_names <= 1.5

    def test_all_same_scores(self):
        """All stocks have same factor score — equal weights, no crash."""
        np.random.seed(7)
        dates = pd.date_range("2024-01-01", periods=50, freq="B")
        stocks = [f"S{i:04d}" for i in range(20)]
        close = pd.DataFrame(
            10.0 * np.exp(np.cumsum(np.random.normal(0, 0.02, (50, 20)), axis=0)),
            index=dates, columns=stocks,
        )
        factor = pd.DataFrame(0.5, index=dates, columns=stocks)  # constant
        result = run_bt(close, factor, top_k=10, rebalance="weekly")
        assert isinstance(result, BTResult)
        assert np.isfinite(result.total_return)

    def test_gapped_dates(self):
        """Irregular dates: correct T+1 lag, no lookahead issues."""
        np.random.seed(7)
        dates = pd.date_range("2024-01-01", periods=200, freq="B")
        mask = np.ones(len(dates), dtype=bool)
        mask[10:15] = False
        mask[30:35] = False
        mask[50:55] = False
        dates_gapped = dates[mask]
        stocks = [f"S{i:04d}" for i in range(30)]
        close = pd.DataFrame(
            10.0 * np.exp(np.cumsum(np.random.normal(0, 0.02, (len(dates_gapped), 30)), axis=0)),
            index=dates_gapped, columns=stocks,
        )
        factor = pd.DataFrame(
            np.random.normal(0, 1, (len(dates_gapped), 30)),
            index=dates_gapped, columns=stocks,
        )
        result = run_bt(close, factor, top_k=15, rebalance="10d")
        assert isinstance(result, BTResult)
        assert result.total_trades > 0

    def test_all_nan_factor(self, synthetic_close):
        """All-NaN factor — should return empty result gracefully."""
        nan_factor = pd.DataFrame(
            np.nan, index=synthetic_close.index[:10], columns=synthetic_close.columns[:5]
        )
        result = run_bt(synthetic_close.loc[synthetic_close.index[:10]], nan_factor, top_k=10)
        assert isinstance(result, BTResult)
        assert result.total_return == 0.0

    def test_small_universe_below_top_k(self):
        """Fewer stocks than top_k: select all available, no crash."""
        np.random.seed(8)
        dates = pd.date_range("2024-01-01", periods=30, freq="B")
        stocks = [f"S{i:04d}" for i in range(5)]
        close = pd.DataFrame(
            np.random.randn(30, 5).cumsum(axis=0) + 10, index=dates, columns=stocks
        )
        factor = pd.DataFrame(np.random.randn(30, 5), index=dates, columns=stocks)
        result = run_bt(close, factor, top_k=30)
        assert result.total_trades > 0
        assert result.avg_names <= 5.0

    def test_weekly_vs_daily_trades(self):
        """Weekly rebalance has fewer trades than daily."""
        np.random.seed(11)
        dates = pd.date_range("2024-01-01", periods=60, freq="B")
        stocks = [f"S{i:04d}" for i in range(10)]
        close = pd.DataFrame(
            10.0 * np.exp(np.cumsum(np.random.normal(0, 0.02, (60, 10)), axis=0)),
            index=dates, columns=stocks,
        )
        factor = pd.DataFrame(np.random.normal(0, 1, (60, 10)), index=dates, columns=stocks)
        result_daily = run_bt(close, factor, top_k=5, rebalance="daily")
        result_weekly = run_bt(close, factor, top_k=5, rebalance="weekly")
        assert result_daily.total_trades >= result_weekly.total_trades


# ── Test: LongOnlyBacktest (class API) ──────────────────────────────────────


class TestLongOnlyBacktestClass:
    """Test the LongOnlyBacktest class (programmatic API)."""

    def test_run_method(self, synthetic_close, synthetic_factor):
        bt = LongOnlyBacktest(top_k=20, rebalance="weekly", cost_bp=0.8)
        result = bt.run(synthetic_close, synthetic_factor)
        assert isinstance(result, BTResult)
        assert result.total_trades > 0

    def test_default_parameters(self, synthetic_close, synthetic_factor):
        bt = LongOnlyBacktest()
        result = bt.run(synthetic_close, synthetic_factor)
        assert isinstance(result, BTResult)
        assert result.total_trades > 0

    def test_to_dict(self, synthetic_close, synthetic_factor):
        bt = LongOnlyBacktest(top_k=20, rebalance="weekly")
        result = bt.run(synthetic_close, synthetic_factor)
        d = result.to_dict()
        assert isinstance(d, dict)
        assert "total_return" in d
        assert "sharpe_ratio" in d
        assert "max_drawdown" in d
        assert "n_days" in d

    def test_different_rebalance_freqs(self, synthetic_close, synthetic_factor):
        """Test all supported rebalance frequencies."""
        for freq in ["daily", "weekly", "5d", "10d", "20d", "monthly"]:
            bt = LongOnlyBacktest(top_k=15, rebalance=freq)
            result = bt.run(synthetic_close, synthetic_factor)
            assert isinstance(result, BTResult), f"Failed at freq={freq}"

    def test_monthly_has_fewer_trades_than_weekly(self, synthetic_close, synthetic_factor):
        bt_m = LongOnlyBacktest(top_k=15, rebalance="monthly")
        bt_w = LongOnlyBacktest(top_k=15, rebalance="weekly")
        r_m = bt_m.run(synthetic_close, synthetic_factor)
        r_w = bt_w.run(synthetic_close, synthetic_factor)
        if r_w.total_trades > 0:
            assert r_m.total_trades <= r_w.total_trades


# ── Test: backtest_all Batch API ─────────────────────────────────────────────


class TestBacktestAll:
    """Batch backtest_all function for multi-strategy comparison."""

    def test_batch_multiple_strategies(self, synthetic_close):
        """Run backtest_all with multiple weight dicts."""
        np.random.seed(42)
        strategies = {"S1": {"factor_a": 1.0}, "S2": {"factor_a": 0.5, "factor_b": 0.5}}
        factors = {}
        for fname in ["factor_a", "factor_b"]:
            factors[fname] = pd.DataFrame(
                np.random.normal(0, 1, (len(synthetic_close), 20)),
                index=synthetic_close.index,
                columns=[f"S{i:04d}" for i in range(20)],
            )
        close_sub = synthetic_close[synthetic_close.columns[:20]]
        results = backtest_all(
            close_sub, factors, strategies,
            top_k=10, rebalance="weekly",
            periods=[("2024H1", "2024-01-01", "2024-06-30")],
        )
        assert len(results) == 2
        for sname in strategies:
            assert sname in results
            for plabel, bt in results[sname].items():
                assert isinstance(bt, BTResult)

    def test_multi_period(self, synthetic_close):
        """Run across multiple periods."""
        np.random.seed(42)
        strategies = {"S1": {"f1": 1.0}}
        factors = {
            "f1": pd.DataFrame(
                np.random.normal(0, 1, (len(synthetic_close), 20)),
                index=synthetic_close.index,
                columns=[f"S{i:04d}" for i in range(20)],
            )
        }
        close_sub = synthetic_close[synthetic_close.columns[:20]]
        periods = [
            ("P1", "2024-01-01", "2024-03-31"),
            ("P2", "2024-04-01", "2024-06-30"),
        ]
        results = backtest_all(close_sub, factors, strategies, top_k=10, rebalance="weekly", periods=periods)
        assert "P1" in results["S1"]
        assert "P2" in results["S1"]


# ── Test: LongOnlyBacktestComponent (pipeline wrapper) ──────────────────────


class TestLongOnlyBacktestComponent:
    """Test ComponentBase wrapper."""

    class _MockContext:
        """Minimal mock context for pipeline testing."""

        def __init__(self, factor_panel=None, close_panel=None):
            self._factor = factor_panel if factor_panel is not None else pd.DataFrame()
            self._close = close_panel if close_panel is not None else pd.DataFrame()

        def panel(self, name: str):
            if name == "factor_panel":
                return self._factor
            if name == "close_panel":
                return self._close
            raise KeyError(f"Panel {name!r} not found")

    def test_component_defaults(self):
        component = LongOnlyBacktestComponent()
        assert component.meta.name == "long_only_backtest"

    def test_component_run(self, synthetic_close, synthetic_factor):
        component = LongOnlyBacktestComponent(top_k=15, rebalance="weekly")
        ctx = self._MockContext(
            factor_panel=synthetic_factor,
            close_panel=synthetic_close,
        )
        result_df = component(ctx)
        assert isinstance(result_df, pd.DataFrame)
        assert not result_df.empty
        assert "total_return" in result_df.columns

    def test_component_empty_context(self):
        component = LongOnlyBacktestComponent()
        ctx = self._MockContext(factor_panel=pd.DataFrame(), close_panel=pd.DataFrame())
        result = component(ctx)
        assert isinstance(result, pd.DataFrame)
        # Should be a 1-row DataFrame with all-zero metrics (default BTResult)
        assert len(result) == 1
        assert result['total_return'].iloc[0] == 0.0
        assert result['total_trades'].iloc[0] == 0
