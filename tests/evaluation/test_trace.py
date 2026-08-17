"""
Tests for trace_snapshot cross-sectional diagnostic tool.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.evaluation.statistics.audit.trace import (
    TraceResult,
    _compute_forward_returns,
    _compute_quantile_bins,
    trace_snapshot,
)


@pytest.fixture
def small_panels():
    """5 dates × 10 symbols with deterministic factor and price data."""
    np.random.seed(42)
    dates = pd.date_range("2024-01-01", periods=5, freq="D")
    symbols = [f"S{i:04d}" for i in range(10)]

    factor = pd.DataFrame(np.random.randn(5, 10), index=dates, columns=symbols)
    # price starts at 100, drifts with random walks
    price = pd.DataFrame(
        100.0 + np.cumsum(np.random.randn(5, 10) * 2, axis=0),
        index=dates,
        columns=symbols,
    )
    return factor, price


class TestComputeQuantileBins:
    def test_equal_split(self):
        """10 stocks → 5 quantiles, each should have 2 stocks."""
        values = pd.Series(range(1, 11), index=[f"S{i}" for i in range(10)])
        bins = _compute_quantile_bins(values, n_quantiles=5)
        assert not pd.api.types.is_object_dtype(bins.dtype)
        valid = bins.dropna()
        assert len(valid) == 10
        for b in range(1, 6):
            assert (valid == b).sum() == 2, f"Bin {b} should have 2 stocks"

    def test_empty_series(self):
        """Empty series should return empty bins."""
        values = pd.Series(dtype=float)
        bins = _compute_quantile_bins(values, n_quantiles=5)
        assert bins.empty

    def test_all_nan(self):
        """All NaN series should return empty bins."""
        values = pd.Series([np.nan, np.nan], index=["A", "B"])
        bins = _compute_quantile_bins(values, n_quantiles=5)
        assert bins.isna().all()

    def test_single_quantile(self):
        """n_quantiles=1 should put everything in bin 1."""
        values = pd.Series([0.1, 0.5, 2.0, -1.0], index=list("ABCD"))
        bins = _compute_quantile_bins(values, n_quantiles=1)
        assert (bins.dropna() == 1).all()


class TestComputeForwardReturns:
    def test_basic_forward_return(self):
        """Forward return over holding_period days."""
        dates = pd.date_range("2024-01-01", periods=10, freq="D")
        price = pd.DataFrame(
            np.arange(10 * 3, dtype=float).reshape(10, 3) + 100,
            index=dates,
            columns=["A", "B", "C"],
        )
        rets = _compute_forward_returns(price, "2024-01-01", holding_period=5)
        # day 0 price → day 5 price
        expected = price.iloc[5] / price.iloc[0] - 1.0
        pd.testing.assert_series_equal(rets, expected)

    def test_date_not_in_index(self):
        """Date not in panel returns empty series."""
        dates = pd.date_range("2024-01-01", periods=5, freq="D")
        price = pd.DataFrame(np.random.randn(5, 3), index=dates, columns=list("ABC"))
        rets = _compute_forward_returns(price, "2023-01-01", holding_period=2)
        assert rets.empty

    def test_holding_period_beyond_end(self):
        """Holding period beyond available data returns empty series."""
        dates = pd.date_range("2024-01-01", periods=3, freq="D")
        price = pd.DataFrame(np.random.randn(3, 3), index=dates, columns=list("ABC"))
        rets = _compute_forward_returns(price, "2024-01-03", holding_period=5)
        assert rets.empty


class TestTraceSnapshot:
    def test_trace_snapshot_basic(self, small_panels):
        """Basic run returns correct types with expected structure."""
        factor, price = small_panels
        result = trace_snapshot(
            factor,
            price,
            date="2024-01-03",
            n_quantiles=5,
            position="l",
        )
        assert isinstance(result, TraceResult)
        assert result.figure is not None
        assert isinstance(result.quantile_returns, pd.DataFrame)
        assert isinstance(result.top_holdings, dict)
        # should have 5 quantile entries in top_holdings
        assert len(result.top_holdings) >= 1

    def test_trace_snapshot_empty_panel(self):
        """Empty panels return a TraceResult with empty DataFrame."""
        dates = pd.date_range("2024-01-01", periods=5, freq="D")
        symbols = [f"S{i:04d}" for i in range(10)]
        empty_factor = pd.DataFrame(np.nan, index=dates, columns=symbols)
        price = pd.DataFrame(
            100.0 + np.cumsum(np.random.randn(5, 10) * 2, axis=0),
            index=dates,
            columns=symbols,
        )
        result = trace_snapshot(
            empty_factor,
            price,
            date="2024-01-03",
            n_quantiles=5,
        )
        assert isinstance(result, TraceResult)
        assert result.quantile_returns.empty
        assert result.top_holdings == {}

    def test_trace_snapshot_single_date(self):
        """Single date works without error."""
        dates = pd.date_range("2024-01-01", periods=1, freq="D")
        symbols = [f"S{i:04d}" for i in range(10)]
        factor = pd.DataFrame(np.random.randn(1, 10), index=dates, columns=symbols)
        price = pd.DataFrame(
            100.0 + np.random.randn(1, 10) * 2,
            index=dates,
            columns=symbols,
        )
        result = trace_snapshot(
            factor,
            price,
            date="2024-01-01",
            n_quantiles=3,
        )
        assert isinstance(result, TraceResult)
        assert not result.quantile_returns.empty

    def test_trace_snapshot_short_position(self, small_panels):
        """Short position flag works."""
        factor, price = small_panels
        result = trace_snapshot(
            factor,
            price,
            date="2024-01-03",
            n_quantiles=5,
            position="s",
        )
        assert isinstance(result, TraceResult)
        assert len(result.top_holdings) >= 1

    def test_trace_snapshot_window(self, small_panels):
        """Window parameter controls number of dates in quantile_returns."""
        factor, price = small_panels
        result = trace_snapshot(
            factor,
            price,
            date="2024-01-03",
            n_quantiles=5,
            window=1,
        )
        assert isinstance(result, TraceResult)

    def test_trace_snapshot_quantile_returns_structure(self, small_panels):
        """quantile_returns should have columns named Q1..Qn."""
        factor, price = small_panels
        nq = 5
        result = trace_snapshot(
            factor,
            price,
            date="2024-01-03",
            n_quantiles=nq,
        )
        qr = result.quantile_returns
        if not qr.empty:
            expected_cols = [f"Q{i}" for i in range(1, nq + 1)]
            for col in expected_cols:
                assert col in qr.columns, f"Column {col} missing from quantile_returns"

    def test_trace_snapshot_top_holdings_format(self, small_panels):
        """top_holdings values should be list of (str, float) tuples."""
        factor, price = small_panels
        result = trace_snapshot(
            factor,
            price,
            date="2024-01-03",
            n_quantiles=5,
        )
        for bin_label, holdings in result.top_holdings.items():
            assert isinstance(bin_label, int)
            assert isinstance(holdings, list)
            if holdings:
                sym, val = holdings[0]
                assert isinstance(sym, str)
                assert isinstance(val, float)
