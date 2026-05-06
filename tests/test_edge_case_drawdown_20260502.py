"""Edge case tests for risk/drawdown.py module.

This module was completely untested according to test_quality_coverage_audit.md.

Test Angles:
1. 索引异常 - 非日期索引、重复索引、乱序索引、整数索引
2. 除零场景 - 价格为 0 的情况，包括全零、部分零、零点穿插
3. 空数据/极小数据 - 0 行、1 行、2 行数据输入

Run with:
    python -m pytest tests/test_edge_case_drawdown_20260502.py -v
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.backtesting.risk_drawdown import (
    compute_drawdown,
    compute_max_drawdown,
    compute_recovery_time,
    monitor_drawdown_from_prices,
)


# ==============================================================================
# Angle 1: 索引异常 — non-date indexes, duplicate indexes, unsorted indexes
# ==============================================================================

class TestDrawdownIndexAnomalies:
    """Test drawdown functions with pathological index types."""

    def test_compute_max_drawdown_with_duplicate_index(self):
        """BUG: compute_max_drawdown explicitly checks for non-unique index and
        raises ValueError. This is a documented behavior, but test to confirm."""
        prices = pd.Series(
            [100, 105, 103, 108, 106],
            index=[pd.Timestamp("2024-01-01")] * 5  # DUPLICATE INDEX!
        )
        with pytest.raises(ValueError, match="non-unique"):
            compute_max_drawdown(prices)

    def test_compute_drawdown_with_duplicate_index(self):
        """compute_drawdown does NOT check for duplicate index - it just works."""
        prices = pd.Series(
            [100, 105, 103, 108, 106],
            index=[pd.Timestamp("2024-01-01")] * 5
        )
        result = compute_drawdown(prices)
        assert isinstance(result, pd.Series)
        assert len(result) == 5

    def test_integer_index_recovery_time_calculation(self):
        """Recovery days calculation for integer index uses int(index) subtraction."""
        prices = pd.Series(
            [100, 95, 90, 95, 100, 98],
            index=[0, 1, 2, 3, 4, 5]  # INTEGER INDEX
        )
        result = compute_max_drawdown(prices)
        assert result["recovery_days"] == 2  # day 4 - day 2 = 2
        assert result["max_drawdown"] == 0.1  # (100-90)/100

    def test_unsorted_datetime_index(self):
        """What happens if index is not sorted? cummax() still works on values."""
        prices = pd.Series(
            [100, 95, 105, 90, 110],
            index=pd.to_datetime([
                "2024-01-05", "2024-01-03", "2024-01-01", "2024-01-04", "2024-01-02"
            ])  # UNSORTED!
        )
        drawdown = compute_drawdown(prices)
        # cummax is based on order of data, not index order
        assert not drawdown.isna().all()

    def test_non_unique_integer_index_max_drawdown(self):
        """Non-unique integer index also raises in compute_max_drawdown."""
        prices = pd.Series([100, 95, 90], index=[1, 1, 2])
        with pytest.raises(ValueError, match="non-unique"):
            compute_max_drawdown(prices)

    def test_multiindex_input(self):
        """MultiIndex as index - should this work? Test to find out."""
        arrays = [
            ["AAPL", "AAPL", "AAPL"],
            pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"])
        ]
        index = pd.MultiIndex.from_arrays(arrays, names=("symbol", "date"))
        prices = pd.Series([100, 95, 98], index=index)
        # compute_drawdown should still work (just uses values)
        result = compute_drawdown(prices)
        assert isinstance(result, pd.Series)
        # but compute_max_drawdown might fail on index.get_loc()
        with pytest.raises((KeyError, TypeError, ValueError)):
            compute_max_drawdown(prices)


# ==============================================================================
# Angle 2: 除零场景 — price = 0, all zeros, partial zeros
# ==============================================================================

class TestDrawdownZeroPrices:
    """Test drawdown functions with zero price values (division by zero risk)."""

    def test_compute_drawdown_all_zero_prices(self):
        """All zeros: cummax is 0 everywhere, so drawdown should be all NaN."""
        prices = pd.Series([0.0, 0.0, 0.0], index=pd.date_range("2024-01-01", periods=3))
        result = compute_drawdown(prices)
        assert result.isna().all()  # Expected behavior per docstring

    def test_compute_drawdown_partial_zero_prices(self):
        """Zero prices in middle: cummax never drops to zero after first high."""
        prices = pd.Series(
            [100, 95, 0.0, 85, 90],
            index=pd.date_range("2024-01-01", periods=5)
        )
        result = compute_drawdown(prices)
        # The zero day should have drawdown 1.0 (100% down from 100)
        assert not result.isna().all()
        assert result.iloc[2] == 1.0  # (100 - 0) / 100

    def test_compute_drawdown_starts_with_zero(self):
        """Starts with zero, then becomes positive."""
        prices = pd.Series(
            [0.0, 0.0, 50, 55, 52],
            index=pd.date_range("2024-01-01", periods=5)
        )
        result = compute_drawdown(prices)
        # First two days are NaN, then starts computing from 50
        assert result.iloc[0] is pd.NA or pd.isna(result.iloc[0])
        assert not pd.isna(result.iloc[2])

    def test_monitor_drawdown_from_prices_with_zero_series(self):
        """monitor_drawdown_from_prices with all zeros should not crash."""
        prices = pd.Series([0.0, 0.0, 0.0], index=pd.date_range("2024-01-01", periods=3))
        result = monitor_drawdown_from_prices(prices, threshold=0.1)
        assert isinstance(result, dict)
        assert "current_drawdown" in result
        assert pd.isna(result["current_drawdown"])

    def test_compute_max_drawdown_with_zero_interspersed(self):
        """Max drawdown with zeros - should find the 100% drawdown correctly."""
        prices = pd.Series(
            [100, 90, 0.0, 10, 50, 40, 100],
            index=pd.date_range("2024-01-01", periods=7)
        )
        result = compute_max_drawdown(prices)
        assert result["max_drawdown"] == 1.0  # 100% drawdown
        assert result["recovery_days"] == 4  # recovers on day 6

    def test_compute_recovery_time_with_all_zeros(self):
        """compute_recovery_time with all zeros should handle gracefully."""
        prices = pd.Series([0.0, 0.0, 0.0], index=pd.date_range("2024-01-01", periods=3))
        result = compute_recovery_time(prices)
        assert isinstance(result, dict)
        assert "max_recovery_days" in result


# ==============================================================================
# Angle 3: 空数据/极小数据 — 0 rows, 1 row, 2 rows
# ==============================================================================

class TestDrawdownTinyData:
    """Test drawdown functions with minimal input sizes."""

    def test_compute_drawdown_empty_series(self):
        """Empty input returns empty Series."""
        prices = pd.Series(dtype=float)
        result = compute_drawdown(prices)
        assert isinstance(result, pd.Series)
        assert len(result) == 0

    def test_compute_max_drawdown_empty_series(self):
        """Empty input returns default dict."""
        prices = pd.Series(dtype=float)
        result = compute_max_drawdown(prices)
        assert result["max_drawdown"] == 0.0
        assert result["start_date"] is None

    def test_compute_drawdown_single_price(self):
        """Single price: cummax == price, drawdown 0."""
        prices = pd.Series([100.0], index=[pd.Timestamp("2024-01-01")])
        result = compute_drawdown(prices)
        assert len(result) == 1
        assert result.iloc[0] == 0.0

    def test_compute_max_drawdown_single_price(self):
        """Single price - max_drawdown should be 0, no recovery possible."""
        prices = pd.Series([100.0], index=[pd.Timestamp("2024-01-01")])
        result = compute_max_drawdown(prices)
        assert result["max_drawdown"] == 0.0
        assert result["recovery_days"] == 0

    def test_compute_recovery_time_single_price(self):
        """Single price - not in drawdown."""
        prices = pd.Series([100.0], index=[pd.Timestamp("2024-01-01")])
        result = compute_recovery_time(prices)
        assert not result["in_drawdown"]
        assert result["current_recovery_days"] == 0

    def test_two_prices_up(self):
        """Two prices, increasing: no drawdown."""
        prices = pd.Series(
            [100, 105],
            index=pd.date_range("2024-01-01", periods=2)
        )
        dd_result = compute_max_drawdown(prices)
        assert dd_result["max_drawdown"] == 0.0

    def test_two_prices_down(self):
        """Two prices, decreasing: 5% drawdown, no recovery yet."""
        prices = pd.Series(
            [100, 95],
            index=pd.date_range("2024-01-01", periods=2)
        )
        dd_result = compute_max_drawdown(prices)
        assert dd_result["max_drawdown"] == 0.05
        assert dd_result["recovery_days"] == 0  # end is last day

    def test_monitor_drawdown_one_price(self):
        """monitor_drawdown_from_prices with one price."""
        prices = pd.Series([100.0], index=[pd.Timestamp("2024-01-01")])
        result = monitor_drawdown_from_prices(prices, threshold=0.1)
        assert not result["exceeds_threshold"]
        assert result["max_drawdown"] == 0.0

    def test_compute_recovery_time_two_prices_flat(self):
        """Two identical prices - no drawdown state changes."""
        prices = pd.Series(
            [100, 100],
            index=pd.date_range("2024-01-01", periods=2)
        )
        result = compute_recovery_time(prices)
        assert not result["in_drawdown"]
        assert result["max_recovery_days"] == 0
