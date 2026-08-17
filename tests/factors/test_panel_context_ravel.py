"""Tests for _panel_ctx.py fin() 2D array ravel fix.

The fix: fin() method now ravels 2D arrays that may come from empty multi-column
financial data, preventing downstream broadcast errors like "(0,3) vs (0,)".
"""

import numpy as np
import pandas as pd
import pytest


class TestFinRavel:
    """fin() should return 1D array even when cache contains 2D."""

    def test_fin_2d_ravel(self):
        """2D cached array should be raveled to 1D."""
        from analysis_v2.factors._panel_ctx import PanelContext

        dates = pd.date_range("2024-01-01", periods=10, freq="B")
        daily = pd.DataFrame(
            np.random.randn(10, 2),
            index=dates,
            columns=["close", "volume"],
        )
        ctx = PanelContext(daily=daily)
        # Manually inject a 2D array into cache (simulating empty multi-col fin data)
        ctx._fin_cache["test_2d"] = np.zeros((0, 3), dtype=float)
        result = ctx.fin("test_2d")
        assert result.ndim == 1, f"Expected 1D array, got {result.ndim}D"
        assert len(result) == 0, "Ravel of (0,3) should be length 0"

    def test_fin_unknown_name_returns_nan(self):
        """Unknown financial item should return NaN-filled array."""
        from analysis_v2.factors._panel_ctx import PanelContext

        dates = pd.date_range("2024-01-01", periods=10, freq="B")
        daily = pd.DataFrame(
            np.random.randn(10, 2),
            index=dates,
            columns=["close", "volume"],
        )
        ctx = PanelContext(daily=daily)
        result = ctx.fin("nonexistent")
        assert result.ndim == 1
        assert len(result) == 10, "Should match daily length"
        assert np.all(np.isnan(result)), "Unknown fin should be all NaN"

    def test_fin_1d_unchanged(self):
        """1D array should pass through unchanged."""
        from analysis_v2.factors._panel_ctx import PanelContext

        dates = pd.date_range("2024-01-01", periods=10, freq="B")
        daily = pd.DataFrame(
            np.random.randn(10, 2),
            index=dates,
            columns=["close", "volume"],
        )
        ctx = PanelContext(daily=daily)
        arr = np.random.randn(10)
        ctx._fin_cache["test_1d"] = arr
        result = ctx.fin("test_1d")
        assert result.ndim == 1
        np.testing.assert_array_equal(result, arr)

    def test_fin_2d_1xN_ravel(self):
        """2D array with shape (1, N) should be raveled to 1D."""
        from analysis_v2.factors._panel_ctx import PanelContext

        dates = pd.date_range("2024-01-01", periods=10, freq="B")
        daily = pd.DataFrame(
            np.random.randn(10, 2),
            index=dates,
            columns=["close", "volume"],
        )
        ctx = PanelContext(daily=daily)
        arr = np.full((1, 3), np.nan)
        ctx._fin_cache["test_2d_single"] = arr
        result = ctx.fin("test_2d_single")
        assert result.ndim == 1
        assert len(result) == 3

    def test_fin_ttm_no_crash(self):
        """fin_ttm should not crash when called."""
        from analysis_v2.factors._panel_ctx import PanelContext

        dates = pd.date_range("2024-01-01", periods=10, freq="B")
        daily = pd.DataFrame(
            np.random.randn(10, 2),
            index=dates,
            columns=["close", "volume"],
        )
        ctx = PanelContext(daily=daily)
        result = ctx.fin_ttm("nonexistent")
        assert isinstance(result, np.ndarray)
