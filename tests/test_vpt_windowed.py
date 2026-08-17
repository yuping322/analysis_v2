"""Tests for VPT windowed factor (analysis_v2.factors.vpt_windowed)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.factors.base import FactorRegistry
from analysis_v2.factors.vpt_windowed import _compute_vpt_windowed


def _make_panel(dates: int = 60, stocks: int = 10) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create a simple close/volume panel for testing."""
    np.random.seed(42)
    idx = pd.date_range("2026-01-01", periods=dates, freq="B")
    cols = [f"STOCK_{i:04d}" for i in range(stocks)]
    close = pd.DataFrame(
        np.cumprod(1 + np.random.randn(dates, stocks) * 0.02, axis=0),
        index=idx,
        columns=cols,
    )
    volume = pd.DataFrame(
        np.random.randint(1_000_000, 10_000_000, (dates, stocks)),
        index=idx,
        columns=cols,
    )
    return close, volume


class TestVPTCompute:
    def test_output_shape(self):
        close, volume = _make_panel(60, 10)
        result = _compute_vpt_windowed(close, volume, 20)
        assert result.shape == close.shape
        assert not result.isna().all().all()

    def test_output_range(self):
        """After rank(pct=True), values should be in [0, 1]."""
        close, volume = _make_panel(100, 20)
        result = _compute_vpt_windowed(close, volume, 20)
        # After warmup, all values should be in [0, 1]
        tail = result.iloc[30:]
        assert tail.min().min() >= 0.0
        assert tail.max().max() <= 1.0

    def test_rank_distribution(self):
        """Each row should have roughly uniform distribution."""
        close, volume = _make_panel(100, 50)
        result = _compute_vpt_windowed(close, volume, 20)
        row = result.iloc[-1].dropna()
        assert len(row) > 10
        # Values should be spread across [0, 1]
        assert row.min() < 0.2
        assert row.max() > 0.8

    def test_stable_for_small_data(self):
        """Should handle small/different window sizes without error."""
        close, volume = _make_panel(10, 5)
        result = _compute_vpt_windowed(close, volume, 20)
        assert result.shape == close.shape
        assert not result.isna().all().all()

    @pytest.mark.parametrize("window", [10, 15, 20, 25, 60])
    def test_different_windows(self, window):
        close, volume = _make_panel(120, 10)
        result = _compute_vpt_windowed(close, volume, window)
        assert result.shape == close.shape
        # Result should be rank-percentile valued
        assert not result.isna().all().all()

    def test_symmetric_result(self):
        """If close is constant, VPT=0, all identical. Verify shape + pre-warmup fillna."""
        np.random.seed(42)
        idx = pd.date_range("2026-01-01", periods=60, freq="B")
        cols = ["A", "B", "C"]
        close = pd.DataFrame(100.0, index=idx, columns=cols)
        volume = pd.DataFrame(
            np.random.randint(1_000_000, 10_000_000, (60, 3)),
            index=idx,
            columns=cols,
        )
        result = _compute_vpt_windowed(close, volume, 20)
        assert result.shape == (60, 3)
        # Pre-warmup rows (< 20) should be fillna(0.5)
        assert result.iloc[0, 0] == 0.5
        # Post-warmup: all values identical per row
        assert len(result.iloc[-1].unique()) == 1


class TestVPTRegistry:
    def test_registered_in_factorregistry(self):
        """vpt_windowed_20 should be discoverable via FactorRegistry."""
        factor = FactorRegistry.get("vpt_windowed_20")
        assert factor is not None
        assert factor.name == "vpt_windowed_20"

    def test_aliases_registered(self):
        """Aliases should resolve to the canonical name."""
        for alias in ["vpt20", "VPT20", "vpt_20", "VPT_20"]:
            f = FactorRegistry.get(alias)
            assert f is not None, f"Alias '{alias}' not found"
            assert f.name == "vpt_windowed_20"

    def test_all_windows_registered(self):
        """All VPT windows should be in FactorRegistry."""
        for window in [10, 15, 20, 25, 60]:
            name = f"vpt_windowed_{window}"
            f = FactorRegistry.get(name)
            assert f is not None, f"Factor '{name}' not registered"
