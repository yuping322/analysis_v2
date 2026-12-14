"""Tests for ETF beta score factor (analysis_v2.factors.etf_beta_score)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.factors.base import FactorRegistry
from analysis_v2.factors.etf_beta_score import (
    compute_etf_vol_rank,
    compute_etf_trend_r2,
    compute_etf_composite,
)


def _make_panel(dates: int = 60, stocks: int = 10) -> pd.DataFrame:
    """Create a simple close panel for testing ETF scores."""
    np.random.seed(42)
    idx = pd.date_range("2026-01-01", periods=dates, freq="B")
    cols = [f"ETF_{i:04d}" for i in range(stocks)]
    return pd.DataFrame(
        np.cumprod(1 + np.random.randn(dates, stocks) * 0.01, axis=0),
        index=idx,
        columns=cols,
    )


class TestETFVolRank:
    def test_output_shape(self):
        close = _make_panel(60, 10)
        result = compute_etf_vol_rank(close)
        assert result.shape == close.shape

    def test_output_range(self):
        """Vol rank should be in [0, 1] (ascending=False, so lower vol = higher rank)."""
        close = _make_panel(100, 10)
        result = compute_etf_vol_rank(close)
        tail = result.iloc[30:]
        assert tail.min().min() >= 0.0
        assert tail.max().max() <= 1.0

    def test_lower_vol_higher_rank(self):
        """ETF with lower volatility should have higher rank."""
        idx = pd.date_range("2026-01-01", periods=40, freq="B")
        cols = ["LOW_VOL", "HIGH_VOL"]
        low = 100.0 + np.cumsum(np.random.randn(40) * 0.2)
        high = 100.0 + np.cumsum(np.random.randn(40) * 1.0)
        close = pd.DataFrame({"LOW_VOL": low, "HIGH_VOL": high}, index=idx)
        result = compute_etf_vol_rank(close)
        last = result.iloc[-1]
        assert last["LOW_VOL"] > last["HIGH_VOL"], "Low vol ETF should rank higher"


class TestETFTrendR2:
    def test_output_shape(self):
        close = _make_panel(60, 10)
        result = compute_etf_trend_r2(close)
        assert result.shape == close.shape

    def test_uptrend_ranks_higher(self):
        """Steady uptrend should rank higher than choppy series; zero-variance flat stays NaN."""
        rng = np.random.default_rng(42)
        idx = pd.date_range("2026-01-01", periods=40, freq="B")
        trend = 100.0 + np.arange(40, dtype=float) * 0.5
        noise = rng.normal(0.0, 0.1, 40)
        choppy = 100.0 + np.cumsum(rng.normal(0.0, 1.5, 40))
        flat = np.full(40, 100.0)
        close = pd.DataFrame(
            {"UPTREND": trend + noise, "CHOPPY": choppy, "FLAT": flat}, index=idx
        )
        result = compute_etf_trend_r2(close)
        last = result.iloc[-1]
        assert last["UPTREND"] > last["CHOPPY"], "Uptrend ETF should rank higher than choppy ETF"
        assert pd.isna(last["FLAT"]), "Zero-variance flat ETF should remain NaN (no fillna(0) bias)"


class TestETFComposite:
    def test_output_shape(self):
        close = _make_panel(60, 10)
        result = compute_etf_composite(close)
        assert result.shape == close.shape

    def test_output_range(self):
        close = _make_panel(100, 10)
        result = compute_etf_composite(close)
        tail = result.iloc[30:]
        assert tail.min().min() >= 0.0
        assert tail.max().max() <= 1.0


class TestETFRegistry:
    def test_etf_vol_trnd_score_registered(self):
        """etf_vol_trnd_score should be discoverable via FactorRegistry."""
        factor = FactorRegistry.get("etf_vol_trnd_score")
        assert factor is not None
        assert factor.name == "etf_vol_trnd_score"

    def test_aliases_registered(self):
        """Aliases should resolve to the canonical name."""
        for alias in ["ETF_VOL_TRND", "etf_beta_score"]:
            f = FactorRegistry.get(alias)
            assert f is not None, f"Alias '{alias}' not found"
            assert f.name == "etf_vol_trnd_score"

    def test_sub_components_registered(self):
        """etf_vol_rank and etf_trend_r2 should be in FactorRegistry."""
        for name in ["etf_vol_rank", "etf_trend_r2"]:
            f = FactorRegistry.get(name)
            assert f is not None, f"Factor '{name}' not registered"
            assert f.name == name
