"""Test P2-3: Vectorized KDJ matches reference implementation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.factors._panel_ctx import PanelContext


def _make_ohlcv(n=50):
    """Generate synthetic OHLCV data for testing."""
    np.random.seed(42)
    close = 100 + np.cumsum(np.random.randn(n) * 0.5)
    high = close * (1 + np.random.rand(n) * 0.02)
    low = close * (1 - np.random.rand(n) * 0.02)
    return pd.DataFrame(
        {
            "date": pd.date_range("2026-01-01", periods=n, freq="D"),
            "symbol": ["000001.SZ"] * n,
            "open": close * (1 + np.random.randn(n) * 0.005),
            "high": high,
            "low": low,
            "close": close,
            "volume": np.random.randint(1e6, 1e7, n),
            "amount": np.random.uniform(1e8, 1e9, n),
        }
    )


def _reference_kdj(high, low, close, period=9):
    """Python-loop KDJ matching vectorized implementation (min_periods=1 rolling + init=50 EMA)."""
    n = len(close)
    k = np.full(n, 50.0)
    d = np.full(n, 50.0)

    for i in range(n):
        window_start = max(0, i - period + 1)
        hh = np.max(high[window_start : i + 1])
        ll = np.min(low[window_start : i + 1])
        rsv = (close[i] - ll) / (hh - ll) * 100 if (hh - ll) != 0 else 50.0

        if i > 0:
            k[i] = 2 / 3 * k[i - 1] + 1 / 3 * rsv
            d[i] = 2 / 3 * d[i - 1] + 1 / 3 * k[i]

    j = 3 * k - 2 * d
    return k, d, j


@pytest.fixture
def ohlcv():
    return _make_ohlcv(50)


def test_kdj_shapes(ohlcv):
    """KDJ should produce arrays matching input length."""
    ctx = PanelContext(ohlcv, count=50, symbols=["000001.SZ"])
    k, d, j = ctx.kdj()

    assert len(k) == 50
    assert len(d) == 50
    assert len(j) == 50


def test_kdj_values_match_reference(ohlcv):
    """Vectorized KDJ should match reference Python-loop version."""
    ref_k, ref_d, ref_j = _reference_kdj(
        ohlcv["high"].values,
        ohlcv["low"].values,
        ohlcv["close"].values,
    )

    ctx = PanelContext(ohlcv, count=50, symbols=["000001.SZ"])
    actual_k, actual_d, actual_j = ctx.kdj()

    assert np.allclose(actual_k, ref_k, atol=1e-10), (
        "KDJ K values don't match reference"
    )
    assert np.allclose(actual_d, ref_d, atol=1e-10), (
        "KDJ D values don't match reference"
    )
    assert np.allclose(actual_j, ref_j, atol=1e-10), (
        "KDJ J values don't match reference"
    )


def test_kdj_initial_values():
    """First value should be 50.0 (EMA init with fill)."""
    df = _make_ohlcv(20)
    ctx = PanelContext(df, count=20, symbols=["000001.SZ"])
    k, d, _ = ctx.kdj()

    assert k[0] == 50.0, "k[0] should be 50.0 (initial)"
    assert d[0] == 50.0, "d[0] should be 50.0 (initial)"


def test_kdj_range():
    """KDJ should be in reasonable range (0-100 for K and D)."""
    df = _make_ohlcv(100)
    ctx = PanelContext(df, count=100, symbols=["000001.SZ"])
    k, d, j = ctx.kdj()

    k = k[9:]  # skip initial fill
    d = d[9:]
    j = j[9:]

    assert np.all(k >= 0), f"K below 0: min={k.min()}"
    assert np.all(k <= 100), f"K above 100: max={k.max()}"
    assert np.all(d >= 0), f"D below 0: min={d.min()}"
    assert np.all(d <= 100), f"D above 100: max={d.max()}"
    assert np.all(np.abs(j) < 200), f"J too extreme: [{j.min()}, {j.max()}]"


def test_kdj_no_nan(ohlcv):
    """KDJ should not produce NaN values."""
    ctx = PanelContext(ohlcv, count=50, symbols=["000001.SZ"])
    k, d, j = ctx.kdj()
    assert not np.any(np.isnan(k)), "kdj_k should have no NaN"
    assert not np.any(np.isnan(d)), "kdj_d should have no NaN"
    assert not np.any(np.isnan(j)), "kdj_j should have no NaN"
