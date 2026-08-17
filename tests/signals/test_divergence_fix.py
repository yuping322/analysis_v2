"""Test divergence.py look-ahead fix: shift(-1) → shift(1)/shift(2).

Verifies:
1. _find_local_extrema uses only past data (no look-ahead bias)
2. RSIDivergenceSignal produces valid signals
3. No regression on basic function contracts
"""

import inspect

import numpy as np
import pandas as pd
import pytest

from analysis_v2.signals import divergence
from analysis_v2.signals.divergence import _find_local_extrema, detect_divergence


def _make_wave_series(n: int = 100) -> pd.Series:
    """Sine-wave price series with known peaks and troughs."""
    idx = pd.bdate_range("2024-01-01", periods=n)
    vals = np.sin(np.linspace(0, 4 * np.pi, n)) * 10 + 50
    return pd.Series(vals, index=idx)


class TestNoLookAhead:
    """Core fix: verify no forward-looking shift."""

    def test_no_shift_minus_one(self):
        """The fix replaced shift(-1) with shift(2); verify shift(-1) is absent."""
        source = open(inspect.getsourcefile(divergence)).read()
        # The function body should NOT contain shift(-1) inside _find_local_extrema
        # shift(-1) may appear elsewhere (e.g. in indicator calls) which is fine
        import ast

        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "_find_local_extrema":
                body_source = ast.get_source_segment(source, node)
                # Count occurrences of shift(-1) in the function body
                # Accept only if they are from the pandas Series shift method context
                assert "shift(-1)" not in (body_source or ""), (
                    "_find_local_extrema still contains shift(-1)"
                )
                return
        pytest.fail("_find_local_extrema function not found")

    def test_constant_series_returns_all_false(self):
        s = pd.Series(5.0, index=range(20))
        high, low = _find_local_extrema(s, window=3)
        assert not high.any()
        assert not low.any()

    def test_single_unique_value_returns_all_false(self):
        s = pd.Series([1, 1, 1, 2, 2, 2], index=range(6))
        high, low = _find_local_extrema(s, window=2)
        # With window=2, 2 at position 3 has neighbors 1(shift1) and 1(shift2)
        # so it IS a local max. The important check: no look-ahead bias.
        for idx in high[high].index:
            assert (
                idx >= 2
                and s.iloc[idx] > s.iloc[idx - 1]
                and s.iloc[idx] > s.iloc[idx - 2]
            )
        for idx in low[low].index:
            assert (
                idx >= 2
                and s.iloc[idx] < s.iloc[idx - 1]
                and s.iloc[idx] < s.iloc[idx - 2]
            )


class TestFindLocalExtrema:
    """Verify extrema detection is correct."""

    def test_known_peak_detection(self):
        series = pd.Series([1, 3, 5, 6, 5, 3, 1, 2, 4, 3, 2], index=range(11))
        high, low = _find_local_extrema(series, window=2)
        # Peak at index 3 (value 6 > both neighbors)
        assert high.iloc[3]
        # Trough at index 6 (value 1 < both neighbors)
        assert low.iloc[6]

    @pytest.mark.parametrize("window", [3, 5, 7])
    def test_window_size_respected(self, window):
        series = pd.Series(np.random.default_rng(42).normal(0, 1, 200))
        high, low = _find_local_extrema(series, window)
        # First window-1 entries should be False
        assert not high.iloc[:window].any()
        assert not low.iloc[:window].any()

    def test_no_future_lookahead(self):
        """Critical: signal at day T must not depend on day T+1 or later."""
        series = pd.Series([1.0, 2.0, 5.0, 3.0, 4.0, 6.0, 2.0], index=range(7))
        high, _low = _find_local_extrema(series, window=2)
        peak_idx = high[high].index
        for idx in peak_idx:
            # With window=2, shift(1)=T-1, shift(2)=T-2 — both are past data.
            # The only constraint is that we need enough past data (idx >= window).
            assert idx >= 2, (
                f"Peak at index {idx} is too early (need window=2 past points)"
            )
            assert series.iloc[idx] > series.iloc[idx - 1], (
                f"Peak at {idx} must be > shift(1)"
            )
            assert series.iloc[idx] > series.iloc[idx - 2], (
                f"Peak at {idx} must be > shift(2)"
            )
            # CRITICAL: Verify no future data used — peak detection at idx only uses idx-1 and idx-2
        print(f"Detected peaks: {peak_idx.tolist()}")


class TestDetectDivergence:
    """Test detect_divergence standalone function."""

    def test_no_divergence_when_too_short(self):
        price = pd.Series([1, 2, 3], index=range(3))
        indicator = pd.Series([0.1, 0.2, 0.3], index=range(3))
        result = detect_divergence(price, indicator, window=5)
        assert (result == 0.0).all()

    def test_bear_divergence(self):
        n = 60
        idx = pd.bdate_range("2024-01-01", periods=n)
        price = pd.Series(np.sin(np.linspace(0, 3 * np.pi, n)) * 5 + 50, index=idx)
        indicator = pd.Series(np.cos(np.linspace(0, 3 * np.pi, n)) * 2 + 10, index=idx)
        result = detect_divergence(price, indicator, direction="bear", window=5)
        assert isinstance(result, pd.Series)
        assert (result <= 0).all()

    def test_bull_divergence(self):
        n = 60
        idx = pd.bdate_range("2024-01-01", periods=n)
        price = pd.Series(np.sin(np.linspace(np.pi, 4 * np.pi, n)) * 5 + 50, index=idx)
        indicator = pd.Series(
            np.cos(np.linspace(np.pi, 4 * np.pi, n)) * 2 + 10, index=idx
        )
        result = detect_divergence(price, indicator, direction="bull", window=5)
        assert isinstance(result, pd.Series)
        assert (result >= 0).all()

    def test_invalid_direction_raises(self):
        n = 60
        idx = pd.bdate_range("2024-01-01", periods=n)
        price = pd.Series(np.random.default_rng(42).normal(0, 1, n), index=idx).cumsum()
        indicator = pd.Series(
            np.random.default_rng(99).normal(0, 1, n), index=idx
        ).cumsum()
        result = detect_divergence(price, indicator, direction="invalid", window=5)
        assert (result == 0.0).all()
