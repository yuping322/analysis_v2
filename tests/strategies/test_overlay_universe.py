"""UniverseOverlay smoke tests.

Verifies:
  - No-op when no universe_filter configured
  - No-op (with warning) when no universe_provider in context
  - Filters symbols when provider available
"""

from __future__ import annotations

import pandas as pd
import pytest

from analysis_v2.strategies._runtime.overlays.universe import UniverseOverlay


class _FakeMeta:
    universe_filter: dict | None = None


class _FakeContext:
    universe_provider = None


class _FakeUniverseProvider:
    """Fake as-of universe provider for testing."""

    def members(self, date, name: str) -> list[str]:
        # Only symbols containing "X" are in the universe
        return ["A", "C"]


class TestUniverseOverlay:
    def test_noop_when_no_filter(self) -> None:
        overlay = UniverseOverlay()
        weights = pd.DataFrame(
            {"A": [0.1], "B": [0.2]},
            index=pd.to_datetime(["2024-01-15"]),
        )
        meta = _FakeMeta()
        result = overlay.apply(weights, meta, _FakeContext())
        pd.testing.assert_frame_equal(result, weights)

    def test_noop_when_filter_empty(self) -> None:
        overlay = UniverseOverlay()
        weights = pd.DataFrame(
            {"A": [0.1]}, index=pd.to_datetime(["2024-01-15"])
        )
        meta = _FakeMeta()
        meta.universe_filter = {}
        result = overlay.apply(weights, meta, _FakeContext())
        pd.testing.assert_frame_equal(result, weights)

    def test_noop_when_no_provider(self) -> None:
        overlay = UniverseOverlay()
        weights = pd.DataFrame(
            {"A": [0.1], "B": [0.2]},
            index=pd.to_datetime(["2024-01-15"]),
        )
        meta = _FakeMeta()
        meta.universe_filter = {"name": "hs300"}
        ctx = _FakeContext()
        ctx.universe_provider = None
        result = overlay.apply(weights, meta, ctx)
        pd.testing.assert_frame_equal(result, weights)

    def test_filters_non_members(self) -> None:
        overlay = UniverseOverlay()
        dates = pd.to_datetime(["2024-01-15", "2024-01-16"])
        weights = pd.DataFrame(
            {"A": [0.1, 0.4], "B": [0.2, 0.5], "C": [0.3, 0.6]},
            index=dates,
        )
        meta = _FakeMeta()
        meta.universe_filter = {"name": "hs300"}
        ctx = _FakeContext()
        ctx.universe_provider = _FakeUniverseProvider()
        result = overlay.apply(weights, meta, ctx)
        # A and C in universe, B excluded
        assert result.loc["2024-01-15", "A"] == 0.1
        assert result.loc["2024-01-15", "B"] == 0.0
        assert result.loc["2024-01-15", "C"] == 0.3
        assert result.loc["2024-01-16", "A"] == 0.4
        assert result.loc["2024-01-16", "B"] == 0.0
        assert result.loc["2024-01-16", "C"] == 0.6

    def test_returns_new_dataframe(self) -> None:
        overlay = UniverseOverlay()
        weights = pd.DataFrame(
            {"A": [0.1]}, index=pd.to_datetime(["2024-01-15"])
        )
        meta = _FakeMeta()
        meta.universe_filter = {"name": "hs300"}
        ctx = _FakeContext()
        ctx.universe_provider = _FakeUniverseProvider()
        original = weights.copy()
        result = overlay.apply(weights, meta, ctx)
        pd.testing.assert_frame_equal(weights, original)
        assert result is not weights
