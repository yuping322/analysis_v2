"""NearLimitUpOverlay smoke tests.

Verifies:
  - No-op when no near_limit_up_filter configured
  - No-op when near_limit_up panel not in context
  - Zeroes weights for symbols near limit-up
"""

from __future__ import annotations

import pandas as pd
import pytest

from analysis_v2.strategies._runtime.overlays.limit_up import NearLimitUpOverlay


class _FakeMeta:
    near_limit_up_filter: float = 0.0


class _FakeContext:
    market_panels: dict | None = None


class TestNearLimitUpOverlay:
    def test_noop_when_threshold_zero(self) -> None:
        overlay = NearLimitUpOverlay()
        weights = pd.DataFrame(
            {"A": [0.1]}, index=pd.to_datetime(["2024-01-15"])
        )
        meta = _FakeMeta()
        result = overlay.apply(weights, meta, _FakeContext())
        pd.testing.assert_frame_equal(result, weights)

    def test_noop_when_threshold_none(self) -> None:
        overlay = NearLimitUpOverlay()
        weights = pd.DataFrame(
            {"A": [0.1]}, index=pd.to_datetime(["2024-01-15"])
        )
        meta = _FakeMeta()
        meta.near_limit_up_filter = None
        result = overlay.apply(weights, meta, _FakeContext())
        pd.testing.assert_frame_equal(result, weights)

    def test_noop_when_no_panel(self) -> None:
        overlay = NearLimitUpOverlay()
        weights = pd.DataFrame(
            {"A": [0.1]}, index=pd.to_datetime(["2024-01-15"])
        )
        meta = _FakeMeta()
        meta.near_limit_up_filter = 0.02
        ctx = _FakeContext()
        ctx.market_panels = {}
        result = overlay.apply(weights, meta, ctx)
        pd.testing.assert_frame_equal(result, weights)

    def test_noop_when_panel_none(self) -> None:
        overlay = NearLimitUpOverlay()
        weights = pd.DataFrame(
            {"A": [0.1]}, index=pd.to_datetime(["2024-01-15"])
        )
        meta = _FakeMeta()
        meta.near_limit_up_filter = 0.02
        ctx = _FakeContext()
        ctx.market_panels = {"near_limit_up": None}
        result = overlay.apply(weights, meta, ctx)
        pd.testing.assert_frame_equal(result, weights)

    def test_filters_near_limit_up(self) -> None:
        overlay = NearLimitUpOverlay()
        dates = pd.to_datetime(["2024-01-15", "2024-01-16"])
        weights = pd.DataFrame(
            {"A": [1.0, 2.0], "B": [3.0, 4.0]},
            index=dates,
        )
        meta = _FakeMeta()
        meta.near_limit_up_filter = 0.05  # within 5% of limit-up
        ctx = _FakeContext()
        # A at 0.98 (2% from limit-up) → filtered
        # B at 0.90 (10% from limit-up) → kept
        ctx.market_panels = {
            "near_limit_up": pd.DataFrame(
                {"A": [0.98, 0.97], "B": [0.90, 0.92]},
                index=dates,
            )
        }
        result = overlay.apply(weights, meta, ctx)
        # A: 0.98 >= 0.95 → zeroed
        assert result.loc["2024-01-15", "A"] == 0.0
        assert result.loc["2024-01-16", "A"] == 0.0
        # B: 0.90 < 0.95 → kept
        assert result.loc["2024-01-15", "B"] == 3.0
        assert result.loc["2024-01-16", "B"] == 4.0

    def test_returns_new_dataframe(self) -> None:
        overlay = NearLimitUpOverlay()
        dates = pd.to_datetime(["2024-01-15"])
        weights = pd.DataFrame({"A": [1.0]}, index=dates)
        meta = _FakeMeta()
        meta.near_limit_up_filter = 0.02
        ctx = _FakeContext()
        ctx.market_panels = {
            "near_limit_up": pd.DataFrame({"A": [0.99]}, index=dates)
        }
        original = weights.copy()
        result = overlay.apply(weights, meta, ctx)
        pd.testing.assert_frame_equal(weights, original)
        assert result is not weights
