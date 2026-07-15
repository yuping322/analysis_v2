"""IndustryCapOverlay smoke tests.

Verifies:
  - No-op when no industry_cap_pct configured
  - No-op (with warning) when no industry_provider in context
  - Full implementation deferred to M5
"""

from __future__ import annotations

import pandas as pd
import pytest

from analysis_v2.strategies._runtime.overlays.industry import IndustryCapOverlay


class _FakeMeta:
    industry_cap_pct: float = 0.0


class _FakeContext:
    industry_provider = None


class TestIndustryCapOverlay:
    def test_noop_when_cap_zero(self) -> None:
        overlay = IndustryCapOverlay()
        weights = pd.DataFrame(
            {"A": [0.1]}, index=pd.to_datetime(["2024-01-15"])
        )
        meta = _FakeMeta()
        result = overlay.apply(weights, meta, _FakeContext())
        pd.testing.assert_frame_equal(result, weights)

    def test_noop_when_cap_none(self) -> None:
        overlay = IndustryCapOverlay()
        weights = pd.DataFrame(
            {"A": [0.1]}, index=pd.to_datetime(["2024-01-15"])
        )
        meta = _FakeMeta()
        meta.industry_cap_pct = None
        result = overlay.apply(weights, meta, _FakeContext())
        pd.testing.assert_frame_equal(result, weights)

    def test_noop_when_no_provider(self) -> None:
        """M5 not landed yet — cap > 0 but no provider → no-op."""
        overlay = IndustryCapOverlay()
        weights = pd.DataFrame(
            {"A": [0.5, 0.1], "B": [0.3, 0.4], "C": [0.2, 0.5]},
            index=pd.to_datetime(["2024-01-15", "2024-01-16"]),
        )
        meta = _FakeMeta()
        meta.industry_cap_pct = 0.30
        ctx = _FakeContext()
        ctx.industry_provider = None
        result = overlay.apply(weights, meta, ctx)
        pd.testing.assert_frame_equal(result, weights)

    def test_noop_when_provider_present_returns_unchanged(self) -> None:
        """With provider present but M5 implementation deferred, returns unchanged."""
        overlay = IndustryCapOverlay()
        weights = pd.DataFrame(
            {"A": [0.5]}, index=pd.to_datetime(["2024-01-15"])
        )
        meta = _FakeMeta()
        meta.industry_cap_pct = 0.30
        ctx = _FakeContext()
        ctx.industry_provider = object()  # dummy
        result = overlay.apply(weights, meta, ctx)
        # Currently returns weights unchanged (M5 deferred)
        pd.testing.assert_frame_equal(result, weights)

    def test_noop_preserves_input(self) -> None:
        """Overlay should not mutate the input DataFrame."""
        overlay = IndustryCapOverlay()
        weights = pd.DataFrame(
            {"A": [0.1]}, index=pd.to_datetime(["2024-01-15"])
        )
        meta = _FakeMeta()
        meta.industry_cap_pct = 0.30
        ctx = _FakeContext()
        ctx.industry_provider = object()
        original = weights.copy()
        overlay.apply(weights, meta, ctx)
        pd.testing.assert_frame_equal(weights, original)
