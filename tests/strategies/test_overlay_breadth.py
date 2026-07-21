"""BreadthOverlay smoke tests.

Verifies:
  - No-op when no breadth_gate configured
  - No-op when metric not found in context
  - Scales weights down when breadth breaches threshold (<, <=, >, >=)
"""

from __future__ import annotations

import pandas as pd
import pytest

from analysis_v2.strategies._runtime.overlays.breadth import BreadthOverlay


class _FakeMeta:
    breadth_gate: dict | None = None


class _FakeContext:
    breadth_panels: dict | None = None


class TestBreadthOverlay:
    def test_noop_when_no_gate(self) -> None:
        overlay = BreadthOverlay()
        weights = pd.DataFrame(
            {"A": [0.1]}, index=pd.to_datetime(["2024-01-15"])
        )
        meta = _FakeMeta()
        result = overlay.apply(weights, meta, _FakeContext())
        pd.testing.assert_frame_equal(result, weights)

    def test_noop_when_gate_empty_dict(self) -> None:
        overlay = BreadthOverlay()
        weights = pd.DataFrame(
            {"A": [0.1]}, index=pd.to_datetime(["2024-01-15"])
        )
        meta = _FakeMeta()
        meta.breadth_gate = {}
        result = overlay.apply(weights, meta, _FakeContext())
        pd.testing.assert_frame_equal(result, weights)

    def test_noop_when_no_metric(self) -> None:
        overlay = BreadthOverlay()
        weights = pd.DataFrame(
            {"A": [0.1]}, index=pd.to_datetime(["2024-01-15"])
        )
        meta = _FakeMeta()
        meta.breadth_gate = {"threshold": 0.5}
        result = overlay.apply(weights, meta, _FakeContext())
        pd.testing.assert_frame_equal(result, weights)

    def test_noop_when_no_threshold(self) -> None:
        overlay = BreadthOverlay()
        weights = pd.DataFrame(
            {"A": [0.1]}, index=pd.to_datetime(["2024-01-15"])
        )
        meta = _FakeMeta()
        meta.breadth_gate = {"metric": "advance_ratio_5d"}
        result = overlay.apply(weights, meta, _FakeContext())
        pd.testing.assert_frame_equal(result, weights)

    def test_noop_when_metric_not_in_panels(self) -> None:
        overlay = BreadthOverlay()
        weights = pd.DataFrame(
            {"A": [0.1]}, index=pd.to_datetime(["2024-01-15"])
        )
        meta = _FakeMeta()
        meta.breadth_gate = {
            "metric": "nonexistent",
            "operator": "<",
            "threshold": 0.5,
            "cash_pct": 0.5,
        }
        ctx = _FakeContext()
        ctx.breadth_panels = {}
        result = overlay.apply(weights, meta, ctx)
        pd.testing.assert_frame_equal(result, weights)

    def test_less_than_breach_scales_down(self) -> None:
        overlay = BreadthOverlay()
        dates = pd.to_datetime(["2024-01-15", "2024-01-16", "2024-01-17"])
        weights = pd.DataFrame(
            {"X": [100.0, 200.0, 300.0]}, index=dates
        )
        meta = _FakeMeta()
        meta.breadth_gate = {
            "metric": "advance_ratio",
            "operator": "<",
            "threshold": 0.3,
            "cash_pct": 0.5,
        }
        ctx = _FakeContext()
        ctx.breadth_panels = {
            "advance_ratio": pd.Series([0.2, 0.4, 0.1], index=dates, dtype=float)
        }
        result = overlay.apply(weights, meta, ctx)
        # 0.2 < 0.3 → scale to 50%
        assert result.loc["2024-01-15", "X"] == 50.0
        # 0.4 >= 0.3 → untouched
        assert result.loc["2024-01-16", "X"] == 200.0
        # 0.1 < 0.3 → scale to 50%
        assert result.loc["2024-01-17", "X"] == 150.0

    def test_greater_than_breach(self) -> None:
        overlay = BreadthOverlay()
        dates = pd.to_datetime(["2024-01-15", "2024-01-16"])
        weights = pd.DataFrame(
            {"X": [100.0, 200.0]}, index=dates
        )
        meta = _FakeMeta()
        meta.breadth_gate = {
            "metric": "vix",
            "operator": ">",
            "threshold": 25.0,
            "cash_pct": 1.0,
        }
        ctx = _FakeContext()
        ctx.breadth_panels = {
            "vix": pd.Series([30.0, 20.0], index=dates, dtype=float)
        }
        result = overlay.apply(weights, meta, ctx)
        # 30 > 25 → full cash
        assert result.loc["2024-01-15", "X"] == 0.0
        # 20 <= 25 → untouched
        assert result.loc["2024-01-16", "X"] == 200.0

    def test_default_operator_is_less_than(self) -> None:
        overlay = BreadthOverlay()
        weights = pd.DataFrame(
            {"X": [100.0]}, index=pd.to_datetime(["2024-01-15"])
        )
        meta = _FakeMeta()
        meta.breadth_gate = {"metric": "ar", "threshold": 0.5, "cash_pct": 0.5}
        ctx = _FakeContext()
        ctx.breadth_panels = {"ar": pd.Series([0.3], index=weights.index, dtype=float)}
        result = overlay.apply(weights, meta, ctx)
        assert result.iloc[0, 0] == 50.0

    def test_returns_new_dataframe(self) -> None:
        overlay = BreadthOverlay()
        weights = pd.DataFrame(
            {"A": [0.1]}, index=pd.to_datetime(["2024-01-15"])
        )
        meta = _FakeMeta()
        meta.breadth_gate = {
            "metric": "ar", "operator": "<", "threshold": 0.5, "cash_pct": 0.5
        }
        ctx = _FakeContext()
        ctx.breadth_panels = {"ar": pd.Series([0.3], index=weights.index)}
        original = weights.copy()
        result = overlay.apply(weights, meta, ctx)
        pd.testing.assert_frame_equal(weights, original)
        assert result is not weights
