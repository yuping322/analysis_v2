"""RegimeCashOverlay smoke tests.

Verifies:
  - No-op when no regime_cash_gate configured
  - No-op when no regime_labels in context
  - Scales weights by 1 - cash_pct for matching regime labels
"""

from __future__ import annotations

import pandas as pd
import pytest

from analysis_v2.strategies._runtime.overlays.regime import RegimeCashOverlay


class _FakeMeta:
    regime_cash_gate: dict | None = None


class _FakeContext:
    regime_labels: pd.Series | None = None


class TestRegimeCashOverlay:
    def test_noop_when_no_gate(self) -> None:
        overlay = RegimeCashOverlay()
        weights = pd.DataFrame(
            {"A": [0.1, 0.2], "B": [0.3, 0.4]},
            index=pd.to_datetime(["2024-01-15", "2024-01-16"]),
        )
        meta = _FakeMeta()
        meta.regime_cash_gate = None
        result = overlay.apply(weights, meta, _FakeContext())
        pd.testing.assert_frame_equal(result, weights)

    def test_noop_when_no_labels(self) -> None:
        overlay = RegimeCashOverlay()
        weights = pd.DataFrame(
            {"A": [0.1]}, index=pd.to_datetime(["2024-01-15"])
        )
        meta = _FakeMeta()
        meta.regime_cash_gate = {"cash_pct_by_label": {"bear": 1.0}}
        ctx = _FakeContext()
        ctx.regime_labels = None
        result = overlay.apply(weights, meta, ctx)
        pd.testing.assert_frame_equal(result, weights)

    def test_noop_when_empty_labels(self) -> None:
        overlay = RegimeCashOverlay()
        weights = pd.DataFrame(
            {"A": [0.1]}, index=pd.to_datetime(["2024-01-15"])
        )
        meta = _FakeMeta()
        meta.regime_cash_gate = {"cash_pct_by_label": {"bear": 1.0}}
        ctx = _FakeContext()
        ctx.regime_labels = pd.Series(dtype=str)
        result = overlay.apply(weights, meta, ctx)
        pd.testing.assert_frame_equal(result, weights)

    def test_scales_bear_full_cash(self) -> None:
        overlay = RegimeCashOverlay()
        dates = pd.to_datetime(["2024-01-15", "2024-01-16", "2024-01-17"])
        weights = pd.DataFrame(
            {"X": [10.0, 20.0, 30.0]}, index=dates
        )
        meta = _FakeMeta()
        meta.regime_cash_gate = {"cash_pct_by_label": {"bear": 1.0}}
        ctx = _FakeContext()
        ctx.regime_labels = pd.Series(
            ["bear", "bull", "bear"], index=dates
        )
        result = overlay.apply(weights, meta, ctx)
        # bear dates scaled to 0
        assert result.loc["2024-01-15", "X"] == 0.0
        assert result.loc["2024-01-17", "X"] == 0.0
        # bull date untouched
        assert result.loc["2024-01-16", "X"] == 20.0

    def test_scales_partial_cash(self) -> None:
        overlay = RegimeCashOverlay()
        dates = pd.to_datetime(["2024-01-15", "2024-01-16"])
        weights = pd.DataFrame(
            {"X": [100.0, 200.0]}, index=dates
        )
        meta = _FakeMeta()
        meta.regime_cash_gate = {"cash_pct_by_label": {"bear": 0.5}}
        ctx = _FakeContext()
        ctx.regime_labels = pd.Series(["bear", "bull"], index=dates)
        result = overlay.apply(weights, meta, ctx)
        assert result.loc["2024-01-15", "X"] == 50.0
        assert result.loc["2024-01-16", "X"] == 200.0

    def test_no_cash_pct_by_label_noop(self) -> None:
        overlay = RegimeCashOverlay()
        weights = pd.DataFrame(
            {"A": [1.0]}, index=pd.to_datetime(["2024-01-15"])
        )
        meta = _FakeMeta()
        meta.regime_cash_gate = {"other_key": "value"}
        ctx = _FakeContext()
        ctx.regime_labels = pd.Series(["bear"], index=weights.index)
        result = overlay.apply(weights, meta, ctx)
        pd.testing.assert_frame_equal(result, weights)

    def test_dict_form_via_getattr(self) -> None:
        """regime_cash_gate can be accessed via getattr on any object."""
        overlay = RegimeCashOverlay()
        weights = pd.DataFrame(
            {"A": [1.0]}, index=pd.to_datetime(["2024-01-15"])
        )
        # Use a real class to set the attribute
        class Meta:
            pass
        meta = Meta()
        meta.regime_cash_gate = {"cash_pct_by_label": {"bear": 0.3}}
        ctx = _FakeContext()
        ctx.regime_labels = pd.Series(["bear"], index=weights.index)
        result = overlay.apply(weights, meta, ctx)
        assert result.loc["2024-01-15", "A"] == 0.7
