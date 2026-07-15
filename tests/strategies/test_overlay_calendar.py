"""CalendarCashOverlay smoke tests.

Verifies:
  - No-op when no calendar_cash_months configured
  - Zero weights on specified months
  - Other months unaffected
"""

from __future__ import annotations

import pandas as pd
import pytest

from analysis_v2.strategies._runtime.overlays.calendar import CalendarCashOverlay


class _FakeMeta:
    calendar_cash_months: list[int] = []


class _FakeContext:
    pass


class TestCalendarCashOverlay:
    def test_noop_when_no_months(self) -> None:
        overlay = CalendarCashOverlay()
        weights = pd.DataFrame(
            {"A": [0.1, 0.2], "B": [0.3, 0.4]},
            index=pd.to_datetime(["2024-01-15", "2024-02-15"]),
        )
        meta = _FakeMeta()
        meta.calendar_cash_months = []
        result = overlay.apply(weights, meta, _FakeContext())
        pd.testing.assert_frame_equal(result, weights)

    def test_noop_when_months_none(self) -> None:
        overlay = CalendarCashOverlay()
        weights = pd.DataFrame(
            {"A": [0.1]}, index=pd.to_datetime(["2024-01-15"])
        )
        meta = _FakeMeta()
        meta.calendar_cash_months = None
        result = overlay.apply(weights, meta, _FakeContext())
        pd.testing.assert_frame_equal(result, weights)

    def test_zeroes_january(self) -> None:
        overlay = CalendarCashOverlay()
        dates = pd.to_datetime(["2024-01-15", "2024-01-31", "2024-02-15", "2024-03-01"])
        weights = pd.DataFrame(
            {"A": [0.1, 0.2, 0.3, 0.4], "B": [0.5, 0.6, 0.7, 0.8]},
            index=dates,
        )
        meta = _FakeMeta()
        meta.calendar_cash_months = [1]  # January
        result = overlay.apply(weights, meta, _FakeContext())
        # January rows zeroed
        assert (result.loc["2024-01-15"] == 0.0).all()
        assert (result.loc["2024-01-31"] == 0.0).all()
        # February, March untouched
        assert (result.loc["2024-02-15"] == weights.loc["2024-02-15"]).all()
        assert (result.loc["2024-03-01"] == weights.loc["2024-03-01"]).all()

    def test_zeroes_multiple_months(self) -> None:
        overlay = CalendarCashOverlay()
        dates = pd.to_datetime(["2024-01-15", "2024-02-15", "2024-03-15", "2024-04-01"])
        weights = pd.DataFrame(
            {"X": [1.0, 2.0, 3.0, 4.0]}, index=dates
        )
        meta = _FakeMeta()
        meta.calendar_cash_months = [1, 3]  # Jan + Mar
        result = overlay.apply(weights, meta, _FakeContext())
        assert (result.loc["2024-01-15"] == 0.0).all()
        assert (result.loc["2024-03-15"] == 0.0).all()
        assert (result.loc["2024-02-15"] != 0.0).all()
        assert (result.loc["2024-04-01"] != 0.0).all()

    def test_returns_new_dataframe(self) -> None:
        """Overlay must not mutate the input DataFrame."""
        overlay = CalendarCashOverlay()
        weights = pd.DataFrame(
            {"A": [0.1]}, index=pd.to_datetime(["2024-01-15"])
        )
        meta = _FakeMeta()
        meta.calendar_cash_months = [1]
        original = weights.copy()
        result = overlay.apply(weights, meta, _FakeContext())
        # input unchanged
        pd.testing.assert_frame_equal(weights, original)
        # result is a different object
        assert result is not weights
