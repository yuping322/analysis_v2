# Pytest assertions are the test contract in this directory.
# ruff: noqa: S101

from __future__ import annotations

import pandas as pd
import pytest

from scripts.research.announcement_pit.sensitivity import _returns_for_event


def _event(precision: str, published_at: str | None) -> pd.Series:
    return pd.Series(
        {
            "event_id": "event-1",
            "ts_code": "000001.SZ",
            "event_type": "performance_forecast",
            "ann_date": pd.Timestamp("2026-07-23"),
            "published_at": pd.Timestamp(published_at) if published_at else pd.NaT,
            "precision": precision,
            "title_hash": "hash",
            "source": "fixture",
        }
    )


def test_pre_open_known_at_uses_same_day_open() -> None:
    dates = pd.DatetimeIndex(["2026-07-23", "2026-07-24", "2026-07-27"])
    close = pd.DataFrame({"000001.SZ": [110.0, 121.0, 132.0]}, index=dates)
    open_panel = pd.DataFrame({"000001.SZ": [100.0, 111.0, 122.0]}, index=dates)
    row = _event("minute", "2026-07-23 08:45:00")
    known = _returns_for_event(
        row,
        close=close,
        open_panel=open_panel,
        model="known_at",
        horizons=(1,),
    )
    legacy = _returns_for_event(
        row,
        close=close,
        open_panel=open_panel,
        model="legacy_all_t1",
        horizons=(1,),
    )
    assert known[0]["entry_policy"] == "same_day_open"
    assert known[0]["forward_return"] == pytest.approx(0.1)
    assert legacy[0]["entry_policy"] == "next_trading_open"
    assert legacy[0]["forward_return"] == pytest.approx(0.09009009009009006)


def test_date_only_is_conservatively_next_trading_open() -> None:
    dates = pd.DatetimeIndex(["2026-07-23", "2026-07-24"])
    close = pd.DataFrame({"000001.SZ": [100.0, 110.0]}, index=dates)
    open_panel = pd.DataFrame({"000001.SZ": [99.0, 105.0]}, index=dates)
    result = _returns_for_event(
        _event("date", None),
        close=close,
        open_panel=open_panel,
        model="known_at",
        horizons=(1,),
    )
    assert result[0]["known_at_bucket"] == "after_close_date_only"
    assert result[0]["entry_date"] == pd.Timestamp("2026-07-24")
    assert result[0]["forward_return"] == 110 / 105 - 1
