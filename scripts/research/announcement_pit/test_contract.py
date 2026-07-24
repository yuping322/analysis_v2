# Pytest assertions are the test contract in this directory.
# ruff: noqa: S101

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

from scripts.research.announcement_pit.contract import (
    classify_announcement,
    normalise_event_frame,
    read_events,
    write_events,
)

if TYPE_CHECKING:
    from pathlib import Path


def test_date_only_does_not_become_published_timestamp() -> None:
    frame = pd.DataFrame(
        {
            "代码": ["000001"],
            "公告标题": ["公司业绩预告"],
            "公告日期": ["2026-07-23"],
        }
    )
    result = normalise_event_frame(
        frame,
        event_type="periodic_report",
        source="fixture",
        first_seen_at=pd.Timestamp("2026-07-23 22:00:00"),
        classify=True,
    )
    assert len(result) == 1
    assert result.loc[0, "event_type"] == "performance_forecast"
    assert pd.isna(result.loc[0, "published_at"])
    assert result.loc[0, "precision"] == "date"
    assert result.loc[0, "first_seen_at"] == pd.Timestamp("2026-07-23 22:00:00")


def test_time_field_is_combined_with_announcement_date() -> None:
    frame = pd.DataFrame(
        {
            "ts_code": ["600000.SH"],
            "title": ["年度报告"],
            "ann_date": ["2026-07-23"],
            "time": ["08:45:00"],
        }
    )
    result = normalise_event_frame(
        frame,
        event_type="periodic_report",
        source="cninfo",
        classify=True,
    )
    assert result.loc[0, "precision"] == "minute"
    assert result.loc[0, "published_at"] == pd.Timestamp("2026-07-23 08:45:00")


def test_partition_write_is_append_only_and_deduplicated(tmp_path: Path) -> None:
    frame = pd.DataFrame(
        {
            "ts_code": ["000001.SZ", "000001.SZ"],
            "title": ["业绩预告", "业绩预告"],
            "ann_date": ["2026-07-23", "2026-07-23"],
        }
    )
    events = normalise_event_frame(
        frame,
        event_type="performance_forecast",
        source="fixture",
        first_seen_at=pd.Timestamp("2026-07-23 22:00:00"),
    )
    write_events(events, root=tmp_path)
    write_events(events, root=tmp_path)
    result = read_events(root=tmp_path)
    assert len(result) == 1
    assert (tmp_path / "ann_date=2026-07-23" / "data.parquet").exists()


def test_classification_is_explicit_for_the_five_event_families() -> None:
    assert classify_announcement("业绩预告") == "performance_forecast"
    assert classify_announcement("业绩快报") == "performance_express"
    assert classify_announcement("2025年年度报告") == "periodic_report"
    assert classify_announcement("权益分派实施公告") == "dividend"
    assert classify_announcement("龙虎榜") is None
