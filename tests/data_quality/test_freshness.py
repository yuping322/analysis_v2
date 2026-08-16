"""`freshness.get_freshness` 特征测试（PR-2，锁行为，不依赖 data_cache）。"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from analysis_v2.data_quality.freshness import (
    CUTOFF_DAYS,
    get_freshness,
    is_stale,
    score_for_days_since,
    status_for_days_since,
)


def _days_ago(n: int) -> str:
    d = datetime.now(timezone.utc).date() - timedelta(days=n)
    return d.isoformat()


def _make_partitions(tmp_path, key: str, days_list: list[int]):
    table_dir = tmp_path / "stock_daily"
    table_dir.mkdir()
    for n in days_list:
        (table_dir / f"{key}={_days_ago(n)}").mkdir()
    return table_dir


def test_empty_dir_is_empty_status(tmp_path):
    table_dir = tmp_path / "empty_table"
    table_dir.mkdir()
    info = get_freshness(table_dir, layer="daily")
    assert info.latest_date is None
    assert info.days_since is None
    assert info.n_partitions == 0
    assert info.score == 0.0
    assert info.status == "empty"


def test_missing_dir_is_empty_status(tmp_path):
    info = get_freshness(tmp_path / "does_not_exist", layer="daily")
    assert info.status == "empty"
    assert info.n_partitions == 0


def test_fresh_table_picks_latest_partition(tmp_path):
    table_dir = _make_partitions(tmp_path, "date", [10, 5, 1])
    info = get_freshness(table_dir, layer="daily")
    assert info.latest_date == _days_ago(1)
    assert info.days_since == 1
    assert info.n_partitions == 3
    assert info.score == 1.0
    assert info.status == "fresh"


def test_quarterly_uses_report_date_prefix(tmp_path):
    table_dir = _make_partitions(tmp_path, "report_date", [95, 40])
    info = get_freshness(table_dir, layer="quarterly")
    assert info.latest_date == _days_ago(40)
    assert info.days_since == 40
    assert info.status == "stale"


def test_date_partition_with_time_suffix_is_tolerated(tmp_path):
    """`date=2024-01-01 00:00:00` 这种带时间后缀的历史分区名要能解析。"""
    table_dir = tmp_path / "legacy_table"
    table_dir.mkdir()
    (table_dir / "date=2024-01-01 00:00:00").mkdir()
    info = get_freshness(table_dir, layer="daily")
    assert info.latest_date == "2024-01-01"
    assert info.n_partitions == 1


@pytest.mark.parametrize(
    ("days_since", "expected_score", "expected_status"),
    [
        (0, 1.0, "fresh"),
        (2, 1.0, "fresh"),
        (3, 0.8, "fresh"),
        (7, 0.8, "fresh"),
        (8, 0.5, "aging"),
        (30, 0.5, "aging"),
        (31, 0.2, "stale"),
        (90, 0.2, "stale"),
        (91, 0.0, "stale"),
        (None, 0.0, "empty"),
    ],
)
def test_score_buckets_match_original_scoring_rules_table(
    days_since, expected_score, expected_status
):
    """锁住原 scoring_rules.score_freshness 的评分分档不被 PR-2 的抽取改变。"""
    assert score_for_days_since(days_since) == expected_score
    assert status_for_days_since(days_since) == expected_status


def test_cutoff_days_matches_original_inventory_table():
    """锁住原 inventory.py::_DAYS_SINCE_CUTOFFS 的值。"""
    assert CUTOFF_DAYS == {"daily": 7, "event": 30, "quarterly": 90}


def test_is_stale_respects_per_layer_cutoff_and_partition_count():
    # daily cutoff=7：8 天且分区数够 -> stale
    assert is_stale(8, "daily", n_partitions=10) is True
    # 分区数不够 cutoff 天数时不判过期（表刚建，不该被当作过期）
    assert is_stale(8, "daily", n_partitions=3) is False
    # quarterly cutoff=90，40 天不算过期
    assert is_stale(40, "quarterly", n_partitions=100) is False
    assert is_stale(None, "daily", n_partitions=100) is False
