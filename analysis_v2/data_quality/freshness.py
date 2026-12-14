"""唯一的数据新鲜度（freshness）实现（PR-2）。"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

#: 判定"是否过期"的 per-layer 天数阈值。
CUTOFF_DAYS: dict[str, int] = {"daily": 7, "event": 30, "quarterly": 90}

#: 判定过期所需的最小分区数（避免新建表刚建好就被判过期；季度表 4 个季度即 1 年，不再误用 90 天作分区数阈值）。
MIN_PARTITIONS_FOR_STALE: dict[str, int] = {"daily": 7, "event": 5, "quarterly": 4}

#: 评分分档：days_since 上限 → score。
_SCORE_BUCKETS: list[tuple[int, float]] = [(2, 1.0), (7, 0.8), (30, 0.5), (90, 0.2)]


@dataclass
class FreshnessInfo:
    latest_date: str | None
    days_since: int | None
    n_partitions: int
    score: float
    status: str  # fresh / aging / stale / empty


def score_for_days_since(days_since: int | None) -> float:
    """days_since → 评分分档得分。无数据（None）记 0 分。"""
    if days_since is None:
        return 0.0
    for cutoff, score in _SCORE_BUCKETS:
        if days_since <= cutoff:
            return score
    return 0.0


def status_for_days_since(days_since: int | None) -> str:
    """days_since → fresh/aging/stale/empty（由上面的评分分档派生）。"""
    if days_since is None:
        return "empty"
    score = score_for_days_since(days_since)
    if score >= 0.8:
        return "fresh"
    if score >= 0.5:
        return "aging"
    return "stale"


def is_stale(days_since: int | None, layer: str, *, n_partitions: int = 0) -> bool:
    """按 layer 的 cutoff 判定是否过期（inventory.py 异常检测用的口径）。

    `n_partitions` 达不到该层最小分区阈值时不判过期（新建的表不该刚建好就被标记过期）。
    """
    if days_since is None:
        return False
    cutoff = CUTOFF_DAYS.get(layer, 7)
    min_parts = MIN_PARTITIONS_FOR_STALE.get(layer, 7)
    return n_partitions >= min_parts and days_since > cutoff


def _partition_dates(table_dir: Path, partition_key: str) -> list[date]:
    """扫 `{partition_key}=YYYY-MM-DD` 形式的分区目录名，解析出日期列表。"""
    dates: list[date] = []
    prefix = f"{partition_key}="
    for dd in table_dir.iterdir():
        if not dd.is_dir() or not dd.name.startswith(prefix):
            continue
        raw = dd.name[len(prefix) :].strip().replace(" 00:00:00", "")
        try:
            dates.append(date.fromisoformat(raw))
        except ValueError:
            continue
    return dates


def get_freshness(table_dir: Path, layer: str = "daily") -> FreshnessInfo:
    """扫描 `table_dir` 下的分区目录，返回该表的新鲜度信息。"""
    if not table_dir.exists() or not table_dir.is_dir():
        return FreshnessInfo(None, None, 0, 0.0, "empty")

    partition_key = "report_date" if layer == "quarterly" else "date"
    dates = _partition_dates(table_dir, partition_key)
    if not dates:
        return FreshnessInfo(None, None, 0, 0.0, "empty")

    latest = max(dates)
    today = datetime.now(timezone.utc).date()
    days_since = max(0, (today - latest).days)
    return FreshnessInfo(
        latest_date=str(latest),
        days_since=days_since,
        n_partitions=len(dates),
        score=score_for_days_since(days_since),
        status=status_for_days_since(days_since),
    )
