"""唯一的数据新鲜度（freshness）实现（PR-2）。

在此之前，"这张表新不新鲜"这个问题有三处独立实现，互不对齐：

- `scoring_rules.score_freshness`：按 days_since 分档打分（≤2→1.0 ... >90→0），
  不区分 layer。
- `inventory.py` 的过期异常检测：按 layer 各自的 cutoff（daily=7/event=30/
  quarterly=90 天）判断是否 stale，不打分。
- `doctor._check_freshness`：经 subprocess 调 `data freshness` 子命令，
  隔离 import 副作用，设计目的不同，本次不动（见方案 §4.2 备注）。

这两套口径（评分分档 vs per-layer cutoff）衡量的其实是两件不同的事——
前者是"多不新鲜"，后者是"算不算过期"——所以没有强行合并成一个值，而是都
在这里提供，各消费者按需取用，但"扫分区目录拿最新日期"这一步只写一次。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

#: 判定"是否过期"的 per-layer 天数阈值。原分散在 inventory.py
#: （`_DAYS_SINCE_CUTOFFS`）里，现在唯一定义在这。
CUTOFF_DAYS: dict[str, int] = {"daily": 7, "event": 30, "quarterly": 90}

#: 评分分档：days_since 上限 → score。跟原 scoring_rules.score_freshness
#: 里的分档一致（≤2→1.0, 3-7→0.8, 8-30→0.5, 31-90→0.2, >90→0）。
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

    `n_partitions` 达不到 cutoff 天数时不判过期——分区本来就没攒够那么久，
    跟 inventory.py 原逻辑 `dates >= cutoff` 的用意一致（新建的表不该刚
    建好就被标记"过期"）。
    """
    if days_since is None:
        return False
    cutoff = CUTOFF_DAYS.get(layer, 7)
    return n_partitions >= cutoff and days_since > cutoff


def _partition_dates(table_dir: Path, partition_key: str) -> list[date]:
    """扫 `{partition_key}=YYYY-MM-DD` 形式的分区目录名，解析出日期列表。

    兼容 `date=2024-01-01 00:00:00` 这种带时间后缀的历史分区名（原
    inventory.py 已处理，原 scoring_rules.score_freshness 未处理、遇到会
    静默跳过——统一到这个更宽松的解析不会丢分区，只会更准确）。
    """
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
    """扫描 `table_dir` 下的分区目录，返回该表的新鲜度信息。

    Args:
        table_dir: 表目录，如 `MARKET_DATA_DIR/daily/stock_daily`。
        layer: "daily"/"event" 用 `date=` 分区键；"quarterly" 用
            `report_date=`。
    """
    if not table_dir.exists() or not table_dir.is_dir():
        return FreshnessInfo(None, None, 0, 0.0, "empty")

    partition_key = "report_date" if layer == "quarterly" else "date"
    dates = _partition_dates(table_dir, partition_key)
    if not dates:
        return FreshnessInfo(None, None, 0, 0.0, "empty")

    latest = max(dates)
    # 用 naive 本地时间，跟原 scoring_rules.score_freshness 的
    # datetime.now().date() 基准一致——这是纯粹的行为搬迁，不在这次改动里
    # 顺带把评分口径换成 UTC（inventory.py 自己那套 _days_since 用的是
    # UTC，两边基准不同是重构前就有的既有分歧，不在本次改动范围内）。
    today = datetime.now().date()
    days_since = (today - latest).days
    return FreshnessInfo(
        latest_date=str(latest),
        days_since=days_since,
        n_partitions=len(dates),
        score=score_for_days_since(days_since),
        status=status_for_days_since(days_since),
    )
