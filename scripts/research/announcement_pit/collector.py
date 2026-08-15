"""Forward announcement PIT collector (D1).

The collector uses existing provider adapters for the broad announcement feed
and ``EventLive`` for the daily LHB feed.  It records the provider's timestamp
only when one is actually present and always records our polling timestamp in
``first_seen_at``.

2026-08-11: akshare_adapter.py/tushare_adapter.py (the only two
``--source`` providers for the broad announcement feed) were deleted per
user instruction, not migrated. ``_provider()``/``_fetch_broad()`` now
always raise ``ModuleNotFoundError`` for both; ``collect_once()``'s
per-source loop already wraps that in ``try/except Exception`` and just
logs a warning + records an "error" diagnostic, so the broad-announcement
half of this collector is permanently a no-op until a replacement source
is wired in. The LHB half (``EventLive().dragon_tiger``) is independent
and keeps working.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from pathlib import Path

import pandas as pd

from analysis_v2.core.config import CACHE_DIR, TEMP_DIR
from analysis_v2.data.event_live import EventLive

try:
    from .contract import (
        EVENT_TYPES,
        merge_events,
        normalise_event_frame,
        now_shanghai,
        write_events,
    )
except ImportError:  # direct ``python collector.py`` execution
    from contract import (  # type: ignore[no-redef]
        EVENT_TYPES,
        merge_events,
        normalise_event_frame,
        now_shanghai,
        write_events,
    )

LOGGER = logging.getLogger("announcement_pit.collector")
_SH_TZ = timezone(timedelta(hours=8), name="Asia/Shanghai")


def _provider(name: str) -> Any:
    if name == "akshare":
        from analysis_v2.data.akshare_adapter import AKShareDataSource  # noqa: PLC0415

        return AKShareDataSource()
    if name == "tushare":
        from analysis_v2.data.tushare_adapter import TushareDataSource  # noqa: PLC0415

        return TushareDataSource()
    message = f"unsupported provider: {name}"
    raise ValueError(message)


def _fetch_broad(source_name: str, date: str, limit: int) -> pd.DataFrame:
    source = _provider(source_name)
    if hasattr(source, "is_available") and not source.is_available():
        message = f"{source_name} is not configured or installed"
        raise RuntimeError(message)
    return source.get_stock_announcement(
        start_date=date,
        end_date=date,
        limit=limit,
    )


def _prepare_lhb(raw: pd.DataFrame, date: str) -> pd.DataFrame:
    if raw is None or raw.empty:
        return pd.DataFrame()
    frame = raw.copy().reset_index(drop=True)
    code_col = next(
        (column for column in ("ts_code", "symbol", "code", "代码") if column in frame),
        None,
    )
    reason_col = next(
        (column for column in ("reason", "上榜原因", "原因") if column in frame),
        None,
    )
    if code_col is not None:
        frame["ts_code"] = frame[code_col]
    if reason_col is not None:
        frame["title"] = "龙虎榜|" + frame[reason_col].fillna("").astype(str)
    else:
        frame["title"] = "龙虎榜"
    frame["ann_date"] = date
    return frame


def collect_once(
    date: str,
    *,
    sources: tuple[str, ...] = ("akshare", "tushare"),
    include_lhb: bool = True,
    limit: int = 5000,
    first_seen_at: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Collect one polling round and return normalized events plus diagnostics."""

    seen = first_seen_at or now_shanghai()
    frames: list[pd.DataFrame] = []
    diagnostics: list[dict[str, Any]] = []
    for source_name in sources:
        try:
            raw = _fetch_broad(source_name, date, limit)
            events = normalise_event_frame(
                raw,
                event_type="periodic_report",
                source=source_name,
                first_seen_at=seen,
                default_date=date,
                classify=True,
            )
            frames.append(events)
            diagnostics.append(
                {
                    "source": source_name,
                    "kind": "announcement",
                    "status": "ok",
                    "raw_rows": len(raw) if raw is not None else 0,
                    "event_rows": len(events),
                }
            )
        except Exception as exc:  # noqa: PERF203
            LOGGER.warning("%s announcement fetch failed: %s", source_name, exc)
            diagnostics.append(
                {
                    "source": source_name,
                    "kind": "announcement",
                    "status": "error",
                    "error": str(exc),
                }
            )

    if include_lhb:
        try:
            raw_lhb = EventLive().dragon_tiger(date)
            lhb = normalise_event_frame(
                _prepare_lhb(raw_lhb, date),
                event_type="dragon_tiger",
                source="event_live",
                first_seen_at=seen,
                default_date=date,
            )
            frames.append(lhb)
            diagnostics.append(
                {
                    "source": "event_live",
                    "kind": "dragon_tiger",
                    "status": "ok",
                    "raw_rows": len(raw_lhb) if raw_lhb is not None else 0,
                    "event_rows": len(lhb),
                }
            )
        except Exception as exc:
            LOGGER.warning("LHB fetch failed: %s", exc)
            diagnostics.append(
                {
                    "source": "event_live",
                    "kind": "dragon_tiger",
                    "status": "error",
                    "error": str(exc),
                }
            )
    return merge_events(*frames), diagnostics


def _run_id(date: str) -> str:
    suffix = hashlib.sha256(
        f"{date}|{now_shanghai().isoformat()}".encode()
    ).hexdigest()[:6]
    timestamp = now_shanghai().strftime("%Y%m%d_%H%M%S")
    return f"announcement_pit_collect_{timestamp}_{suffix}"


def _git_sha() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],  # noqa: S607
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _write_run(
    run_id: str,
    *,
    date: str,
    events: pd.DataFrame,
    diagnostics: list[dict[str, Any]],
    partitions: dict[str, int],
) -> Path:
    output = TEMP_DIR / "research" / run_id
    output.mkdir(parents=True, exist_ok=True)
    summary = {
        "run_id": run_id,
        "date": date,
        "rows": len(events),
        "event_type_counts": {
            str(key): int(value)
            for key, value in events["event_type"].value_counts().items()
        }
        if not events.empty
        else {},
        "precision_counts": {
            str(key): int(value)
            for key, value in events["precision"].value_counts().items()
        }
        if not events.empty
        else {},
        "partitions": partitions,
        "diagnostics": diagnostics,
        "data_root": str(CACHE_DIR / "market_data" / "announcement_pit"),
    }
    (output / "result.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    report_lines = [
        f"# 公告 PIT 前向采集 — {date}",
        "",
        f"- 本轮新增/合并后事件行数：`{len(events)}`",
        f"- 数据目录：`{summary['data_root']}`",
        "- `published_at` 只来自源字段；`first_seen_at` 是本轮轮询时间。",
        "",
        "## 源诊断",
        "",
        "| source | kind | status | raw rows | event rows | error |",
        "|---|---|---:|---:|---:|---|",
    ]
    for item in diagnostics:
        display = {
            "source": item.get("source", ""),
            "kind": item.get("kind", ""),
            "status": item.get("status", ""),
            "raw_rows": item.get("raw_rows", ""),
            "event_rows": item.get("event_rows", ""),
            "error": str(item.get("error", "")).replace("|", "\\|"),
        }
        report_lines.append(
            "| {source} | {kind} | {status} | {raw_rows} | {event_rows} | {error} |".format(
                **display,
            )
        )
    report_lines.extend(
        [
            "",
            "## 事件分布",
            "",
            "```json",
            json.dumps(summary["event_type_counts"], ensure_ascii=False, indent=2),
            "```",
        ]
    )
    (output / "report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    manifest = {
        "run_id": run_id,
        "command": "collector.py",
        "params": {"date": date},
        "started_at": now_shanghai().isoformat(),
        "finished_at": now_shanghai().isoformat(),
        "exit_code": 0,
        "git_sha": _git_sha(),
        "outputs": ["result.json", "report.md", "manifest.json"],
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return cast("Path", output)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="公告真实发布时间 PIT 前向采集")
    parser.add_argument(
        "--date",
        default=datetime.now(_SH_TZ).strftime("%Y-%m-%d"),
        help="采集日期，默认 Asia/Shanghai 今日",
    )
    parser.add_argument(
        "--source",
        choices=("akshare", "tushare", "both"),
        default="both",
        help="公告源",
    )
    parser.add_argument("--limit", type=int, default=5000)
    parser.add_argument("--no-lhb", action="store_true", help="跳过龙虎榜")
    parser.add_argument("--json", action="store_true", help="仅输出结构化结果")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    sources = ("akshare", "tushare") if args.source == "both" else (args.source,)
    events, diagnostics = collect_once(
        args.date,
        sources=sources,
        include_lhb=not args.no_lhb,
        limit=args.limit,
    )
    partitions = write_events(events)
    output = _write_run(
        _run_id(args.date),
        date=args.date,
        events=events,
        diagnostics=diagnostics,
        partitions=partitions,
    )
    result = {
        "rows": len(events),
        "partitions": partitions,
        "run_dir": str(output),
        "event_types": list(EVENT_TYPES),
    }
    if args.json:
        print(json.dumps(result, ensure_ascii=False))
    else:
        print(f"采集完成：{len(events)} 行，运行目录：{output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
