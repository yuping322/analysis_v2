"""Enrich existing PIT events with eastmoney detail API minute timestamps.

Usage:
  uv run -q python -m scripts.research.announcement_pit.enrich [--start DATE] [--end DATE] [--workers N] [--json]

Reads cached PIT events, extracts art_code from source_url, calls the
eastmoney detail API for eitime (minute-precision publish timestamp),
and writes enriched events back.  Deduplication by event_id keeps the
enriched version (which now has published_at, precision=minute).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import subprocess
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import timedelta, timezone
from typing import TYPE_CHECKING, Any, cast

import pandas as pd

from analysis_v2.core.config import TEMP_DIR

if TYPE_CHECKING:
    from pathlib import Path

try:
    from .contract import (
        empty_events,
        merge_events,
        now_shanghai,
        read_events,
        write_events,
    )
except ImportError:
    from contract import (
        empty_events,
        now_shanghai,
        read_events,
        write_events,
    )

LOGGER = logging.getLogger("announcement_pit.enrich")
_SH_TZ = timezone(timedelta(hours=8))
_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
    "Referer": "https://data.eastmoney.com/",
}
_ART_CODE_RE = re.compile(r"/(AN\d{6,})(?:\.html)?")


def _extract_art_code(url: str) -> str | None:
    m = _ART_CODE_RE.search(url)
    return m.group(1) if m else None


def _fetch_eitime(art_code: str) -> tuple[str, str, str]:
    """Fetch eitime for a single art_code. Returns (art_code, eitime, stock_code)."""
    url = f"https://np-cnotice-stock.eastmoney.com/api/content/ann?cb=jq&art_code={art_code}&client_source=web"
    req = urllib.request.Request(url, headers=_HEADERS)
    with urllib.request.urlopen(req, timeout=30) as r:
        text = r.read().decode("utf-8", errors="replace")
    m = re.search(r"\((.*)\)", text)
    data = json.loads(m.group(1) if m else text)
    d = data.get("data", {})
    eitime = d.get("eitime", "")
    stock = d.get("security", [{}])[0].get("stock", "") if d.get("security") else ""
    return (art_code, eitime, stock)


def _build_ei_series(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Build a minimal events DataFrame from enriched data."""
    if not rows:
        return empty_events()
    return pd.DataFrame(
        rows,
        columns=[
            "event_id",
            "ts_code",
            "event_type",
            "title_hash",
            "source",
            "published_at",
            "first_seen_at",
            "ann_date",
            "report_date",
            "precision",
            "time_policy",
            "title",
            "source_url",
        ],
    )


def enrich_events(
    events: pd.DataFrame,
    *,
    workers: int = 10,
    dry_run: bool = False,
) -> pd.DataFrame:
    """Enrich events with eastmoney eitime. Returns events with published_at filled."""
    if events.empty:
        LOGGER.warning("No events to enrich.")
        return empty_events()

    # Build art_code → event_id mapping. Only enrich akshare-sourced events
    # that have source_url.
    enriched_rows: list[dict[str, Any]] = []
    art_code_to_index: dict[str, list[int]] = {}

    for idx, row in events.iterrows():
        url = str(row.get("source_url", ""))
        ts_code = str(row.get("ts_code", ""))
        source = str(row.get("source", ""))
        if not url or url in ("", "nan", "None"):
            continue
        if source == "event_live":
            continue  # dragon_tiger has separate timestamp handling
        ac = _extract_art_code(url)
        if not ac:
            continue
        if ac not in art_code_to_index:
            art_code_to_index[ac] = []
        art_code_to_index[ac].append(idx)

    if not art_code_to_index:
        LOGGER.info("No art_codes found to enrich.")
        return empty_events()

    total_art_codes = len(art_code_to_index)
    LOGGER.info(
        "Enriching %d unique art_codes (%d workers)...", total_art_codes, workers
    )

    fetched: dict[str, dict[str, Any]] = {}
    done = 0
    failed = 0

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_fetch_eitime, ac): ac for ac in art_code_to_index}
        for fut in as_completed(futures):
            ac = futures[fut]
            try:
                _code, eitime, stock = fut.result()
                if eitime:
                    fetched[ac] = {"eitime": eitime, "stock": stock}
                else:
                    failed += 1
            except Exception as exc:
                failed += 1
                LOGGER.debug("eitime fetch failed for %s: %s", ac, exc)
            done += 1
            if done % 100 == 0:
                LOGGER.info(
                    "  progress: %d/%d (fail=%d)", done, total_art_codes, failed
                )

    LOGGER.info(
        "Fetched %d/%d art_codes (fail=%d)",
        len(fetched),
        total_art_codes,
        failed,
    )

    if dry_run:
        LOGGER.info("Dry-run: would enrich %d art_codes", len(fetched))
        return empty_events()

    enriched = events.copy()
    for ac, info in fetched.items():
        eitime_str = info["eitime"]
        eitime_ts = pd.Timestamp(eitime_str) if eitime_str else pd.NaT
        for idx in art_code_to_index[ac]:
            enriched.at[idx, "published_at"] = eitime_ts
            enriched.at[idx, "precision"] = "minute"
            enriched.at[idx, "time_policy"] = "source_timestamp"

    enriched_count = int(
        enriched["published_at"].notna().sum() - events["published_at"].notna().sum()
    )
    LOGGER.info("Newly enriched: %d events (now have published_at)", enriched_count)
    return enriched


def _run_id() -> str:
    stamp = now_shanghai()
    suffix = hashlib.sha256(stamp.isoformat().encode()).hexdigest()[:6]
    return f"announcement_pit_enrich_{stamp:%Y%m%d_%H%M%S}_{suffix}"


def _git_sha() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def run(
    start: str | None = None,
    end: str | None = None,
    *,
    workers: int = 10,
    dry_run: bool = False,
    event_root: Path | None = None,
) -> Path:
    events = read_events(start, end, root=event_root)
    LOGGER.info("Read %d cached events", len(events))
    enriched = enrich_events(events, workers=workers, dry_run=dry_run)
    if enriched.empty and not dry_run:
        LOGGER.info("Nothing to write.")
        return _write_run(
            _run_id(),
            start=start,
            end=end,
            events=events,
            enriched=enriched,
            partitions={},
            workers=workers,
            dry_run=dry_run,
        )

    if not dry_run:
        partitions = write_events(enriched, root=event_root)
    else:
        partitions = {}
    return _write_run(
        _run_id(),
        start=start,
        end=end,
        events=events,
        enriched=enriched,
        partitions=partitions,
        workers=workers,
        dry_run=dry_run,
    )


def _write_run(
    run_id: str,
    *,
    start: str | None,
    end: str | None,
    events: pd.DataFrame,
    enriched: pd.DataFrame,
    partitions: dict[str, int],
    workers: int,
    dry_run: bool,
) -> Path:
    output = TEMP_DIR / "research" / run_id
    output.mkdir(parents=True, exist_ok=True)

    before = int(events["published_at"].notna().sum())
    after = (
        int(enriched["published_at"].notna().sum()) if not enriched.empty else before
    )
    result = {
        "run_id": run_id,
        "window": {"start": start, "end": end},
        "events_before_enrich": len(events),
        "published_at_before": before,
        "published_at_after": after,
        "new_minute_precision": after - before,
        "partitions_written": partitions,
        "workers": workers,
        "dry_run": dry_run,
    }
    (output / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    report = [
        f"# 公告 PIT 回填 — {start} 至 {end}",
        "",
        f"- 原事件总数: `{len(events)}`",
        f"- 原有 published_at 非空: `{before}`",
        f"- 回填后 published_at 非空: `{after}`",
        f"- 新增分钟级事件: `{after - before}`",
        f"- 写入分区: `{partitions}`",
        f"- dry_run: `{dry_run}`",
        "",
        "只有通过东财详情 API 查到 eitime 的事件才会被写入。",
        "龙虎榜 (event_live source) 暂不纳入此轮回填。",
    ]
    (output / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    manifest = {
        "run_id": run_id,
        "command": "enrich.py",
        "params": {"start": start, "end": end, "workers": workers, "dry_run": dry_run},
        "started_at": now_shanghai().isoformat(),
        "finished_at": now_shanghai().isoformat(),
        "exit_code": 0,
        "git_sha": _git_sha(),
        "outputs": ["result.json", "report.md", "manifest.json"],
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    return cast("Path", output)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="回填公告 PIT 分钟级时间戳")
    parser.add_argument("--start", default=None)
    parser.add_argument("--end", default=None)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(message)s",
    )
    output = run(
        args.start,
        args.end,
        workers=args.workers,
        dry_run=args.dry_run,
    )
    result = json.loads((output / "result.json").read_text(encoding="utf-8"))
    if args.json:
        print(json.dumps(result, ensure_ascii=False))
    else:
        print(f"回填完成: {output / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
