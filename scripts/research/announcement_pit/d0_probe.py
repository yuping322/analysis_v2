"""D0 source capability probe and 100-row manual verification worksheet.

2026-08-11: akshare_adapter.py/tushare_adapter.py deleted per user
instruction, not migrated. _fetch() already wraps _provider() in
try/except and reports status="import_error", so both providers now
always probe as unavailable rather than crashing.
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

try:
    from .contract import normalise_event_frame
except ImportError:  # direct ``python d0_probe.py`` execution
    from contract import normalise_event_frame  # type: ignore[no-redef]

LOGGER = logging.getLogger("announcement_pit.d0")
_SH_TZ = timezone(timedelta(hours=8), name="Asia/Shanghai")
_TIME_FIELDS = (
    "published_at",
    "publish_time",
    "pub_time",
    "announcement_time",
    "disclosure_time",
    "披露时间",
    "发布时间",
)


def _provider(name: str) -> Any:
    if name == "akshare":
        from analysis_v2.data.akshare_adapter import AKShareDataSource  # noqa: PLC0415

        return AKShareDataSource()
    if name == "tushare":
        from analysis_v2.data.tushare_adapter import TushareDataSource  # noqa: PLC0415

        return TushareDataSource()
    raise ValueError(name)


def _fetch(
    name: str, start: str, end: str, limit: int
) -> tuple[pd.DataFrame, dict[str, Any]]:
    details: dict[str, Any] = {"source": name, "method": "get_stock_announcement"}
    try:
        source = _provider(name)
    except Exception as exc:
        details.update({"status": "import_error", "error": str(exc)})
        return pd.DataFrame(), details
    available = bool(source.is_available()) if hasattr(source, "is_available") else True
    details["configured"] = available
    if not available:
        details.update({"status": "not_configured", "rows": 0})
        return pd.DataFrame(), details
    try:
        frame = source.get_stock_announcement(
            start_date=start,
            end_date=end,
            limit=limit,
        )
        if frame is None:
            frame = pd.DataFrame()
        timestamp_fields = [field for field in _TIME_FIELDS if field in frame.columns]
        timestamp_non_null = 0
        for field in timestamp_fields:
            timestamp_non_null += int(frame[field].notna().sum())
        details.update(
            {
                "status": "ok",
                "rows": len(frame),
                "columns": [str(column) for column in frame.columns],
                "timestamp_fields": timestamp_fields,
                "timestamp_non_null": timestamp_non_null,
                "date_fields": [
                    field
                    for field in ("announce_date", "ann_date", "date", "公告日期")
                    if field in frame.columns
                ],
            }
        )
        return frame, details  # noqa: TRY300
    except Exception as exc:
        LOGGER.warning("%s probe failed: %s", name, exc)
        details.update({"status": "fetch_error", "error": str(exc), "rows": 0})
        return pd.DataFrame(), details


def _manual_sample(frames: dict[str, pd.DataFrame], sample_size: int) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for source, frame in frames.items():
        events = normalise_event_frame(
            frame,
            event_type="periodic_report",
            source=source,
            classify=True,
        )
        if not events.empty:
            rows.append(events)
    columns = [
        "sample_id",
        "ts_code",
        "event_type",
        "title_hash",
        "title",
        "ann_date",
        "source",
        "published_at",
        "reference_published_at",
        "match",
        "reviewer",
        "reviewed_at",
        "notes",
    ]
    if not rows:
        return pd.DataFrame(columns=columns)
    sample = pd.concat(rows, ignore_index=True)
    sample = sample.sort_values(["ann_date", "ts_code"], na_position="last")
    sample = sample.drop_duplicates(
        ["ts_code", "event_type", "title_hash", "source"], keep="first"
    ).head(sample_size)
    sample.insert(0, "sample_id", [f"ANN-{i:04d}" for i in range(1, len(sample) + 1)])
    sample["reference_published_at"] = pd.NaT
    sample["match"] = pd.NA
    sample["reviewer"] = ""
    sample["reviewed_at"] = pd.NaT
    sample["notes"] = ""
    return sample[columns].reset_index(drop=True)


def _apply_reference(
    sample: pd.DataFrame, path: str | None
) -> tuple[pd.DataFrame, dict[str, int]]:
    if not path or sample.empty:
        return sample, {"verified": 0, "matched": 0, "mismatched": 0}
    reference = pd.read_csv(path)
    keys = ["ts_code", "event_type", "title_hash"]
    missing = [key for key in keys if key not in reference.columns]
    if missing or "reference_published_at" not in reference.columns:
        message = (
            "reference CSV must contain "
            "ts_code,event_type,title_hash,reference_published_at"
        )
        raise ValueError(message)
    keep = [
        *keys,
        *[
            "reference_published_at",
            "match",
            "reviewer",
            "reviewed_at",
            "notes",
        ],
    ]
    reference = reference[[column for column in keep if column in reference.columns]]
    merged = sample.drop(
        columns=["reference_published_at", "match", "reviewer", "reviewed_at", "notes"]
    ).merge(reference, on=keys, how="left")
    for column in ("reference_published_at", "reviewed_at"):
        if column in merged:
            merged[column] = pd.to_datetime(merged[column], errors="coerce")
    if "match" not in merged:
        merged["match"] = pd.NA
    verified = merged["reference_published_at"].notna() | merged["match"].notna()
    matched = (
        merged["match"].astype("string").str.lower().isin(["true", "1", "yes", "y"])
    )
    summary = {
        "verified": int(verified.sum()),
        "matched": int((verified & matched).sum()),
        "mismatched": int((verified & ~matched).sum()),
    }
    return merged[sample.columns], summary


def _run_id() -> str:
    stamp = pd.Timestamp.now(tz="Asia/Shanghai").tz_localize(None)
    suffix = hashlib.sha256(stamp.isoformat().encode()).hexdigest()[:6]
    return f"announcement_pit_d0_{stamp:%Y%m%d_%H%M%S}_{suffix}"


def _git_sha() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],  # noqa: S607
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def run_probe(
    start: str,
    end: str,
    *,
    reference_csv: str | None = None,
    sample_size: int = 100,
    limit: int = 5000,
) -> Path:
    frames: dict[str, pd.DataFrame] = {}
    details: list[dict[str, Any]] = []
    for name in ("akshare", "tushare"):
        frame, detail = _fetch(name, start, end, limit)
        frames[name] = frame
        details.append(detail)

    sample = _manual_sample(frames, sample_size)
    sample, verification = _apply_reference(sample, reference_csv)
    timestamp_rows = sum(int(item.get("timestamp_non_null", 0)) for item in details)
    source_registry = [
        {
            "source": "akshare",
            "role": "announcement bridge",
            "status": next(
                (item["status"] for item in details if item["source"] == "akshare"),
                "unknown",
            ),
            "historical_depth": "unknown; requires source-specific range audit",
            "time_authority": "no, until manual 100-row comparison reaches >=95%",
        },
        {
            "source": "tushare",
            "role": "announcements / anns_d",
            "status": next(
                (item["status"] for item in details if item["source"] == "tushare"),
                "unknown",
            ),
            "historical_depth": "unknown; depends on token entitlement and anns_d response",
            "time_authority": "no, until manual 100-row comparison reaches >=95%",
        },
        {
            "source": "cninfo",
            "role": "legal disclosure authority",
            "status": "manual_required",
            "historical_depth": "not probed; no repository client",
            "time_authority": "candidate authority; inspect original disclosure timestamp",
        },
        {
            "source": "exchange_lhb",
            "role": "LHB publication time",
            "status": "manual_required",
            "historical_depth": "not probed; current adapter exposes date only",
            "time_authority": "candidate authority; page access timestamp must be measured",
        },
    ]
    verified = verification["verified"]
    rate = verification["matched"] / verified if verified else None
    if verified >= sample_size and rate is not None and rate >= 0.95:
        decision = "GO_MINUTE_AUTHORITY_CANDIDATE"
    else:
        decision = "PENDING_MANUAL_100_SAMPLE"
    run_id = _run_id()
    output = TEMP_DIR / "research" / run_id
    output.mkdir(parents=True, exist_ok=True)
    sample.to_csv(output / "sample_100.csv", index=False)
    result = {
        "run_id": run_id,
        "window": {"start": start, "end": end},
        "sources": details,
        "source_registry": source_registry,
        "timestamp_rows_observed": timestamp_rows,
        "manual_verification": verification,
        "verification_rate": rate,
        "decision": decision,
        "forward_collection_status": "GO_DATE_PLUS_FIRST_SEEN" if frames else "BLOCKED",
        "event_cache_root": str(CACHE_DIR / "market_data" / "announcement_pit"),
    }
    (output / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    report = [
        f"# 公告 PIT D0 数据源核实 — {start} 至 {end}",
        "",
        f"- 判定：**{decision}**",
        f"- 观察到源时间戳非空行数：`{timestamp_rows}`",
        f"- 人工核验：`{verified}/{sample_size}`，匹配率：`{rate if rate is not None else 'N/A'}`",
        "- 说明：没有把 `first_seen_at` 当作源的 `published_at`。",
        "",
        "## 源对照表",
        "",
        "| source | role | status | historical depth | time authority |",
        "|---|---|---|---|---|",
    ]
    report.extend(
        "| {source} | {role} | {status} | {historical_depth} | {time_authority} |".format(
            **{key: str(value).replace("|", "\\|") for key, value in item.items()}
        )
        for item in source_registry
    )
    report.extend(
        [
            "",
            "## 运行诊断",
            "",
            "```json",
            json.dumps(details, ensure_ascii=False, indent=2, default=str),
            "```",
            "",
            "人工抽样工作表：`sample_100.csv`。填入 `reference_published_at` 和 `match` 后，"
            "重新运行 `--reference-csv` 才会更新 D0 判定。",
        ]
    )
    (output / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    manifest = {
        "run_id": run_id,
        "command": "d0_probe.py",
        "params": {
            "start": start,
            "end": end,
            "reference_csv": reference_csv,
            "sample_size": sample_size,
            "limit": limit,
        },
        "started_at": datetime.now(_SH_TZ).isoformat(),
        "finished_at": datetime.now(_SH_TZ).isoformat(),
        "exit_code": 0,
        "git_sha": _git_sha(),
        "outputs": ["result.json", "report.md", "manifest.json", "sample_100.csv"],
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    return cast("Path", output)


def main(argv: list[str] | None = None) -> int:
    today = datetime.now(_SH_TZ).strftime("%Y-%m-%d")
    parser = argparse.ArgumentParser(description="公告 PIT D0 数据源核实")
    parser.add_argument("--start", default=today)
    parser.add_argument("--end", default=today)
    parser.add_argument("--reference-csv")
    parser.add_argument("--sample-size", type=int, default=100)
    parser.add_argument("--limit", type=int, default=5000)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    output = run_probe(
        args.start,
        args.end,
        reference_csv=args.reference_csv,
        sample_size=args.sample_size,
        limit=args.limit,
    )
    if args.json:
        print((output / "result.json").read_text(encoding="utf-8"))
    else:
        print(f"D0 完成：{output / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
