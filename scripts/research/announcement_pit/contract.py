"""PIT event contract and storage helpers for the announcement research plan.

The contract deliberately keeps ``published_at`` and ``first_seen_at``
separate.  A date-only provider response is never promoted to a timestamp.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from pathlib import Path

import pandas as pd

from analysis_v2.core.config import CACHE_DIR

EVENT_TYPES = (
    "performance_forecast",
    "performance_express",
    "periodic_report",
    "dividend",
    "dragon_tiger",
)

PIT_COLUMNS = (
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
)

_SH_TZ = timezone(timedelta(hours=8), name="Asia/Shanghai")
_TIME_RE = re.compile(r"(?:^|[ T])\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?")
_NON_WORD_RE = re.compile(r"[^\w\u4e00-\u9fff]+", flags=re.UNICODE)

_ALIASES: dict[str, tuple[str, ...]] = {
    "ts_code": ("ts_code", "symbol", "code", "股票代码", "证券代码"),
    "ann_date": (
        "ann_date",
        "announce_date",
        "announcement_date",
        "date",
        "trade_date",
        "公告日期",
        "公告日",
        "上榜日",
    ),
    "report_date": ("report_date", "end_date", "报告期", "报告期末"),
    "title": ("title", "公告标题", "标题", "name", "证券简称"),
    "source_url": ("source_url", "url", "link", "网址", "公告链接"),
    "published_at": (
        "published_at",
        "publish_time",
        "pub_time",
        "announcement_time",
        "disclosure_time",
        "披露时间",
        "发布时间",
    ),
    "time": ("time", "发布时间", "披露时间"),
}


def now_shanghai() -> pd.Timestamp:
    """Return a timezone-naive Asia/Shanghai timestamp for Parquet storage."""

    return pd.Timestamp.now(tz="Asia/Shanghai").tz_localize(None)


def _first_series(frame: pd.DataFrame, names: tuple[str, ...]) -> pd.Series:
    for name in names:
        if name in frame.columns:
            return frame[name]
    return pd.Series(pd.NA, index=frame.index, dtype="object")


def _normalise_symbol(value: Any) -> str:
    text = "" if pd.isna(value) else str(value).strip().upper()
    if not text:
        return ""
    if "." in text:
        return text
    digits = re.sub(r"\D", "", text)
    if len(digits) == 6:
        if digits.startswith(("6", "68")):
            return f"{digits}.SH"
        if digits.startswith(("8", "4")):
            return f"{digits}.BJ"
        return f"{digits}.SZ"
    return text


def _normalise_title(value: Any) -> str:
    if value is None or pd.isna(value):
        value = ""
    return _NON_WORD_RE.sub("", str(value)).lower()


def title_hash(value: Any) -> str:
    """Hash a title using the coarse first-period de-duplication rule."""

    return hashlib.sha256(_normalise_title(value).encode("utf-8")).hexdigest()


def _timestamp_from_value(value: Any) -> pd.Timestamp | None:
    if value is None or pd.isna(value):
        return None
    if isinstance(value, (datetime, pd.Timestamp)):
        ts = pd.Timestamp(value)
        if ts.tzinfo is not None:
            ts = ts.tz_convert("Asia/Shanghai").tz_localize(None)
        return ts
    text = str(value).strip()  # type: ignore[unreachable]
    if not _TIME_RE.search(text):
        return None
    if not re.search(r"\d{4}[-/]\d{1,2}[-/]\d{1,2}", text):
        return None
    ts = pd.to_datetime(text, errors="coerce")
    if pd.isna(ts):
        return None
    ts = pd.Timestamp(ts)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("Asia/Shanghai").tz_localize(None)
    return ts


def _date_series(series: pd.Series, default_date: str | None) -> pd.Series:
    parsed = pd.to_datetime(series, errors="coerce")
    if default_date is not None:
        parsed = parsed.fillna(pd.Timestamp(default_date))
    return parsed.dt.normalize()


def _published_series(
    frame: pd.DataFrame,
    ann_dates: pd.Series,
) -> pd.Series:
    direct = _first_series(frame, _ALIASES["published_at"])
    result: list[pd.Timestamp | None] = []
    for idx, value in direct.items():
        parsed = _timestamp_from_value(value)
        if parsed is None:
            time_value = _first_series(frame, _ALIASES["time"]).loc[idx]
            if isinstance(time_value, str) and re.fullmatch(
                r"\d{1,2}:\d{2}(?::\d{2})?", time_value.strip()
            ):
                base = ann_dates.loc[idx]
                if pd.notna(base):
                    parsed_time = pd.to_datetime(time_value, errors="coerce")
                    if pd.notna(parsed_time):
                        parsed = pd.Timestamp.combine(base.date(), parsed_time.time())
        result.append(parsed)
    return pd.Series(result, index=frame.index, dtype="datetime64[ns]")


def classify_announcement(title: Any, category: Any = "") -> str | None:
    """Classify a broad announcement feed into the five first-phase types."""

    title_text = "" if title is None or pd.isna(title) else str(title)
    category_text = "" if category is None or pd.isna(category) else str(category)
    text = f"{title_text} {category_text}"
    if any(k in text for k in ("业绩预告", "业绩预增", "业绩预减", "业绩扭亏")):
        return "performance_forecast"
    if any(k in text for k in ("业绩快报", "业绩速報")):
        return "performance_express"
    if any(
        k in text
        for k in (
            "年度报告",
            "年报",
            "半年度报告",
            "半年报",
            "季度报告",
            "季报",
            "定期报告",
        )
    ):
        return "periodic_report"
    if any(
        k in text for k in ("分红", "派息", "权益分派", "除权除息", "利润分配", "送转")
    ):
        return "dividend"
    return None


def empty_events() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "event_id": pd.Series(dtype="string"),
            "ts_code": pd.Series(dtype="string"),
            "event_type": pd.Series(dtype="string"),
            "title_hash": pd.Series(dtype="string"),
            "source": pd.Series(dtype="string"),
            "published_at": pd.Series(dtype="datetime64[ns]"),
            "first_seen_at": pd.Series(dtype="datetime64[ns]"),
            "ann_date": pd.Series(dtype="datetime64[ns]"),
            "report_date": pd.Series(dtype="datetime64[ns]"),
            "precision": pd.Series(dtype="string"),
            "time_policy": pd.Series(dtype="string"),
            "title": pd.Series(dtype="string"),
            "source_url": pd.Series(dtype="string"),
        }
    )


def normalise_event_frame(  # noqa: PLR0913
    frame: pd.DataFrame | None,
    *,
    event_type: str,
    source: str,
    first_seen_at: pd.Timestamp | None = None,
    default_date: str | None = None,
    classify: bool = False,
) -> pd.DataFrame:
    """Convert a provider frame to the versioned PIT event contract."""

    if event_type not in EVENT_TYPES:
        message = "unsupported event_type"
        raise ValueError(message)
    if frame is None or frame.empty:
        return empty_events()
    raw = frame.copy()
    if isinstance(raw.index, pd.DatetimeIndex) and raw.index.name:
        raw = raw.reset_index()
    raw = raw.reset_index(drop=True)

    ann_raw = _first_series(raw, _ALIASES["ann_date"])
    ann_dates = _date_series(ann_raw, default_date)
    report_dates = _date_series(_first_series(raw, _ALIASES["report_date"]), None)
    symbols = _first_series(raw, _ALIASES["ts_code"]).map(_normalise_symbol)
    titles = _first_series(raw, _ALIASES["title"]).fillna("").astype(str).str.strip()
    urls = _first_series(raw, _ALIASES["source_url"]).fillna("").astype(str)
    published = _published_series(raw, ann_dates)
    seen = first_seen_at or now_shanghai()

    rows: list[dict[str, Any]] = []
    category_series = _first_series(raw, ("category", "公告类型", "type"))
    for idx in raw.index:
        row_event_type = event_type
        if classify:
            row_event_type = (
                classify_announcement(titles.loc[idx], category_series.loc[idx]) or ""
            )
            if not row_event_type:
                continue
        ann_date = ann_dates.loc[idx]
        ts_code = symbols.loc[idx]
        title = titles.loc[idx]
        hash_value = title_hash(title)
        event_key = "|".join(
            (
                ts_code,
                row_event_type,
                str(ann_date.date()) if pd.notna(ann_date) else "",
                hash_value,
                source,
            )
        )
        published_at = published.loc[idx]
        precision = "minute" if pd.notna(published_at) else "date"
        time_policy = "source_timestamp" if precision == "minute" else "unknown"
        rows.append(
            {
                "event_id": hashlib.sha256(event_key.encode("utf-8")).hexdigest(),
                "ts_code": ts_code,
                "event_type": row_event_type,
                "title_hash": hash_value,
                "source": source,
                "published_at": published_at,
                "first_seen_at": seen,
                "ann_date": ann_date,
                "report_date": report_dates.loc[idx],
                "precision": precision,
                "time_policy": time_policy,
                "title": title,
                "source_url": urls.loc[idx],
            }
        )
    if not rows:
        return empty_events()
    result = pd.DataFrame(rows, columns=PIT_COLUMNS)
    for column in ("published_at", "first_seen_at", "ann_date", "report_date"):
        result[column] = pd.to_datetime(result[column], errors="coerce")
    return result.drop_duplicates("event_id", keep="last").reset_index(drop=True)


def merge_events(*frames: pd.DataFrame) -> pd.DataFrame:
    valid = [frame for frame in frames if frame is not None and not frame.empty]
    if not valid:
        return empty_events()
    merged = pd.concat(valid, ignore_index=True)
    for column in PIT_COLUMNS:
        if column not in merged:
            merged[column] = pd.NA
    return merged[list(PIT_COLUMNS)].drop_duplicates("event_id", keep="last")


def event_cache_dir() -> Path:
    return cast("Path", CACHE_DIR / "market_data" / "announcement_pit")


def _partition_value(value: Any) -> str:
    if pd.isna(value):
        return "unknown"
    return str(pd.Timestamp(value).strftime("%Y-%m-%d"))


def write_events(events: pd.DataFrame, root: Path | None = None) -> dict[str, int]:
    """Append events by ann_date without deleting other partitions."""

    if events is None or events.empty:
        return {}
    target_root = root or event_cache_dir()
    target_root.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    for partition, part in events.groupby(
        events["ann_date"].map(_partition_value), sort=True
    ):
        target_dir = target_root / f"ann_date={partition}"
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / "data.parquet"
        if target.exists():
            existing = pd.read_parquet(target)
            merged_part = merge_events(existing, part)
        else:
            merged_part = merge_events(part)
        temp = target.with_suffix(".tmp.parquet")
        merged_part.to_parquet(temp, index=False)
        temp.replace(target)
        counts[partition] = len(merged_part)
    return counts


def read_events(
    start: str | None = None,
    end: str | None = None,
    root: Path | None = None,
) -> pd.DataFrame:
    target_root = root or event_cache_dir()
    if not target_root.exists():
        return empty_events()
    start_ts = pd.Timestamp(start) if start else None
    end_ts = pd.Timestamp(end) if end else None
    frames: list[pd.DataFrame] = []
    for path in sorted(target_root.glob("ann_date=*/data.parquet")):
        value = path.parent.name.removeprefix("ann_date=")
        if value != "unknown":
            date = pd.Timestamp(value)
            if start_ts is not None and date < start_ts:
                continue
            if end_ts is not None and date > end_ts:
                continue
        frames.append(pd.read_parquet(path))
    if not frames:
        return empty_events()
    return (
        merge_events(*frames)
        .sort_values(["ann_date", "ts_code"], na_position="last")
        .reset_index(drop=True)
    )


def event_to_json(row: pd.Series) -> dict[str, Any]:
    result = row.to_dict()
    for key, value in result.items():
        if isinstance(value, (pd.Timestamp, datetime)):
            result[key] = value.isoformat()
    return dict(json.loads(json.dumps(result, default=str)))
