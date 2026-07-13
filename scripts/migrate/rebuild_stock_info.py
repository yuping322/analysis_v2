"""Rebuild stock_info partitions to the unified 8-column schema.

Schema (after meta.py update):
    symbol, name, industry, list_date, delist_date, special_name, fetch_date, _source

Idempotent: partitions already conforming to schema are skipped.
"""

from __future__ import annotations

import logging
import re
import shutil
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

SCHEMA_COLS: list[str] = [
    "symbol",
    "name",
    "industry",
    "list_date",
    "delist_date",
    "special_name",
    "fetch_date",
    "_source",
]

ROOT = Path(__file__).resolve().parents[2]
TABLE_DIR = ROOT / "data_cache" / "market_data" / "meta" / "stock_info"
LEGACY_FILE = TABLE_DIR / "stock_info.parquet"
LEGACY_FETCH_DATE = "1990-01-01"
PART_RE = re.compile(r"fetch_date=(\d{4}-\d{2}-\d{2})")


def _coerce_dates(df: pd.DataFrame) -> pd.DataFrame:
    for col in ("list_date", "delist_date", "fetch_date"):
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce").dt.date
    return df


def _finalize(
    df: pd.DataFrame, fetch_date: date, source: str = "tushare"
) -> pd.DataFrame:
    for col in SCHEMA_COLS:
        if col not in df.columns:
            df[col] = pd.NA
    if "symbol" in df.columns and df["symbol"].isna().any() and "ts_code" in df.columns:
        mask = df["symbol"].isna()
        df.loc[mask, "symbol"] = df.loc[mask, "ts_code"]
    df = df[SCHEMA_COLS].copy()
    df["fetch_date"] = df["fetch_date"].fillna(fetch_date)
    df["_source"] = df["_source"].fillna(source)
    return _coerce_dates(df)


def _write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(table, path, compression="snappy")


def _migrate_legacy() -> None:
    if not LEGACY_FILE.exists():
        logger.info("no legacy root file, skipping legacy migration")
        return
    logger.info("migrating legacy file: %s", LEGACY_FILE)
    df = pd.read_parquet(LEGACY_FILE)
    logger.info("  legacy cols=%s rows=%d", list(df.columns), len(df))
    mtime = datetime.fromtimestamp(LEGACY_FILE.stat().st_mtime, tz=timezone.utc)
    fetch_date = mtime.date()
    df = _finalize(df, fetch_date=fetch_date, source="tushare")
    out_dir = TABLE_DIR / f"fetch_date={fetch_date.isoformat()}"
    out_path = out_dir / "data.parquet"
    if out_path.exists():
        existing = pd.read_parquet(out_path)
        combined = pd.concat([existing, df], ignore_index=True)
        combined = combined.drop_duplicates(
            subset=["symbol", "fetch_date"], keep="last"
        )
        combined = _finalize(combined, fetch_date=fetch_date, source="tushare")
        _write_parquet(combined, out_path)
        logger.info(
            "  merged with existing partition %s (%d rows)", out_path, len(combined)
        )
    else:
        _write_parquet(df, out_path)
        logger.info("  wrote %s (%d rows)", out_path, len(df))
    backup = LEGACY_FILE.with_suffix(".parquet.bak")
    shutil.move(str(LEGACY_FILE), str(backup))
    logger.info("  moved legacy file to %s", backup)


def _normalize_partition(part_dir: Path) -> None:
    m = PART_RE.search(part_dir.name)
    if not m:
        logger.warning("skipping non-partition dir: %s", part_dir)
        return
    part_date_str = m.group(1)
    part_date = datetime.strptime(part_date_str, "%Y-%m-%d").date()
    data_path = part_dir / "data.parquet"
    if not data_path.exists():
        logger.warning("no data.parquet in %s, skipping", part_dir)
        return
    df = pd.read_parquet(data_path)
    logger.info(
        "partition %s: cols=%s rows=%d", part_date_str, list(df.columns), len(df)
    )
    if list(df.columns) == SCHEMA_COLS:
        logger.info("  already conforms, skip")
        return
    df = _finalize(df, fetch_date=part_date, source="tushare")
    _write_parquet(df, data_path)
    logger.info("  rewrote %s cols=%s rows=%d", data_path, list(df.columns), len(df))


def main() -> None:
    if not TABLE_DIR.exists():
        logger.error("stock_info dir not found: %s", TABLE_DIR)
        return
    _migrate_legacy()
    for child in sorted(TABLE_DIR.iterdir()):
        if child.is_dir() and child.name.startswith("fetch_date="):
            _normalize_partition(child)
        elif child.is_file() and child.name == "stock_info.parquet":
            logger.warning("found unexpected root file after migration: %s", child)
    logger.info("done")


if __name__ == "__main__":
    main()
