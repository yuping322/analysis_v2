"""Backfill `pub_date` column for quarterly financial tables.

For each partition of `finance_indicators`, `financial_cashflow`,
`financial_balance`, `financial_income`:
  - Read the parquet
  - If `pub_date` missing -> insert as `pd.NaT` after `report_date`
  - If `pub_date` exists with object dtype -> coerce to datetime
  - If `pub_date` is all NaT but `announce_date` (float YYYYMMDD) exists with
    values -> populate `pub_date` from `announce_date`
  - Reorder columns: schema columns first (in schema order), extras after.
    No columns are dropped.
  - Write back if changed (idempotent)

Usage:
    uv run python3 scripts/migrate/backfill_pub_date_column.py
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from analysis_v2.core.schemas.quarterly import (
    FINANCE_INDICATORS,
    FINANCIAL_BALANCE,
    FINANCIAL_CASHFLOW,
    FINANCIAL_INCOME,
)

TABLES = [
    FINANCE_INDICATORS,
    FINANCIAL_INCOME,
    FINANCIAL_BALANCE,
    FINANCIAL_CASHFLOW,
]

QUARTERLY_ROOT = Path("data_cache/market_data/quarterly")
MAX_WORKERS = 4
LOG_EVERY = 20
ANN_DATE_COLS = (
    "announce_date",
    "f_ann_date",
    "ann_date",
    "NOTICE_DATE",
    "notice_date",
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger("backfill_pub_date")


def _try_populate_pub_date(df: pd.DataFrame) -> bool:
    """If pub_date is all-NaT and an announce_date-like column has values,
    populate pub_date from it. Returns True if populated."""
    if not df["pub_date"].isna().all():
        return False
    for src_col in ANN_DATE_COLS:
        if src_col not in df.columns:
            continue
        src_series = df[src_col]
        if src_series.dtype.kind in ("f", "i"):
            parsed = pd.to_datetime(
                src_series.astype("Int64").astype(str),
                format="%Y%m%d",
                errors="coerce",
            )
        else:
            parsed = pd.to_datetime(src_series, errors="coerce")
        if parsed.notna().any():
            df["pub_date"] = parsed
            return True
    return False


def _process_partition(parquet_path: str, schema_cols: list[str]) -> str:
    """Return status in {skipped, missing_pub_date, coerced, populated, reordered}."""
    df = pd.read_parquet(parquet_path)
    cols = list(df.columns)
    changed = False
    status = "skipped"

    if "pub_date" not in cols:
        idx = cols.index("report_date") + 1 if "report_date" in cols else 0
        df.insert(idx, "pub_date", pd.NaT)
        changed = True
        status = "missing_pub_date"

    if df["pub_date"].dtype == "object":
        df["pub_date"] = pd.to_datetime(df["pub_date"], errors="coerce")
        changed = True
        if status == "skipped":
            status = "coerced"

    if _try_populate_pub_date(df):
        changed = True
        if status in {"skipped", "coerced"}:
            status = "populated"

    schema_known = [c for c in schema_cols if c in df.columns]
    extra = [c for c in df.columns if c not in schema_cols]
    new_order = schema_known + extra
    if list(df.columns) != new_order:
        df = df[new_order]
        changed = True
        if status == "skipped":
            status = "reordered"

    if not changed:
        return "skipped"

    tmp_path = Path(parquet_path + ".tmp")
    df.to_parquet(tmp_path, index=False, compression="snappy")
    tmp_path.replace(parquet_path)
    return status


def _process_table(table) -> dict[str, int]:
    table_name = table.name
    schema_cols = list(table.schema.keys())
    root = QUARTERLY_ROOT / table_name
    partitions = sorted(str(p) for p in root.rglob("data.parquet"))
    log.info(
        "table=%s partitions=%d schema_cols=%d",
        table_name,
        len(partitions),
        len(schema_cols),
    )

    counts: dict[str, int] = {
        "skipped": 0,
        "missing_pub_date": 0,
        "coerced": 0,
        "populated": 0,
        "reordered": 0,
        "written_total": 0,
    }
    done = 0

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {
            pool.submit(_process_partition, p, schema_cols): p for p in partitions
        }
        for fut in as_completed(futures):
            status = fut.result()
            done += 1
            counts[status] = counts.get(status, 0) + 1
            if status != "skipped":
                counts["written_total"] += 1
            if done % LOG_EVERY == 0 or done == len(partitions):
                log.info(
                    "table=%s progress=%d/%d written=%d",
                    table_name,
                    done,
                    len(partitions),
                    counts["written_total"],
                )

    return counts


def main() -> None:
    log.info("Starting pub_date backfill")
    summary: dict[str, dict[str, int]] = {}
    for table in TABLES:
        log.info("=" * 60)
        summary[table.name] = _process_table(table)

    log.info("=" * 60)
    log.info("Summary:")
    for table_name, counts in summary.items():
        log.info(
            "table=%s written=%d skipped=%d missing_pub_date=%d coerced=%d populated=%d reordered=%d",
            table_name,
            counts["written_total"],
            counts["skipped"],
            counts.get("missing_pub_date", 0),
            counts.get("coerced", 0),
            counts.get("populated", 0),
            counts.get("reordered", 0),
        )


if __name__ == "__main__":
    main()
