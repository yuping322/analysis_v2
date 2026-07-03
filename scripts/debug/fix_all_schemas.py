#!/usr/bin/env python3
"""Fix ALL tables: drop Hive partition column from parquet file data.

The root issue: every parquet file inside a Hive-partitioned directory
(e.g. date=2026-01-01/data.parquet) ALSO contains the partition column
in its data. PyArrow detects the directory-based partition AND the
file-based column, then fails on type mismatch (date32 vs dictionary<string>).

Fix: drop the partition column from the file data so pyarrow only reads
it from the directory path.
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("schema_fix_all")

PROJECT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from analysis_v2.core.schemas import TABLES

_TYPE_MAP: dict[str, pa.DataType] = {
    "string": pa.string(),
    "float64": pa.float64(),
    "double": pa.float64(),
    "int64": pa.int64(),
    "date": pa.date32(),
}


def fix_all() -> None:
    all_tables = TABLES.list_all()
    total_fixed = 0
    total_skipped = 0
    total_errors = 0

    for table_name, ct in sorted(all_tables.items()):
        table_dir = PROJECT / "data_cache" / "market_data" / ct.storage_layer / table_name
        if not table_dir.is_dir():
            continue

        # Get canonical types (skipping partition column)
        can_schema_parts = {}
        for col_name, col_type in ct.schema.items():
            pa_type = _TYPE_MAP.get(col_type, pa.string())
            can_schema_parts[col_name] = pa_type
        partition_col = ct.partition_by

        pq_files = sorted(table_dir.rglob("*.parquet"))
        if not pq_files:
            continue

        fixed = skipped = errors = 0
        t0 = time.time()

        for fpath in pq_files:
            try:
                # Fast check: does the partition column exist in the file?
                file_schema = pq.read_schema(fpath)
                if partition_col not in file_schema.names:
                    skipped += 1
                    continue

                # Fix: read with pandas (handles type coercion), drop partition col, write back
                df = pd.read_parquet(fpath)

                # Drop the partition column from the data
                if partition_col in df.columns:
                    df = df.drop(columns=[partition_col])

                # Drop extra columns
                extra = [c for c in df.columns if c not in can_schema_parts]
                if extra:
                    df = df.drop(columns=extra)

                # Add missing columns
                for col in can_schema_parts:
                    if col not in df.columns:
                        df[col] = "" if col == "_source" else None

                # Reorder to match canonical (skip partition col)
                ordered = [c for c in ct.schema if c != partition_col]
                df = df[ordered]

                # Build write schema without partition column
                write_fields = [pa.field(c, can_schema_parts[c]) for c in ordered]
                write_schema = pa.schema(write_fields)

                table = pa.Table.from_pandas(df, schema=write_schema)
                pq.write_table(table, fpath)
                fixed += 1

            except Exception as exc:
                rel = fpath.relative_to(table_dir.parent.parent) if len(fpath.parents) > 2 else fpath.name
                if "Unable to merge" in str(exc):
                    logger.error("  STILL-BROKEN %s: %s", rel, exc)
                else:
                    logger.error("  ERROR %s: %s", rel, exc)
                errors += 1

        elapsed = time.time() - t0
        if fixed > 0 or errors > 0:
            logger.info(
                "%s: %d fixed, %d skipped, %d errors (%.1fs)",
                table_name, fixed, skipped, errors, elapsed,
            )
        total_fixed += fixed
        total_skipped += skipped
        total_errors += errors

    logger.info(
        "TOTAL: %d fixed, %d skipped, %d errors across %d tables",
        total_fixed, total_skipped, total_errors, len(all_tables),
    )


if __name__ == "__main__":
    fix_all()
