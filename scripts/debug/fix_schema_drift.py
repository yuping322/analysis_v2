#!/usr/bin/env python3
"""
Fix schema drift across all tables in data_cache/market_data/.

Reads each parquet file individually, unifies types to the registered
CacheTable schema, removes columns missing from the schema, adds missing
columns as nulls, and rewrites each file with a consistent schema.

Usage:
    python scripts/debug/fix_schema_drift.py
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
logger = logging.getLogger("schema_fix")

PROJECT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from analysis_v2.core.schemas import TABLES  # noqa: E402

_TYPE_MAP: dict[str, pa.DataType] = {
    "string": pa.string(),
    "float64": pa.float64(),
    "double": pa.float64(),
    "int64": pa.int64(),
    "date": pa.date32(),
}


def _build_canonical(table_name: str) -> tuple[pa.Schema, str, str] | None:
    ct = TABLES.get_or_none(table_name)
    if ct is None:
        return None
    fields = []
    for col_name, col_type in ct.schema.items():
        pa_type = _TYPE_MAP.get(col_type)
        if pa_type is None:
            logger.warning("Unknown type %r for %s.%s", col_type, table_name, col_name)
            pa_type = pa.string()
        fields.append(pa.field(col_name, pa_type))
    return pa.schema(fields), ct.storage_layer, ct.partition_by


def _fix_one_file(
    fpath: Path,
    canonical: pa.Schema,
    partition_col: str | None,
) -> bool:
    """Rewrite *fpath* with schema matching the canonical one."""
    try:
        df = pd.read_parquet(fpath)

        # Remove partition column from data (it's encoded in the directory path)
        if partition_col and partition_col in df.columns:
            df = df.drop(columns=[partition_col])

        can_names = set(canonical.names)

        # Drop extra columns not in the registered schema
        extra = [c for c in df.columns if c not in can_names]
        if extra:
            df = df.drop(columns=extra)

        # Add missing columns (fill with None, or "" for _source)
        for col in can_names:
            if col == partition_col:
                continue
            if col not in df.columns:
                df[col] = "" if col == "_source" else None

        # Reorder columns to match canonical (excluding partition_col)
        ordered = [c for c in canonical.names if c != partition_col]
        df = df[ordered]

        # Build a schema without the partition column for writing
        write_schema = pa.schema(
            [canonical.field(c) for c in ordered]
        )

        table = pa.Table.from_pandas(df, schema=write_schema)
        pq.write_table(table, fpath)
        return True
    except Exception as exc:
        logger.error("  FAIL %s: %s", fpath.relative_to(fpath.parent.parent.parent) if len(fpath.parents) > 3 else fpath.name, exc)
        return False


def fix_table(table_name: str) -> None:
    """Unify all parquet files under *table_name* to the canonical schema."""
    result = _build_canonical(table_name)
    if result is None:
        logger.info("SKIP %s: not in registry", table_name)
        return

    canonical, storage_layer, partition_col = result
    table_dir = PROJECT / "data_cache" / "market_data" / storage_layer / table_name
    if not table_dir.is_dir():
        logger.info("SKIP %s: directory not found", table_name)
        return

    # Gather parquet files under partition dirs
    pq_files = sorted(table_dir.rglob("*.parquet"))
    if not pq_files:
        subdirs = [d for d in table_dir.iterdir() if d.is_dir() and not d.name.startswith("_")]
        if subdirs:
            logger.info("EMPTY %s: %d partitions, no .parquet files", table_name, len(subdirs))
        else:
            logger.info("EMPTY %s: no data", table_name)
        return

    logger.info("%s (%d files, part=%s) …", table_name, len(pq_files), partition_col)

    fixed = errors = 0
    t0 = time.time()
    for fpath in pq_files:
        try:
            ok = _fix_one_file(fpath, canonical, partition_col)
            if ok:
                fixed += 1
            else:
                errors += 1
        except Exception as exc:
            logger.error("  ERROR %s: %s", fpath.relative_to(table_dir), exc)
            errors += 1

    elapsed = time.time() - t0
    logger.info("DONE %s: %d fixed, %d errors (%.1fs)", table_name, fixed, errors, elapsed)


# ── Tables with actual type drift in their parquet files ──────────
DRIFT_TABLES = [
    "top_shareholders",
    "index_weight",
    "industry_daily",
    "bond_yield",
    "fund_nav",
    "block_trade",
    "dragon_tiger_detail",
    "gold_price",
    "index_valuation",
    "index_monthly",
    "index_weekly",
    "limit_down_pool",
    "limit_up_pool",
    # Also clean up metadata-only diffs for consistency
    "adj_factor",
    "cpi_data",
    "dragon_tiger",
    "fund_portfolio",
    "gdp_data",
    "limit_data",
    "m2_supply",
]


def main() -> None:
    logger.info("Starting schema drift fix on %d tables", len(DRIFT_TABLES))
    for name in DRIFT_TABLES:
        fix_table(name)
    logger.info("All done.")


if __name__ == "__main__":
    main()
