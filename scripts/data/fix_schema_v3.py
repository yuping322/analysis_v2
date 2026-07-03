#!/usr/bin/env python3
"""
Schema normalization v3 — fixes all remaining P0/P1 issues across ALL tables.

P0 - SCHEMA BREAKING (duplicate columns → pq.read_table() fails):
  1. stk_limit_price: ALL 3275 partitions have duplicate 'date' column
     (position 0=timestamp[us]; position 4=dictionary<values=string>)
  2. limit_list: 1 partition has duplicate 'date' column

P1 - TYPE INCONSISTENCIES (safe merge but schema-not-normalized):
  3. stock_valuation: date32[day]↔timestamp[us], large_string↔string, null↔double
  4. adj_factor: date32[day]↔timestamp[us], large_string↔string, column order variant
  5. money_flow: date32[day]↔timestamp[us], large_string↔string, int64↔double
  6. industry_daily: date32[day]↔timestamp[us], int64↔double
  7. daily_basic: large_string↔string, null↔double

Usage: uv run python3 scripts/data/fix_schema_v3.py [--dry-run] [--verbose]
       Add --skip-unless-dups to only check/remove duplicate columns (faster)
"""
from __future__ import annotations
import os
import shutil
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent.parent
DDIR = ROOT / "data_cache" / "market_data" / "daily"
BDIR = ROOT / "data_cache" / "_backups_schema_v3"
DRY = "--dry-run" in sys.argv
VB = "--verbose" in sys.argv
SKIP_UNLESS_DUPS = "--skip-unless-dups" in sys.argv
BDIR.mkdir(parents=True, exist_ok=True)

# ── Canonical type mapping ─────────────────────────────────────
TIMESTAMP_COLS = frozenset({"date"})
STRING_COLS = frozenset({"symbol", "code", "ts_code", "stock_code", "trade_date",
                        "_source"})

NULLABLE_DOUBLE_TABLES = {
    "stock_valuation": frozenset({"circulating_shares", "total_shares",
                                  "pcf_ratio", "peg_ratio"}),
    "daily_basic": frozenset({"pcf_ttm", "pe_lyr"}),
}

INT_TO_DOUBLE_TABLES = {
    "money_flow": frozenset({"large_net_inflow", "medium_net_inflow",
                              "net_inflow", "super_large_net_inflow"}),
    "industry_daily": frozenset({"volume"}),
}


def log(m, force=False):
    if force or DRY or VB:
        print(f"[{datetime.now():%H:%M:%S}] {m}", flush=True)


def backup_partition(tname: str, ds: str, p: Path):
    b = BDIR / tname
    b.mkdir(parents=True, exist_ok=True)
    src = p / "data.parquet"
    if src.exists():
        dst = b / f"{ds}.parquet"
        if not dst.exists():
            shutil.copy2(src, dst)


def _normalize_table(tbl: pa.Table, tname: str, ds_date: datetime | None = None,
                     filename_date: str | None = None) -> pa.Table:
    if ds_date is None and filename_date is not None:
        ds_date = datetime.strptime(filename_date, "%Y-%m-%d")

    # Step 1: remove duplicate column names (keep first occurrence)
    seen: set[str] = set()
    dedup_indices = []
    for i, nm in enumerate(tbl.column_names):
        if nm not in seen:
            seen.add(nm)
            dedup_indices.append(i)
    deduped = pa.Table.from_arrays(
        [tbl.column(i) for i in dedup_indices],
        names=[tbl.column_names[i] for i in dedup_indices],
        metadata=tbl.schema.metadata,
    )
    tbl = deduped

    # Step 2: type normalization column by column
    nullable_double_cols = NULLABLE_DOUBLE_TABLES.get(tname, frozenset())
    int_to_double_cols = INT_TO_DOUBLE_TABLES.get(tname, frozenset())

    new_arrays = []
    new_names = []
    for i, cn in enumerate(tbl.column_names):
        arr = tbl.column(i)
        ct = arr.type
        new_type = None

        # timestamp normalization
        if cn in TIMESTAMP_COLS:
            if pa.types.is_date32(ct):
                new_type = pa.timestamp("us")
            elif pa.types.is_dictionary(ct) and ct.value_type == pa.utf8():
                arr = arr.cast(pa.utf8())
                arr = pa.array(
                    [datetime.strptime(v.as_py(), "%Y-%m-%d") if v.as_py() else None
                     for v in arr],
                    type=pa.timestamp("us"),
                )
                new_type = None

        # string normalization
        if cn in STRING_COLS:
            if pa.types.is_large_string(ct):
                new_type = pa.utf8()

        # nullable double normalization
        if cn in nullable_double_cols:
            if pa.types.is_null(ct):
                new_type = pa.float64()

        # int → double normalization
        if cn in int_to_double_cols:
            if pa.types.is_int64(ct) or pa.types.is_int32(ct) or pa.types.is_int8(ct):
                new_type = pa.float64()

        # dictionary<string> → string
        if pa.types.is_dictionary(ct) and ct.value_type == pa.utf8() and cn not in TIMESTAMP_COLS:
            new_type = pa.utf8()

        if new_type is not None:
            try:
                arr = arr.cast(new_type)
            except Exception as e:
                log(f"    WARN: cast col={cn} {ct}→{new_type} failed: {e}", force=True)

        new_arrays.append(arr)
        new_names.append(cn)

    return pa.table(dict(zip(new_names, new_arrays)))


# ── Table fixers ────────────────────────────────────────────────


def fix_duplicate_date_cols(tname: str) -> int:
    d = DDIR / tname
    if not d.is_dir():
        return 0
    pts = sorted([p for p in d.iterdir() if p.name.startswith("date=")])
    fixed = 0
    for p in pts:
        ds = p.name.replace("date=", "")
        dp = p / "data.parquet"
        if not dp.exists():
            continue
        try:
            pf = pq.ParquetFile(dp)
            s = pf.schema_arrow
            n_dates = s.names.count("date")
            if n_dates <= 1:
                continue

            if not DRY:
                backup_partition(tname, ds, p)
            log(f"  {tname}/{ds}: {n_dates} date cols → fix", force=True)

            if DRY:
                fixed += 1
                continue

            tbls = []
            for gi in range(pf.metadata.num_row_groups):
                t = pf.read_row_group(gi)
                t = _normalize_table(t, tname)
                tbls.append(t)
            combined = pa.concat_tables(tbls, promote_options="permissive")
            pq.write_table(combined, dp, version="2.6")
            fixed += 1

        except Exception as e:
            log(f"  ERROR {tname}/{ds}: {e}", force=True)

    return fixed


def fix_type_normalization(tname: str) -> int:
    d = DDIR / tname
    if not d.is_dir():
        return 0
    pts = sorted([p for p in d.iterdir() if p.name.startswith("date=")])
    fixed = 0

    for p in pts:
        ds = p.name.replace("date=", "")
        dp = p / "data.parquet"
        if not dp.exists():
            continue
        try:
            pf = pq.ParquetFile(dp)
            s = pf.schema_arrow

            needs_fix = False
            for i in range(len(s.names)):
                nm = s.names[i]
                ct = str(s.field(i).type)
                if nm in TIMESTAMP_COLS and ("date32" in ct or "dictionary" in ct):
                    needs_fix = True
                if nm in STRING_COLS and "large_string" in ct:
                    needs_fix = True
                ndc = NULLABLE_DOUBLE_TABLES.get(tname, frozenset())
                if nm in ndc and "null" in ct:
                    needs_fix = True
                idc = INT_TO_DOUBLE_TABLES.get(tname, frozenset())
                if nm in idc and ("int" in ct):
                    needs_fix = True
                if "dictionary" in ct and "values=string" in ct and nm not in TIMESTAMP_COLS:
                    needs_fix = True
                if nm in TIMESTAMP_COLS and "dictionary<values=string" in ct:
                    needs_fix = True

            if not needs_fix:
                continue

            if not DRY:
                backup_partition(tname, ds, p)
            log(f"  {tname}/{ds}: type fix needed", force=True)

            if DRY:
                fixed += 1
                continue

            tbls = []
            for gi in range(pf.metadata.num_row_groups):
                t = pf.read_row_group(gi)
                t = _normalize_table(t, tname, filename_date=ds)
                tbls.append(t)
            combined = pa.concat_tables(tbls, promote_options="permissive")
            pq.write_table(combined, dp, version="2.6")
            fixed += 1

        except Exception as e:
            log(f"  ERROR {tname}/{ds}: {e}", force=True)

    return fixed


# ── Main ────────────────────────────────────────────────────────

FIX_TABLES = [
    # P0 — duplicate date columns (blocking)
    ("stk_limit_price", fix_duplicate_date_cols),
    ("limit_list", fix_duplicate_date_cols),
    # P1 — type normalization (non-blocking)
    ("stock_valuation", fix_type_normalization),
    ("adj_factor", fix_type_normalization),
    ("money_flow", fix_type_normalization),
    ("industry_daily", fix_type_normalization),
    ("daily_basic", fix_type_normalization),
]


def main():
    log(f"{'='*60}")
    log(f" Schema Fix v3 — {'DRY RUN' if DRY else 'LIVE'}")
    log(f"{'='*60}", force=True)

    total_fixed = 0
    for i, (tname, fixer) in enumerate(FIX_TABLES):
        log(f"\n[{i+1}/{len(FIX_TABLES)}] {tname}...")
        n = fixer(tname)
        total_fixed += n
        log(f"  → {n} partitions {'would be' if DRY else ''} fixed")
        log()

    log(f"{'='*60}", force=True)
    log(f" Total: {total_fixed} partitions {'would be' if DRY else ''} fixed "
         f"across {len(FIX_TABLES)} tables", force=True)


if __name__ == "__main__":
    main()
