#!/usr/bin/env python3
"""
Final comprehensive data fix - Critical & Important only.

P0 - SCHEMA BREAKING (prevents data loading):
  1. stock_valuation: 476 partitions have duplicate 'date' column (dictionary type)
  2. stk_limit_price: ALL 3275 partitions missing 'date' column
  3. limit_list: Missing 'date' column

P1 - PARTITION FORMAT:
  4. industry_daily: 38 partitions use per-industry files, not data.parquet
  5. limit_up_pool_enriched: 14 empty partition directories (no data.parquet)

Usage: python3 scripts/data/final_data_fix.py [--dry-run] [--verbose]
"""

from __future__ import annotations

import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent.parent
DDIR = ROOT / "data_cache" / "market_data" / "daily"
BDIR = ROOT / "data_cache" / "_backups_final_fix_v2"
DRY = "--dry-run" in sys.argv
VB = "--verbose" in sys.argv
BDIR.mkdir(parents=True, exist_ok=True)
stats: dict[str, int] = {}


def log(m, force=False):
    if force or DRY or VB:
        print(f"[{datetime.now():%H:%M:%S}] {m}", flush=True)


def bkup(t, ds):
    s = DDIR / t / f"date={ds}" / "data.parquet"
    if s.exists():
        d = BDIR / t
        d.mkdir(parents=True, exist_ok=True)
        if not (d / f"{ds}.parquet").exists():
            shutil.copy2(s, d / f"{ds}.parquet")


def parts(t):
    d = DDIR / t
    if not d.is_dir():
        return []
    return sorted(
        (e.name.replace("date=", ""), str(e))
        for e in d.iterdir()
        if e.name.startswith("date=")
    )


# ── P0.1 Fix stock_valuation duplicate date ─────────────────────
def fix_valuation_dup_date():
    t = "stock_valuation"
    n = 0
    for ds, pp in parts(t):
        p = f"{pp}/data.parquet"
        if not os.path.exists(p):
            continue
        pf = pq.ParquetFile(p)
        s = pf.schema_arrow
        date_positions = [i for i, nm in enumerate(s.names) if nm == "date"]
        if len(date_positions) <= 1:
            continue
        log(
            f"  {t}/{ds}: {len(date_positions)} date cols at {date_positions}",
            force=True,
        )
        if not DRY:
            bkup(t, ds)
            # Can't use read_table with duplicate column names. Read row group by row group.
            tables = [
                _drop_cols(pf.read_row_group(i), date_positions[1:])
                for i in range(pf.metadata.num_row_groups)
            ]
            pq.write_table(pa.concat_tables(tables), p, version="2.6")
        n += 1
    stats["sv_dup_date"] = n
    log(f"  {t}: {n} partitions with duplicated date fixed", force=True)


def _drop_cols(tbl, positions):
    for pos in reversed(sorted(positions)):
        tbl = tbl.remove_column(pos)
    return tbl


# ── P0.2 Fix stk_limit_price missing date ──────────────────────
def fix_stk_limit_price_date():
    t = "stk_limit_price"
    n = 0
    for ds, pp in parts(t):
        p = f"{pp}/data.parquet"
        if not os.path.exists(p):
            continue
        s = pq.ParquetFile(p).schema_arrow
        if "date" in s.names:
            continue
        log(f"  {t}/{ds}: add date col", force=True)
        if not DRY:
            bkup(t, ds)
            tbl = pq.read_table(p)
            ds_dt = datetime.strptime(ds, "%Y-%m-%d")
            a = pa.array([ds_dt] * len(tbl), type=pa.timestamp("us"))
            tbl = tbl.add_column(0, "date", a)
            pq.write_table(tbl, p, version="2.6")
        n += 1
    stats["slp_date"] = n
    log(f"  {t}: {n} partitions fixed", force=True)


# ── P0.3 Fix limit_list missing date ───────────────────────────
def fix_limit_list_date():
    t = "limit_list"
    n = 0
    for ds, pp in parts(t):
        p = f"{pp}/data.parquet"
        if not os.path.exists(p):
            continue
        s = pq.ParquetFile(p).schema_arrow
        if "date" in s.names:
            continue
        log(f"  {t}/{ds}: add date col", force=True)
        if not DRY:
            bkup(t, ds)
            tbl = pq.read_table(p)
            ds_dt = datetime.strptime(ds, "%Y-%m-%d")
            a = pa.array([ds_dt] * len(tbl), type=pa.timestamp("us"))
            tbl = tbl.add_column(0, "date", a)
            pq.write_table(tbl, p, version="2.6")
        n += 1
    stats["ll_date"] = n
    log(f"  {t}: {n} partitions fixed", force=True)


# ── P1.1 Fix industry_daily: per-industry files -> data.parquet ─
def fix_industry_daily_consolidate():
    t = "industry_daily"
    n_found = 0
    n_consolidated = 0
    for ds, pp in parts(t):
        pdir = Path(pp)
        if (pdir / "data.parquet").exists():
            continue
        industry_files = sorted([f for f in pdir.iterdir() if f.suffix == ".parquet"])
        n_found += 1
        if not industry_files:
            log(f"  {t}/{ds}: empty partition, skipping", force=True)
            continue
        log(
            f"  {t}/{ds}: {len(industry_files)} industry files -> consolidating",
            force=True,
        )
        if not DRY:
            bkup(t, ds)
            tbls = []
            for f in industry_files:
                ind_name = f.stem
                try:
                    itbl = pq.read_table(f)
                    if len(itbl) == 0:
                        continue
                    if "industry_name" not in itbl.column_names:
                        itbl = itbl.add_column(
                            0,
                            "industry_name",
                            pa.array([ind_name] * len(itbl), type=pa.utf8()),
                        )
                    tbls.append(itbl)
                except Exception as e:
                    log(f"    ERROR reading {f.name}: {e}", force=True)
            if tbls:
                combined = pa.concat_tables(tbls, promote_options="permissive")
                if "date" not in combined.column_names:
                    ds_dt = datetime.strptime(ds, "%Y-%m-%d")
                    combined = combined.add_column(
                        0,
                        "date",
                        pa.array([ds_dt] * len(combined), type=pa.timestamp("us")),
                    )
                pq.write_table(combined, pdir / "data.parquet", version="2.6")
                # Remove per-industry files
                for f in industry_files:
                    if f.suffix == ".parquet" and f.name != "data.parquet":
                        f.unlink()
            n_consolidated += 1
    stats["id_consolidate"] = n_found
    stats["id_actual"] = n_consolidated
    log(
        f"  {t}: {n_found} unusual partitions, {n_consolidated} consolidated",
        force=True,
    )


# ── P1.2 Clean up empty limit_up_pool_enriched partitions ──────
def fix_limit_up_enriched():
    t = "limit_up_pool_enriched"
    n = 0
    d = DDIR / t
    if not d.is_dir():
        return
    for e in sorted(d.iterdir()):
        if not e.name.startswith("date="):
            continue
        p = e / "data.parquet"
        if p.exists():
            continue
        log(f"  {t}/{e.name}: removing empty partition", force=True)
        if not DRY:
            shutil.rmtree(e)
        n += 1
    stats["lue_cleanup"] = n
    log(f"  {t}: {n} empty partitions removed", force=True)


# ── Verification ────────────────────────────────────────────────
def verify_all():
    tables_to_check = [
        "stock_valuation",
        "stk_limit_price",
        "limit_list",
        "industry_daily",
    ]
    for t in tables_to_check:
        ok = 0
        fail = 0
        for ds, pp in parts(t):
            f = f"{pp}/data.parquet"
            if not os.path.exists(f):
                fail += 1
                continue
            try:
                s = pq.ParquetFile(f).schema_arrow
                date_positions = [i for i, nm in enumerate(s.names) if nm == "date"]
                if t == "stock_valuation" and len(date_positions) != 1:
                    log(f"  FAIL {t}/{ds}: {len(date_positions)} date cols", force=True)
                    fail += 1
                    continue
                if t in ("stk_limit_price", "limit_list") and "date" not in s.names:
                    log(f"  FAIL {t}/{ds}: date still missing", force=True)
                    fail += 1
                    continue
                ok += 1
            except Exception as e:
                log(f"  ERROR {t}/{ds}: {e}", force=True)
                fail += 1
        log(f"  {t}: {ok} OK, {fail} FAIL", force=True)


# ── Main ────────────────────────────────────────────────────────
def main():
    log(f"DRY={DRY}, VERBOSE={VB}", force=True)
    if DRY:
        log("*** DRY-RUN MODE ***", force=True)

    phases = [
        ("P0.1", "stock_valuation duplicate date", fix_valuation_dup_date),
        ("P0.2", "stk_limit_price missing date", fix_stk_limit_price_date),
        ("P0.3", "limit_list missing date", fix_limit_list_date),
        ("P1.1", "industry_daily consolidation", fix_industry_daily_consolidate),
        ("P1.2", "limit_up_pool_enriched cleanup", fix_limit_up_enriched),
    ]

    for phase, desc, fn in phases:
        log(f"\n{'=' * 60}\n{phase} - {desc}\n{'=' * 60}", force=True)
        fn()

    log(f"\n{'=' * 60}\nVerification\n{'=' * 60}", force=True)
    verify_all()

    log(f"\n{'=' * 60}\nSUMMARY\n{'=' * 60}", force=True)
    for k, v in sorted(stats.items()):
        log(f"  {k}: {v}", force=True)
    if DRY:
        log("\n*** DRY-RUN MODE ***", force=True)
    log("Done.", force=True)


if __name__ == "__main__":
    main()
