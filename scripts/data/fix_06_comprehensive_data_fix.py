#!/usr/bin/env python3
"""
Comprehensive Data Fix — 统一所有数据 schema 冲突、修复结构问题

This script:
  1. Removes embedded `date` column from parquet files where it's also the Hive partition key
     - index_daily_basic (daily layer, ~2061 partitions)
     - industry_daily (daily layer, ~436 partitions with date embedded)
     - stock_suspend (event layer, 1 partition)
  2. Recovers corrupted_backup data into stock_daily partitions (27 trading days)
  3. Removes stray artifacts: _locks, empty meta dirs, shareholder_data.parquet
  4. Fixes achievement_xq schema inconsistencies
  5. Verifies all fixes by re-running diagnosis

Run: uv run python scripts/data/fix_06_comprehensive_data_fix.py
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from datetime import datetime

import pyarrow.parquet as pq
import pyarrow.compute as pc

DATA_DIR = "data_cache/market_data"
REPORT_DIR = "data_cache/temp/data_fix"
os.makedirs(REPORT_DIR, exist_ok=True)
REPORT_TS = datetime.now().strftime("%Y%m%d_%H%M%S")
RESULT_LOG = []


def log(msg: str):
    RESULT_LOG.append(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")
    print(msg)


def step(name: str):
    log(f"\n{'='*60}")
    log(f"STEP: {name}")
    log(f"{'='*60}")


# ── Step 1: Remove embedded date/report_date columns ───────────────


def fix_remove_embedded_column(table_name: str, base_dir: str, col_to_drop: str = "date"):
    """Remove a column from parquet files when it's also the Hive partition key.
    
    Uses pf.read() instead of pq.read_table() to avoid the Hive partition 
    schema merge issue.
    """
    base = os.path.join(base_dir, table_name)
    if not os.path.isdir(base):
        log(f"  SKIP: {table_name} directory not found")
        return 0

    dirs = sorted(os.listdir(base))
    fixed = 0
    total = 0

    for subdir in dirs:
        spath = os.path.join(base, subdir)
        if not os.path.isdir(spath):
            continue
        files = [f for f in os.listdir(spath) if f.endswith(".parquet")]
        for fname in files:
            total += 1
            fpath = os.path.join(spath, fname)
            try:
                pf = pq.ParquetFile(fpath)
                file_cols = {c.name for c in pf.schema_arrow}
                if col_to_drop not in file_cols:
                    continue

                tbl = pf.read()
                if col_to_drop in tbl.column_names:
                    tbl = tbl.drop([col_to_drop])
                else:
                    continue

                tmp = tempfile.NamedTemporaryFile(
                    dir=spath, prefix=".tmp_", suffix=".parquet", delete=False
                )
                try:
                    pq.write_table(tbl, tmp.name, flavor="spark")
                    os.replace(tmp.name, fpath)
                    fixed += 1
                except Exception:
                    if os.path.exists(tmp.name):
                        os.unlink(tmp.name)
                    raise
            except Exception as e:
                log(f"  ERROR {subdir}/{fname}: {e}")

    log(f"  {table_name}: fixed={fixed} partitions, total_files={total}")
    return fixed


# ── Step 2: Recover corrupted_backup into stock_daily ────────────


def recover_corrupted_backup():
    """Recover 27 trading days of stock daily data from corrupted_backup.
    
    Each file in corrupted_backup/ contains stock data for 1 day with
    the same schema as stock_daily (plus an embedded date column).
    We drop the date column (it's the Hive partition key) and write
    to the proper stock_daily/date=YYYY-MM-DD/data.parquet location.
    """
    src = os.path.join(DATA_DIR, "daily", "corrupted_backup")
    dst_layer = os.path.join(DATA_DIR, "daily", "stock_daily")

    if not os.path.isdir(src):
        log("  corrupted_backup: directory not found, nothing to recover")
        return 0

    files = sorted([f for f in os.listdir(src) if f.endswith(".parquet")])
    recovered = 0
    skipped_exists = 0

    for fname in files:
        fpath = os.path.join(src, fname)
        try:
            pf = pq.ParquetFile(fpath)
            tbl = pf.read()

            # Extract date from the embedded date column OR filename
            if "date" in tbl.column_names:
                dt_val = tbl.column("date")[0].as_py()
                if hasattr(dt_val, "strftime"):
                    date_str = dt_val.strftime("%Y-%m-%d")
                else:
                    date_str = str(dt_val)[:10]
            else:
                # Fallback: extract from filename like date=2024-01-11.data.parquet
                date_str = fname.split("date=")[1].split(".data")[0]

            # Build target dir
            tdir = os.path.join(dst_layer, f"date={date_str}")
            os.makedirs(tdir, exist_ok=True)
            tpath = os.path.join(tdir, "data.parquet")

            if os.path.exists(tpath):
                skipped_exists += 1
                log(f"  SKIP {date_str}: target partition already exists")
                continue

            # Drop the date column (it's the partition key)
            if "date" in tbl.column_names:
                tbl = tbl.drop(["date"])

            pq.write_table(tbl, tpath, flavor="spark")
            recovered += 1
            rows = tbl.num_rows
            log(f"  Recovered {date_str}: {rows} rows → stock_daily/date={date_str}/")

        except Exception as e:
            log(f"  ERROR {fname}: {e}")

    # Remove corrupted_backup only after successful recovery
    if recovered > 0 or skipped_exists == len(files):
        shutil.rmtree(src)
        log(f"  Removed corrupted_backup directory ({len(files)} files processed)")

    log(f"  Recovered {recovered} partitions, {skipped_exists} already existed")
    return recovered


# ── Step 3: Clean up stray artifacts ────────────────────────────────


def clean_stray_artifacts():
    """Remove empty dirs, stray files that don't belong."""
    cleaned = []

    # _locks (empty dir)
    ldir = os.path.join(DATA_DIR, "daily", "_locks")
    if os.path.isdir(ldir):
        contents = [f for f in os.listdir(ldir) if f != ".DS_Store"]
        if not contents:
            shutil.rmtree(ldir)
            cleaned.append("daily/_locks (empty dir)")
            log(f"  Removed: daily/_locks")

    # Empty meta dirs (no parquet files)
    for tname in ["etf_fees", "etf_spot", "fund_rank", "lof_list"]:
        dpath = os.path.join(DATA_DIR, "meta", tname)
        if not os.path.isdir(dpath):
            continue
        has_parquet = any(f.endswith(".parquet") for f in os.listdir(dpath))
        if not has_parquet:
            shutil.rmtree(dpath)
            cleaned.append(f"meta/{tname} (empty)")
            log(f"  Removed empty meta dir: {tname}")

    # Empty daily/industry (data is in meta/industry)
    idir = os.path.join(DATA_DIR, "daily", "industry")
    if os.path.isdir(idir):
        contents = [f for f in os.listdir(idir) if f != ".DS_Store"]
        if not contents:
            shutil.rmtree(idir)
            cleaned.append("daily/industry (empty)")
            log(f"  Removed empty dir: daily/industry")

    # Stray etf_hist_liquidity.parquet (orphan file at daily root)
    fpath = os.path.join(DATA_DIR, "daily", "etf_hist_liquidity.parquet")
    if os.path.isfile(fpath):
        os.remove(fpath)
        cleaned.append("daily/etf_hist_liquidity.parquet")
        log(f"  Removed: daily/etf_hist_liquidity.parquet")

    # shareholder_data.parquet — stray consolidated file without report_date column
    sf_path = os.path.join(DATA_DIR, "quarterly", "shareholder", "shareholder_data.parquet")
    if os.path.isfile(sf_path):
        size = os.path.getsize(sf_path)
        os.remove(sf_path)
        cleaned.append(f"quarterly/shareholder/shareholder_data.parquet ({size/1024:.0f} KB)")
        log(f"  Removed: quarterly/shareholder/shareholder_data.parquet ({size/1024:.0f} KB)")

    log(f"  Cleaned {len(cleaned)} items")
    return cleaned


# ── Step 4: Fix achievement_xq schema ──────────────────────────────


def fix_achievement_schema():
    """Remove partitions with only {fund_code, _source} — incomplete data."""
    base = os.path.join(DATA_DIR, "meta", "achievement_xq")
    if not os.path.isdir(base):
        log("  achievement_xq: directory not found")
        return 0

    dirs = sorted(os.listdir(base))
    removed = 0
    for subdir in dirs:
        spath = os.path.join(base, subdir)
        if not os.path.isdir(spath):
            continue
        files = [f for f in os.listdir(spath) if f.endswith(".parquet")]
        for fname in files:
            fpath = os.path.join(spath, fname)
            try:
                pf = pq.ParquetFile(fpath)
                cols = {c.name for c in pf.schema_arrow}
                if cols == {"fund_code", "_source"}:
                    os.remove(fpath)
                    removed += 1
                    # If partition dir becomes empty, remove it too
                    remaining = [f for f in os.listdir(spath) if f.endswith(".parquet")]
                    if not remaining:
                        shutil.rmtree(spath)
            except Exception as e:
                log(f"  ERROR {subdir}/{fname}: {e}")

    log(f"  achievement_xq: removed {removed} partial partition files")
    return removed


# ── Step 5: Verify ──────────────────────────────────────────────────


def verify_clean():
    log("Running data health verification...")
    try:
        result = subprocess.run(
            ["uv", "run", "python", "scripts/debug/diagnose_all_issues.py"],
            capture_output=True, text=True, timeout=180,
        )
        for line in result.stdout.split("\n"):
            if any(k in line for k in [
                "Issues found", "date_embedded", "schema_inconsistency",
                "missing_tables", "stray_files", "  - "
            ]):
                log(f"  {line.strip()}")

        # Print full summary section
        in_summary = False
        for line in result.stdout.split("\n"):
            if "Issues found" in line:
                in_summary = True
            if in_summary and line.strip():
                log(f"  {line.strip()}")
            if in_summary and line.strip() == "":
                break

        if result.stderr:
            stderr_lines = [l for l in result.stderr.split("\n") if l.strip()]
            for line in stderr_lines[-5:]:
                log(f"  STDERR: {line.strip()}")
    except Exception as e:
        log(f"  Verification error: {e}")


# ── Main ────────────────────────────────────────────────────────────


def main():
    log(f"Comprehensive Data Fix — started at {REPORT_TS}")
    log(f"Data directory: {DATA_DIR}")
    log(f"Report directory: {REPORT_DIR}")

    step("1. Remove embedded date columns from partitioned data")
    log("  → index_daily_basic (daily, ~2061 partitions)")
    fix_remove_embedded_column("index_daily_basic", f"{DATA_DIR}/daily", "date")
    log("  → industry_daily (daily, only partitions with embedded date)")
    fix_remove_embedded_column("industry_daily", f"{DATA_DIR}/daily", "date")
    log("  → stock_suspend (event, 1 partition)")
    fix_remove_embedded_column("stock_suspend", f"{DATA_DIR}/event", "date")

    step("2. Recover corrupted_backup data into stock_daily")
    recover_corrupted_backup()

    step("3. Clean up stray artifacts")
    clean_stray_artifacts()

    step("4. Fix achievement_xq schema (remove partial partitions)")
    fix_achievement_schema()

    step("5. Verify fixes")
    verify_clean()

    report = {
        "timestamp": REPORT_TS,
        "steps": [l for l in RESULT_LOG if not l.startswith("Running")],
    }
    report_path = os.path.join(REPORT_DIR, f"fix_report_{REPORT_TS}.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    log(f"\n{'='*60}")
    log(f"Report saved to: {report_path}")
    log("Done!")


if __name__ == "__main__":
    main()
