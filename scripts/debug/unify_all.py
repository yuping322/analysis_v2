#!/usr/bin/env python3
"""
全面数据统一脚本 — Phase 1: 修复 Schema + Phase 2: 标准化 Parquet + Phase 3: 下载缺失表

使用方法:
    python3 scripts/debug/unify_all.py
    python3 scripts/debug/unify_all.py --skip-download   # 跳过下载阶段
"""
from __future__ import annotations

import argparse
import logging
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

PROJECT = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
CACHE = PROJECT / "data_cache" / "market_data"
SCHEMA_DIR = PROJECT / "analysis_v2" / "core" / "schemas"

sys.path.insert(0, str(PROJECT))
from analysis_v2.core.schemas import TABLES


# ──────────────────────────────────────────────
# Phase 1: Fix Schema — Add _source where data has it but schema doesn't
# ──────────────────────────────────────────────
def fix_schema_definitions():
    """Add '_source': 'string' to schema dicts that are missing it in schema .py files."""
    logger.info("=" * 60)
    logger.info("Phase 1: Fixing schema definitions — adding _source")
    logger.info("=" * 60)

    # Tables known to have _source in parquet but missing from schema
    tables_needing_source = {
        # daily.py
        "adj_factor", "ah_premium", "block_deal_summary", "block_trade",
        "bond_yield", "commodity_futures_daily", "cpi_data", "crude_oil",
        "currency_exchange_rate", "daily_basic", "dragon_tiger_detail",
        "foreign_trade", "gdp_data", "gold_price", "index_valuation",
        "index_weight", "industry_daily", "limit_down_pool", "limit_stats",
        "m2_supply", "macro_indicator", "margin_trading", "market_spot",
        "north_holdings", "pmi_index", "ppi_data", "shibor_rate",
        "social_financing", "stk_limit_price", "stock_minute",
        # quarterly.py
        "analyst_forecast", "goodwill", "shareholder",
        # event.py
        "dividend_detail",
        # meta.py
        "etf_list", "fund_list", "lof_list",
        # snapshot.py
        "index_spot",
    }

    schema_files = {
        "daily.py": SCHEMA_DIR / "daily.py",
        "quarterly.py": SCHEMA_DIR / "quarterly.py",
        "event.py": SCHEMA_DIR / "event.py",
        "meta.py": SCHEMA_DIR / "meta.py",
        "snapshot.py": SCHEMA_DIR / "snapshot.py",
        "monthly.py": SCHEMA_DIR / "monthly.py",
        "news_event.py": SCHEMA_DIR / "news_event.py",
    }

    changed_tables = []

    for fn, fpath in schema_files.items():
        if not fpath.exists():
            continue
        content = fpath.read_text()

        # Split on CacheTable( to find each definition
        parts = content.split("CacheTable(")
        new_parts = [parts[0]]
        modified = False

        for part in parts[1:]:
            name_match = re.search(r'name\s*=\s*"([^"]+)"', part)
            if not name_match:
                new_parts.append("CacheTable(" + part)
                continue

            table_name = name_match.group(1)

            if table_name not in tables_needing_source:
                new_parts.append("CacheTable(" + part)
                continue

            # Check if _source is already in this part
            if "_source" in part:
                new_parts.append("CacheTable(" + part)
                continue

            # Check if schema={...} block exists
            schema_start = part.find("schema={")
            if schema_start == -1:
                new_parts.append("CacheTable(" + part)
                continue

            # Find the closing } of the schema dict
            # Count braces from schema_start to find matching close
            depth = 0
            schema_end = -1
            for i in range(schema_start, len(part)):
                if part[i] == "{":
                    depth += 1
                elif part[i] == "}":
                    depth -= 1
                    if depth == 0:
                        schema_end = i
                        break

            if schema_end == -1:
                new_parts.append("CacheTable(" + part)
                continue

            # Insert _source before the closing } of schema
            # schema_block = part[schema_start:schema_end+1]
            # We need to insert in the original part
            before_close = part[:schema_end].rstrip()
            after_close = part[schema_end:]

            # Check if there's already a line ending with comma before }
            if before_close.endswith(","):
                new_schema_part = before_close + '\n        "_source": "string",\n' + after_close
            else:
                new_schema_part = before_close + ',\n        "_source": "string",\n' + after_close

            new_part = "CacheTable(" + new_schema_part
            new_parts.append(new_part)
            changed_tables.append(f"{table_name} ({fn})")
            modified = True

        if modified:
            new_content = "".join(new_parts)
            fpath.write_text(new_content)
            logger.info("  Updated %s", fn)

    if changed_tables:
        logger.info("  Tables fixed (%d):", len(changed_tables))
        for t in sorted(changed_tables):
            logger.info("    ✓ %s", t)
    else:
        logger.info("  No changes needed.")

    return changed_tables


# ──────────────────────────────────────────────
# Phase 2: Normalize Parquet Data
# ──────────────────────────────────────────────
def get_data_schema(path):
    """Return {col: type} from a parquet file or partition."""
    if path.endswith(".parquet") and os.path.isfile(path):
        f = pq.ParquetFile(path)
        return {c.name: str(c.type) for c in f.schema_arrow}, f.metadata.num_rows
    if os.path.isdir(path):
        subdirs = [d for d in os.listdir(path) if not d.startswith("_") and not d.startswith(".")]
        if not subdirs:
            return {}, 0
        for sd in subdirs[:1]:  # just check first partition
            pp = os.path.join(path, sd)
            if os.path.isdir(pp):
                data_file = os.path.join(pp, "data.parquet")
                if os.path.exists(data_file):
                    f = pq.ParquetFile(data_file)
                    return {c.name: str(c.type) for c in f.schema_arrow}, None
    return {}, 0


def count_partitions(path):
    """Count number of partition directories."""
    if os.path.isdir(path):
        return sum(1
                   for d in os.listdir(path)
                   if not d.startswith("_") and not d.startswith(".") and os.path.isdir(os.path.join(path, d)))
    return 0


def fix_table_columns(name: str, disk_path: str) -> dict:
    """Fix column issues in a single table: reorder, add missing, drop extra."""
    result = {"fixed": False, "partitions_fixed": 0, "error": None}

    if not TABLES.has(name):
        result["error"] = "Not in schema"
        return result

    expected = TABLES.get(name).schema
    expected_order = list(expected.keys())

    items = [i for i in os.listdir(disk_path)
             if not i.startswith("_") and not i.startswith(".")]

    if not items:
        result["error"] = "Empty directory"
        return result

    # Determine if this is a single-file or partitioned table
    first_item = os.path.join(disk_path, items[0])
    is_partitioned = os.path.isdir(first_item) and ("=" in items[0])

    if is_partitioned:
        for sd in sorted(items):
            sd_path = os.path.join(disk_path, sd)
            data_file = os.path.join(sd_path, "data.parquet")
            if not os.path.exists(data_file):
                continue
            try:
                _fix_parquet_file(data_file, expected_order, name)
                result["partitions_fixed"] += 1
            except Exception as e:
                logger.warning("      Error fixing %s/%s: %s", name, sd, e)
                if name in ("m2_supply",):
                    pass  # known issue, continue
                else:
                    raise
        result["fixed"] = result["partitions_fixed"] > 0
    else:
        for pf in items:
            if not pf.endswith(".parquet"):
                continue
            fpath = os.path.join(disk_path, pf)
            try:
                _fix_parquet_file(fpath, expected_order, name)
                result["partitions_fixed"] += 1
            except Exception as e:
                logger.warning("      Error fixing %s/%s: %s", name, pf, e)
        result["fixed"] = result["partitions_fixed"] > 0

    return result


def _fix_parquet_file(fpath: str, expected_order: list[str], table_name: str):
    """Fix a single parquet file's columns."""
    f = pq.ParquetFile(fpath)
    actual_cols = [c.name for c in f.schema_arrow]

    if actual_cols == expected_order:
        return  # Already correct

    df = f.read().to_pandas()

    # Add missing columns as NaN
    for c in expected_order:
        if c not in df.columns:
            df[c] = np.nan

    # Drop extra columns that shouldn't be there
    # But KEEP _source since we're adding it to schemas anyway
    known_good_extras = {"_source"}
    all_expected = set(expected_order) | known_good_extras

    extras_to_drop = [c for c in df.columns if c not in all_expected]
    if extras_to_drop:
        df.drop(columns=extras_to_drop, inplace=True)

    # Reorder to expected + _source at end (if present)
    cols_in_order = [c for c in expected_order if c in df.columns]
    extras = [c for c in df.columns if c not in expected_order]
    df = df[cols_in_order + extras]

    # Fix date types
    date_cols = [
        "date", "report_date", "announce_date", "release_date",
        "survey_date", "trade_date", "pub_date", "ex_date",
        "fetch_date", "q_date", "effective_date",
    ]
    for col in date_cols:
        if col in df.columns and df[col].dtype.kind == "O":
            df[col] = pd.to_datetime(df[col], errors="coerce").dt.date

    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(table, fpath)


def normalize_parquet():
    """Fix schema inconsistencies in all data parquet files."""
    logger.info("=" * 60)
    logger.info("Phase 2: Normalizing parquet data columns")
    logger.info("=" * 60)

    storage_layers = ["daily", "event", "quarterly", "meta", "snapshot"]
    layer_to_dirs = {
        layer: os.path.join(CACHE, layer) for layer in storage_layers
    }

    # Build disk tables map
    disk_tables = {}
    for layer, lpath in layer_to_dirs.items():
        if not os.path.isdir(lpath):
            continue
        for d in sorted(os.listdir(lpath)):
            if d.startswith("_") or d.startswith("."):
                continue
            disk_tables[d] = os.path.join(lpath, d)

    fix_summary = {"fixed": 0, "already_ok": 0, "errors": 0, "skipped": 0}

    for name in sorted(disk_tables.keys()):
        if name in ("corrupted_backup", "index_components_backup"):
            continue
        if not TABLES.has(name):
            fix_summary["skipped"] += 1
            continue

        disk_path = disk_tables[name]
        expected = TABLES.get(name).schema
        expected_order = list(expected.keys())

        # Check if already correct via first partition
        actual_cols, _ = get_data_schema(disk_path)
        if not actual_cols:
            logger.info("  [EMPTY] %s: cannot read", name)
            continue

        actual_set = set(actual_cols.keys())
        expected_set = set(expected_order)

        if actual_set == expected_set or actual_set == (expected_set | {"_source"}):
            # Need to check ordering
            cols = list(actual_cols.keys())
            if cols[:len(expected_order)] == expected_order:
                fix_summary["already_ok"] += 1
                continue

        result = fix_table_columns(name, disk_path)

        if result.get("error"):
            logger.info("  [ERR]  %s: %s", name, result["error"])
            fix_summary["errors"] += 1
        elif result.get("fixed") or result.get("partitions_fixed", 0) > 0:
            logger.info("  [FIX]  %s: fixed %d partitions", name, result.get("partitions_fixed", 0))
            fix_summary["fixed"] += 1
        else:
            fix_summary["already_ok"] += 1

    logger.info("")
    logger.info("Summary: fixed=%d, already_ok=%d, skipped=%d, errors=%d",
                fix_summary["fixed"], fix_summary["already_ok"],
                fix_summary["skipped"], fix_summary["errors"])


# ──────────────────────────────────────────────
# Phase 3: Fix data quality issues
# ──────────────────────────────────────────────
def fix_data_quality():
    """Fix known data quality issues."""
    logger.info("=" * 60)
    logger.info("Phase 3: Fixing data quality issues")
    logger.info("=" * 60)

    # 1. industry — add _source column
    industry_path = Path(CACHE) / "meta" / "industry"
    if industry_path.exists():
        logger.info("  industry: adding _source column...")
        files = list(industry_path.rglob("*.parquet"))
        for f in files:
            df = pq.ParquetFile(f).read().to_pandas()
            if "_source" not in df.columns:
                df["_source"] = "tushare"
                table = pa.Table.from_pandas(df, preserve_index=False)
                pq.write_table(table, f)
                logger.info("    Added _source to %s", f)

    # 2. index_components — add _source column
    ic_path = Path(CACHE) / "snapshot" / "index_components"
    if ic_path.exists():
        logger.info("  index_components: adding _source column...")
        files = list(ic_path.rglob("*.parquet"))
        for f in files:
            df = pq.ParquetFile(f).read().to_pandas()
            if "_source" not in df.columns:
                df["_source"] = "tushare"
                table = pa.Table.from_pandas(df, preserve_index=False)
                pq.write_table(table, f)
                logger.info("    Added _source to %s", f)

    # 3. top10_float_shareholders — mark as needing re-download
    tf_path = Path(CACHE) / "quarterly" / "top10_float_shareholders"
    if tf_path.exists():
        nfiles = len(list(tf_path.rglob("*.parquet")))
        if nfiles == 0:
            logger.info("  top10_float_shareholders: EMPTY — will re-download later")
        else:
            logger.info("  top10_float_shareholders: %d files present", nfiles)

    # 4. m2_supply — drop extra columns
    m2_path = Path(CACHE) / "daily" / "m2_supply"
    if m2_path.exists():
        logger.info("  m2_supply: removing extra columns...")
        parts = sorted(p for p in m2_path.iterdir() if p.is_dir())
        for p in parts:
            f = p / "data.parquet"
            if not f.exists():
                continue
            df = pq.ParquetFile(f).read().to_pandas()
            extra = [c for c in df.columns
                     if c not in ("date", "m2", "m2_yoy", "m1", "m1_yoy", "m0", "_source")]
            if extra:
                df.drop(columns=extra, inplace=True)
                table = pa.Table.from_pandas(df, preserve_index=False)
                pq.write_table(table, f)
        logger.info("    Done")

    # 5. stock_info — drop fetch_date_1
    si_path = Path(CACHE) / "meta" / "stock_info"
    if si_path.exists():
        logger.info("  stock_info: removing fetch_date_1...")
        files = list(si_path.rglob("*.parquet"))
        for f in files:
            df = pq.ParquetFile(f).read().to_pandas()
            if "fetch_date_1" in df.columns:
                df.drop(columns=["fetch_date_1"], inplace=True)
                table = pa.Table.from_pandas(df, preserve_index=False)
                pq.write_table(table, f)
                logger.info("    Removed fetch_date_1 from %s", f)


# ──────────────────────────────────────────────
# Phase 4: Download missing tables
# ──────────────────────────────────────────────
def download_missing_tables():
    """Try to download all tables that exist in schema but not on disk."""
    logger.info("=" * 60)
    logger.info("Phase 4: Downloading missing tables")
    logger.info("=" * 60)

    storage_layers = ["daily", "event", "quarterly", "meta", "snapshot"]
    layer_to_dirs = {
        layer: os.path.join(CACHE, layer) for layer in storage_layers
    }

    # Collect what's on disk
    disk_names = set()
    for layer, lpath in layer_to_dirs.items():
        if not os.path.isdir(lpath):
            continue
        for d in os.listdir(lpath):
            if d.startswith("_") or d.startswith("."):
                continue
            disk_names.add(d)

    # Schema tables not on disk
    schema_names = set(TABLES.list_all().keys())
    missing = sorted(schema_names - disk_names)

    # Also include tables whose directory is empty
    empty_tables = []
    for name in sorted(schema_names & disk_names):
        t = TABLES.get(name)
        ldir = layer_to_dirs.get(t.storage_layer, "")
        dpath = os.path.join(ldir, name)
        if os.path.isdir(dpath):
            nfiles = len(list(Path(dpath).rglob("*.parquet")))
            if nfiles == 0:
                empty_tables.append(name)

    logger.info("Missing from disk (%d):", len(missing))
    for t in missing:
        logger.info("  - %s", t)

    if empty_tables:
        logger.info("Empty directories (%d):", len(empty_tables))
        for t in empty_tables:
            logger.info("  - %s (needs re-download)", t)

    all_to_download = missing + empty_tables

    if not all_to_download:
        logger.info("No missing tables to download.")
        return

    # Try downloading one by one, with Tushare priority since user has paid token
    success = 0
    failed = 0

    for table_name in all_to_download:
        logger.info("\nDownloading %s...", table_name)

        # Try with Tushare first (no need for --force since data doesn't exist)
        cmd = [
            sys.executable, "-m", "analysis_v2.data_download.cli",
            "--table", table_name,
        ]

        try:
            result = subprocess.run(
                cmd,
                capture_output=True, text=True, timeout=600,
                cwd=str(PROJECT),
            )

            if result.returncode == 0:
                logger.info("  ✓ %s downloaded successfully", table_name)
                success += 1
            else:
                # Try with --backfill flag
                logger.info("    Retrying with --backfill --years 3...")
                cmd2 = [
                    sys.executable, "-m", "analysis_v2.data_download.cli",
                    "--table", table_name, "--backfill", "--years", "3",
                ]
                result2 = subprocess.run(
                    cmd2, capture_output=True, text=True, timeout=600,
                    cwd=str(PROJECT),
                )
                if result2.returncode == 0:
                    logger.info("  ✓ %s downloaded (backfill mode)", table_name)
                    success += 1
                else:
                    logger.warning("  ✗ %s failed: %s", table_name,
                                   result2.stderr[-500:] if result2.stderr else result.stdout[-500:])
                    failed += 1
        except subprocess.TimeoutExpired:
            logger.warning("  ✗ %s timed out", table_name)
            failed += 1
        except Exception as e:
            logger.warning("  ✗ %s error: %s", table_name, e)
            failed += 1

        # Rate limit buffer
        time.sleep(2)

    logger.info("\nDownload summary: %d succeeded, %d failed", success, failed)
    return success, failed


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="全面数据统一修复")
    parser.add_argument("--skip-download", action="store_true", help="跳过下载阶段")
    parser.add_argument("--phase", type=int, default=0,
                        help="只运行指定阶段 (1-4), 0=全部")
    args = parser.parse_args()

    start_time = time.time()

    if args.phase == 0 or args.phase == 1:
        fix_schema_definitions()

    if args.phase == 0 or args.phase == 2:
        normalize_parquet()

    if args.phase == 0 or args.phase == 3:
        fix_data_quality()

    if not args.skip_download and (args.phase == 0 or args.phase == 4):
        download_missing_tables()

    elapsed = time.time() - start_time
    logger.info("\nTotal time: %.1f seconds", elapsed)
    logger.info("Done! Run 'python3 scripts/debug/analyze_data.py' to verify.")


if __name__ == "__main__":
    main()
