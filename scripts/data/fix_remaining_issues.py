#!/usr/bin/env python3
"""
Fix remaining data issues after data_cleanup_v3.py:
1. bond_yield yield_1y backfill (fix type conversion - use ParquetFile not read_table)
2. stock_daily: merge data_1.parquet duplicates into data.parquet
3. stock_daily: delete 2157 empty 0-row partitions (2004-05-18 to 2013-12-31)
4. stock_valuation: delete empty partition (2026-01-01, non-trading day)
5. limit_up_pool: delete empty partition (2026-05-29, non-trading day)
6. Final verification
"""

from __future__ import annotations

import logging
import shutil
import time as ttime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

DATA_DIR = Path("data_cache/market_data/daily")
stats: dict = {"bond_yield": 0, "stock_daily_merged": 0, "stock_daily_empties": 0, "other_empties": 0}


def _safe_float(val):
    try:
        return float(val)
    except (ValueError, TypeError):
        return np.nan


# ── 1. bond_yield yield_1y backfill ──────────────────────────────

def fix_bond_yield_yield_1y():
    """Backfill yield_1y using akshare bond_china_yield, avoiding ParquetDataset merge issues."""
    log.info("=" * 60)
    log.info("Fix 1: bond_yield yield_1y backfill")
    log.info("=" * 60)

    try:
        import akshare as ak
    except ImportError:
        log.warning("  akshare not available, skipping bond_yield fix")
        return

    log.info("  Fetching from akshare bond_china_yield...")
    try:
        df = ak.bond_china_yield()
    except Exception as e:
        log.warning(f"  Failed to fetch: {e}")
        return

    curve_col = [c for c in df.columns if "曲线名称" in c or "名称" in c]
    if curve_col:
        df = df[df[curve_col[0]].str.contains("国债", na=False)]

    total = 0
    for _, row in df.iterrows():
        raw_d = row["日期"]
        if isinstance(raw_d, (pd.Timestamp,)):
            ds = raw_d.strftime("%Y-%m-%d")
        else:
            ds = str(raw_d)[:10]

        target_dir = DATA_DIR / "bond_yield" / f"date={ds}"
        target_file = target_dir / "data.parquet"
        if not target_file.exists():
            continue

        y1y = _safe_float(row.get("1年", np.nan))
        if pd.isna(y1y):
            continue

        try:
            # Use ParquetFile to avoid ParquetDataset schema-merge issues
            pf = pq.ParquetFile(target_file)
            if "yield_1y" in pf.schema_arrow.names:
                continue  # already has column from partial earlier run
            table = pf.read()

            # Add yield_1y column directly to arrow table
            y1y_arr = pa.array([y1y] * table.num_rows, type=pa.float64())
            table = table.append_column("yield_1y", y1y_arr)

            pq.write_table(table, str(target_file), compression="snappy")
            total += 1
            if total % 20 == 0:
                log.info(f"    bond_yield: {total} dates done (last: {ds})")
        except Exception as e:
            log.warning(f"    bond_yield {ds}: error {e}")

    stats["bond_yield"] = total
    log.info(f"  bond_yield yield_1y: {total} dates backfilled")


# ── 2. stock_daily: merge data_1.parquet duplicates ──────────────

def fix_stock_daily_duplicates():
    """Merge data_1.parquet duplicates into data.parquet, deduplicating by symbol."""
    log.info("=" * 60)
    log.info("Fix 2: stock_daily merge data_1.parquet duplicates")
    log.info("=" * 60)

    sd = DATA_DIR / "stock_daily"
    merged = 0

    for part_dir in sorted(sd.iterdir()):
        if not part_dir.name.startswith("date="):
            continue
        files = sorted(part_dir.rglob("*.parquet"))
        if len(files) <= 1:
            continue

        log.info(f"  {part_dir.name}: merging {len(files)} files...")

        try:
            # Read each file using ParquetFile to avoid schema-merge
            pdfs = []
            for f in files:
                pf = pq.ParquetFile(f)
                tbl = pf.read()
                pdf = tbl.to_pandas()
                if "__index_level_0__" in pdf.columns:
                    pdf = pdf.drop(columns=["__index_level_0__"])
                pdfs.append(pdf)

            combined = pd.concat(pdfs, ignore_index=True)
            before = len(combined)
            combined = combined.drop_duplicates(subset=["symbol"], keep="first")
            after = len(combined)

            if after == 0:
                log.warning(f"    EMPTY after dedup, deleting")
                shutil.rmtree(part_dir)
                continue

            log.info(f"    {before} -> {after} rows")

            # Write back with consistent date32[day] type
            arrow = pa.Table.from_pandas(combined, preserve_index=False)
            date_idx = arrow.schema.get_field_index("date")
            if date_idx >= 0 and "date32" not in str(arrow.schema.field(date_idx).type):
                date_col = arrow.column(date_idx)
                if "string" in str(date_col.type):
                    date_col = pa.array(
                        [d[:10] if d else None for d in date_col.to_pylist()],
                        type=pa.string()
                    ).cast(pa.date32())
                else:
                    date_col = date_col.cast(pa.date32())
                arrow = arrow.set_column(date_idx, "date", date_col)

            pq.write_table(arrow, str(part_dir / "data.parquet"), compression="snappy")

            # Remove extra files
            for f in files:
                if f.name != "data.parquet":
                    f.unlink()
                    log.info(f"    removed {f.name}")

            merged += 1
        except Exception as e:
            log.warning(f"    ERROR {part_dir.name}: {e}")
            continue

    stats["stock_daily_merged"] = merged
    log.info(f"  Merged {merged}")


# ── 3. stock_daily: delete empty partitions ───────────────────────

def fix_stock_daily_empty_partitions():
    """Delete 0-row partitions (2004-2013 era - failed CSV downloads)."""
    log.info("=" * 60)
    log.info("Fix 3: stock_daily empty partitions (0-row artifacts)")
    log.info("=" * 60)

    sd = DATA_DIR / "stock_daily"
    deleted = 0

    for part_dir in sorted(sd.iterdir()):
        if not part_dir.name.startswith("date="):
            continue
        try:
            parquet_files = sorted(part_dir.rglob("*.parquet"))
            if not parquet_files:
                shutil.rmtree(part_dir)
                deleted += 1
                continue
            all_empty = True
            for pf_path in parquet_files:
                try:
                    pf = pq.ParquetFile(pf_path)
                    if pf.metadata.num_rows > 0:
                        all_empty = False
                        break
                except Exception:
                    pass
            if all_empty:
                shutil.rmtree(part_dir)
                deleted += 1
                if deleted % 200 == 0:
                    log.info(f"  Deleted {deleted}...")
        except Exception as e:
            log.warning(f"    ERROR {part_dir.name}: {e}")

    stats["stock_daily_empties"] = deleted
    log.info(f"  Deleted {deleted} empty partitions")


# ── 4. Other empty partitions ─────────────────────────────────────

def fix_other_empty_partitions():
    """Delete empty partitions (non-trading days / download artifacts)."""
    log.info("=" * 60)
    log.info("Fix 4: Other empty partitions")
    log.info("=" * 60)

    tables_to_check = ["stock_valuation", "limit_up_pool", "margin_trading", "money_flow", "north_holdings"]
    deleted = 0

    for table in tables_to_check:
        table_dir = DATA_DIR / table
        if not table_dir.exists():
            continue
        for part_dir in sorted(table_dir.iterdir()):
            if not part_dir.name.startswith("date="):
                continue
            try:
                parquet_files = sorted(part_dir.rglob("*.parquet"))
                if not parquet_files:
                    shutil.rmtree(part_dir)
                    deleted += 1
                    log.info(f"  {table}/{part_dir.name}: empty dir")
                    continue
                all_empty = True
                for pf_path in parquet_files:
                    try:
                        pf = pq.ParquetFile(pf_path)
                        if pf.metadata.num_rows > 0:
                            all_empty = False
                            break
                    except Exception:
                        pass
                if all_empty:
                    shutil.rmtree(part_dir)
                    deleted += 1
                    log.info(f"  {table}/{part_dir.name}: 0-row file")
            except Exception as e:
                log.warning(f"    ERROR {table}/{part_dir.name}: {e}")

    stats["other_empties"] = deleted
    log.info(f"  Deleted {deleted} other empty partitions")


# ── 5. Verify ─────────────────────────────────────────────────────

def verify():
    """Final verification."""
    log.info("=" * 60)
    log.info("Verification")
    log.info("=" * 60)

    issues = 0
    for table_dir in sorted(DATA_DIR.iterdir()):
        if not table_dir.is_dir() or table_dir.name.startswith("_"):
            continue

        partitions = sorted([d.name for d in table_dir.iterdir() if d.name.startswith("date=")])
        parquet_files = sorted(table_dir.rglob("*.parquet"))
        non_partition = [f for f in parquet_files if "date=" not in str(f.relative_to(table_dir))]

        # Empty partitions
        empty_partitions = []
        for p in partitions:
            pd_path = table_dir / p
            pf_list = list(pd_path.rglob("*.parquet"))
            if not pf_list:
                empty_partitions.append(p)
                continue
            for pf_path in pf_list:
                try:
                    meta = pq.ParquetFile(pf_path).metadata
                    if meta.num_rows == 0:
                        empty_partitions.append(p)
                        break
                except Exception:
                    empty_partitions.append(p)
                    break

        # Duplicate files
        dups = 0
        for p in partitions:
            pd_path = table_dir / p
            pf_list = list(pd_path.rglob("*.parquet"))
            if len(pf_list) > 1:
                dups += 1

        if non_partition and table_dir.name not in ("industry", "premium", "daily"):
            log.warning(f"  ** {table_dir.name}: {len(non_partition)} non-partition files")
            issues += 1
        if empty_partitions:
            log.warning(f"  ** {table_dir.name}: {len(empty_partitions)} empty partitions")
            issues += 1
        if dups > 0 and table_dir.name not in ("industry_daily", "limit_up_pool_enriched"):
            log.warning(f"  ** {table_dir.name}: {dups} partitions with >1 file")
            issues += 1
        if not empty_partitions and not dups and not non_partition:
            pass  # clean

    # Summary
    for table_dir in sorted(DATA_DIR.iterdir()):
        if not table_dir.is_dir() or table_dir.name.startswith("_"):
            continue
        partitions = sorted([d.name for d in table_dir.iterdir() if d.name.startswith("date=")])
        parquet_files = sorted(table_dir.rglob("*.parquet"))
        full_bars = "▓" * min(len(partitions) // 10, 50)
        status = "✓" if len(partitions) > 0 else " "
        log.info(f"  {status} {table_dir.name:30s} {len(partitions):5d} partitions, {len(parquet_files):5d} files  {full_bars}")

    if issues == 0:
        log.info("  ✓ All clean!")
    else:
        log.info(f"  ⚠ {issues} issue(s) remain")
    return issues


# ── Main ──────────────────────────────────────────────────────────

def main():
    start = ttime.time()

    fix_bond_yield_yield_1y()
    fix_stock_daily_duplicates()
    fix_stock_daily_empty_partitions()
    fix_other_empty_partitions()

    issues = verify()

    elapsed = ttime.time() - start
    log.info("=" * 60)
    log.info("Summary:")
    log.info(f"  bond_yield yield_1y:     {stats['bond_yield']} dates")
    log.info(f"  stock_daily merged:      {stats['stock_daily_merged']} partitions")
    log.info(f"  stock_daily empties:     {stats['stock_daily_empties']} partitions deleted")
    log.info(f"  other empties:           {stats['other_empties']} partitions deleted")
    log.info(f"  remaining issues:        {issues}")
    log.info(f"  elapsed:                 {elapsed:.1f}s")
    log.info("=" * 60)


if __name__ == "__main__":
    main()
