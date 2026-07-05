#!/usr/bin/env python3
"""
Rebuild consolidated factor files from per-date per-category parquet files.

Problem: consolidated_merged/factors_<year>.parquet for years 2017-2023
only contain financial factors (37-44 cols), missing raw_daily (362 cols),
compound, portfolio_composite, and technical factors.

This script rebuilds the consolidated files from the per-date factor files
in data_cache/factors/<year>/<date>/, merging ALL available categories.

Output:
  - data_cache/factors/consolidated_full/<year>/<date>.parquet  (per-date merged)
  - data_cache/factors/consolidated_merged/factors_<year>.parquet  (yearly merged)

Usage:
  python3 scripts/fix_data/rebuild_consolidated.py          # rebuild 2017-2023
  python3 scripts/fix_data/rebuild_consolidated.py --years 2017  # single year
"""

import argparse, gc, os, sys, time, warnings
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

warnings.filterwarnings("ignore")

FACTOR_DIR = "data_cache/factors"
CONSOLIDATED_FULL_DIR = os.path.join(FACTOR_DIR, "consolidated_full")
CONSOLIDATED_MERGED_DIR = os.path.join(FACTOR_DIR, "consolidated_merged")


def merge_date_categories(year_dir: str, date_dir_name: str) -> pd.DataFrame | None:
    """Merge all parquet files in a date directory into a single DataFrame."""
    date_dir = os.path.join(year_dir, date_dir_name)
    merged = None

    for fname in sorted(os.listdir(date_dir)):
        if not fname.endswith(".parquet"):
            continue
        fpath = os.path.join(date_dir, fname)
        try:
            df = pd.read_parquet(fpath)
        except Exception as e:
            print(f"      W {date_dir_name}/{fname}: {e}", file=sys.stderr)
            continue

        if df.empty:
            continue

        # Normalize types before merge
        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date']).dt.strftime('%Y-%m-%d')
        if 'symbol' in df.columns:
            df['symbol'] = df['symbol'].astype(str).str.upper().str.strip()

        if merged is None:
            merged = df
        else:
            key_cols = [c for c in ('symbol', 'date') if c in merged.columns and c in df.columns]
            if key_cols:
                merged = merged.merge(df, on=key_cols, how='outer')
            else:
                for col in df.columns:
                    if col not in merged.columns:
                        merged[col] = df[col]

    return merged


def rebuild_year(year: int) -> bool:
    """Rebuild consolidated files for a single year."""
    year_dir = os.path.join(FACTOR_DIR, str(year))
    if not os.path.isdir(year_dir):
        print(f"  X Year directory not found: {year_dir}")
        return False

    dates = sorted([
        d for d in os.listdir(year_dir)
        if os.path.isdir(os.path.join(year_dir, d)) and d.count("-") == 2
    ])
    if not dates:
        print(f"  X No date directories found in {year_dir}")
        return False

    print(f"\n  Year {year}: {len(dates)} dates")

    full_dir = os.path.join(CONSOLIDATED_FULL_DIR, str(year))
    os.makedirs(full_dir, exist_ok=True)

    # Phase 1: Merge per-date categories and write per-date consolidated files
    t0 = time.time()
    date_count = 0
    for date_dir_name in dates:
        merged = merge_date_categories(year_dir, date_dir_name)
        if merged is None or merged.empty:
            continue

        out_path = os.path.join(full_dir, f"{date_dir_name}.parquet")
        merged.to_parquet(out_path, index=False)
        date_count += 1

        if date_count % 50 == 0:
            elapsed = time.time() - t0
            tag = "s" if elapsed < 120 else "m"
            et = elapsed if elapsed < 120 else elapsed / 60
            print(f"    {date_count}/{len(dates)} dates processed ({et:.0f}{tag})", end="\r", flush=True)

    print(f"    {date_count}/{len(dates)} dates -> consolidated_full/{year}/ ({time.time()-t0:.0f}s)")

    # Free memory
    del merged
    gc.collect()

    # Phase 2: Build yearly merged file using streaming ParquetWriter
    t1 = time.time()
    yearly_path = os.path.join(CONSOLIDATED_MERGED_DIR, f"factors_{year}.parquet")

    # Process dates sorted by their parquet files
    parquet_files = sorted([
        f for f in os.listdir(full_dir)
        if f.endswith(".parquet")
    ])

    writer = None
    total_rows = 0
    for fname in parquet_files:
        fpath = os.path.join(full_dir, fname)
        try:
            df = pd.read_parquet(fpath)
        except Exception as e:
            print(f"    W Error reading {fpath}: {e}")
            continue

        if df.empty:
            continue

        table = pa.Table.from_pandas(df, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(yearly_path, table.schema)

        writer.write_table(table)
        total_rows += len(df)

    if writer:
        writer.close()

    size_mb = os.path.getsize(yearly_path) / 1024 / 1024 if os.path.exists(yearly_path) else 0
    print(f"    Yearly merged: {total_rows:,} rows -> {yearly_path} ({size_mb:.0f} MB, {time.time()-t1:.0f}s)")

    # Verify with a quick header check
    if os.path.exists(yearly_path):
        try:
            pf = pq.ParquetFile(yearly_path)
            ncols = pf.metadata.num_columns
            nrows = pf.metadata.num_rows
            print(f"    Verification: {nrows:,} rows x {ncols} columns")
        except Exception as e:
            print(f"    W Verification failed: {e}")

    return True


def main():
    parser = argparse.ArgumentParser(description="Rebuild consolidated factor files")
    parser.add_argument("--years", nargs="+", type=int, default=list(range(2017, 2024)),
                        help="Years to rebuild (default: 2017-2023)")
    parser.add_argument("--skip-existing", action="store_true",
                        help="Skip if consolidated_merged file already exists")
    args = parser.parse_args()

    print("=" * 70)
    print("  Rebuilding Consolidated Factor Files")
    print("=" * 70)
    print(f"  Source: {FACTOR_DIR}/<year>/<date>/*.parquet")
    print(f"  Per-date output: {CONSOLIDATED_FULL_DIR}/<year>/")
    print(f"  Yearly output: {CONSOLIDATED_MERGED_DIR}/")

    for year in args.years:
        yearly_path = os.path.join(CONSOLIDATED_MERGED_DIR, f"factors_{year}.parquet")
        if args.skip_existing and os.path.exists(yearly_path):
            cur = pq.ParquetFile(yearly_path).metadata.num_columns
            print(f"\n  Skipping year {year}: consolidated_merged already exists ({cur} cols)")
            continue

        t_start = time.time()
        ok = rebuild_year(year)
        if ok:
            elapsed = time.time() - t_start
            print(f"  Year {year} complete ({elapsed:.0f}s)")
        else:
            print(f"  Year {year} FAILED")

    print(f"\n{'=' * 70}")
    print("  Done! Verify with:")
    print(f'    python3 -c "import pyarrow.parquet as pq; pf=pq.ParquetFile(\\\"{CONSOLIDATED_MERGED_DIR}/factors_2017.parquet\\\"); print(f\\\"{{pf.metadata.num_columns}} cols\\\")"')
    print("=" * 70)


if __name__ == "__main__":
    main()
