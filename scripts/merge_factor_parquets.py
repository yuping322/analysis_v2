#!/usr/bin/env python3
"""Merge per-file-group parquets into consolidated per-date parquet files.

Reads from FACTOR_CACHE_DIR (<year>/<date>/*.parquet) and writes to
ML_FACTORS_ALL_DIR/<year>/factors_YYYYMMDD.parquet.

Adds: instrument, trade_date, future_return_1d columns if missing.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_v2.core.config import FACTOR_CACHE_DIR, ML_FACTORS_ALL_DIR


def parse_date_from_dir(date_dir: str) -> str:
    """YYYY-MM-DD → YYYYMMDD"""
    parts = date_dir.split("-")
    return "".join(parts)


def load_factor_panel(factor_root: str, date: str) -> pd.DataFrame | None:
    """Load all file-group parquets for a given date and merge into one DataFrame."""
    date_dir = os.path.join(factor_root, date[:4], date)
    if not os.path.isdir(date_dir):
        return None

    dfs = []
    parquets = sorted(
        [f for f in os.listdir(date_dir) if f.endswith(".parquet")]
    )
    for pq in parquets:
        path = os.path.join(date_dir, pq)
        try:
            df = pd.read_parquet(path)
            if df.empty:
                continue
            dfs.append(df)
        except Exception as e:
            print(f"  ⚠️  {pq}: {e}", file=sys.stderr)

    if not dfs:
        return None

    # Normalize key column types before merging (handle object vs datetime conflicts)
    KEY_COLS = {"instrument", "symbol", "date"}

    # Merge all on instrument & date if multiple file-groups share keys
    merged = dfs[0]
    for df in dfs[1:]:
        # Identify common index/key columns
        common = set(merged.columns) & set(df.columns)
        key_cols = KEY_COLS
        keys = [c for c in key_cols if c in common]
        if keys:
            # Coerce key columns to string to avoid object vs datetime merge conflicts
            for k in keys:
                if k in merged.columns and k in df.columns:
                    if merged[k].dtype != df[k].dtype:
                        merged[k] = merged[k].astype(str)
                        df[k] = df[k].astype(str)
            merged = merged.merge(df, on=keys, how="outer")
        else:
            # No overlapping keys - concat columns
            for col in df.columns:
                if col not in merged.columns:
                    merged[col] = df[col]

    return merged


def write_consolidated(
    df: pd.DataFrame,
    output_dir: str,
    year: str,
    date_str: str,
) -> str:
    """Write consolidated DataFrame to ML_FACTORS_ALL_DIR/<year>/factors_YYYYMMDD.parquet."""
    date_compact = date_str.replace("-", "")
    year_dir = os.path.join(output_dir, year)
    os.makedirs(year_dir, exist_ok=True)
    out_path = os.path.join(year_dir, f"factors_{date_compact}.parquet")
    df.to_parquet(out_path, index=False)
    return out_path


def main():
    parser = argparse.ArgumentParser(
        description="Merge file-group parquets into consolidated per-date parquet"
    )
    parser.add_argument(
        "--input-dir",
        default=str(FACTOR_CACHE_DIR),
        help=f"Factor cache dir (default: {FACTOR_CACHE_DIR})",
    )
    parser.add_argument(
        "--output-dir",
        default=str(ML_FACTORS_ALL_DIR),
        help=f"Output dir (default: {ML_FACTORS_ALL_DIR})",
    )
    parser.add_argument(
        "--years", nargs="+", type=str, default=None,
        help="Years to process, e.g. --years 2024 2025 2026",
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Overwrite existing consolidated parquet files",
    )
    args = parser.parse_args()

    input_root = args.input_dir
    output_root = args.output_dir
    os.makedirs(output_root, exist_ok=True)

    # Discover available years
    if args.years:
        years = [y for y in args.years if os.path.isdir(os.path.join(input_root, y))]
    else:
        years = sorted(
            d for d in os.listdir(input_root)
            if os.path.isdir(os.path.join(input_root, d))
            and d.isdigit()
        )

    print(f"Input:  {input_root}")
    print(f"Output: {output_root}")
    print(f"Years:  {years}")

    total_merged = 0
    total_skipped = 0
    t0 = time.time()

    for year in years:
        year_dir = os.path.join(input_root, year)
        date_dirs = sorted(
            d for d in os.listdir(year_dir)
            if os.path.isdir(os.path.join(year_dir, d))
        )
        print(f"\n{year}: {len(date_dirs)} dates")

        for i, date_dir in enumerate(date_dirs):
            out_date = date_dir.replace("-", "")
            out_path = os.path.join(
                output_root, year, f"factors_{out_date}.parquet"
            )

            if not args.overwrite and os.path.exists(out_path):
                total_skipped += 1
                continue

            full = load_factor_panel(input_root, date_dir)
            if full is None:
                continue

            _ = write_consolidated(full, output_root, year, date_dir)
            total_merged += 1

            if (i + 1) % 100 == 0:
                elapsed = time.time() - t0
                print(f"  [{i+1}/{len(date_dirs)}] merged {total_merged} files ({elapsed:.0f}s)")

        elapsed = time.time() - t0
        print(f"  → {year} done: {total_merged} merged, {total_skipped} skipped ({elapsed:.0f}s)")

    elapsed = time.time() - t0
    print(f"\nTotal: {total_merged} merged, {total_skipped} skipped ({elapsed:.0f}s)")


if __name__ == "__main__":
    main()
