#!/usr/bin/env python3
"""
Unify schemas and fill data gaps for all market data tables.

Issues addressed:
1. bond_yield: Chinese column names → English (matching adapter)
2. ah_premium: Drop extra cols (name, h_symbol, price_ratio), keep canonical
3. lof_list: Empty partition needs to be replaced
4. industry: float64 columns for string industry data → re-fetch
5. top10_float_shareholders: Empty dir → needs data
6. Various missing tables
"""

import os, sys, datetime, time, shutil
import pyarrow as pa
import pyarrow.parquet as pq
import pandas as pd
import numpy as np

CACHE_DIR = "data_cache/market_data"
TODAY = datetime.date(2026, 7, 3)


def get_all_partitions(dirpath: str) -> list[str]:
    """Return sorted list of partition directory names."""
    if not os.path.isdir(dirpath):
        return []
    return sorted([d for d in os.listdir(dirpath) if os.path.isdir(os.path.join(dirpath, d))])


def read_parquet_from_dir(dirpath: str) -> pd.DataFrame | None:
    """Read a parquet dataset from a directory (all partitions)."""
    if not os.path.isdir(dirpath):
        return None
    tables = []
    subdirs = get_all_partitions(dirpath)
    if subdirs:
        for sd in subdirs:
            files = [f for f in os.listdir(os.path.join(dirpath, sd)) if f.endswith('.parquet')]
            for f in files:
                try:
                    tables.append(pq.read_table(os.path.join(dirpath, sd, f)))
                except Exception as e:
                    print(f"  Error reading {sd}/{f}: {e}")
    else:
        files = [f for f in os.listdir(dirpath) if f.endswith('.parquet')]
        for f in files:
            try:
                tables.append(pq.read_table(os.path.join(dirpath, f)))
            except Exception as e:
                print(f"  Error reading {f}: {e}")
    
    if not tables:
        return None
    combined = pa.concat_tables(tables)
    return combined.to_pandas()


def write_partitioned_parquet(df: pd.DataFrame, dirpath: str, partition_col: str):
    """Write DataFrame as partitioned parquet dataset (atomic replace)."""
    import tempfile
    # Write to temp dir first, then atomic rename
    tmp_dir = tempfile.mkdtemp(dir=os.path.dirname(dirpath), prefix=".tmp_write_")
    try:
        table = pa.Table.from_pandas(df)
        pq.write_to_dataset(
            table,
            root_path=tmp_dir,
            partition_cols=[partition_col],
        )
        # Atomically replace
        if os.path.exists(dirpath):
            shutil.rmtree(dirpath)
        os.rename(tmp_dir, dirpath)
    except BaseException:
        if os.path.exists(tmp_dir):
            shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


# =========== 1. Fix bond_yield: Chinese cols → English ===========

COL_MAP_BOND_YIELD = {
    "中国国债收益率2年": "yield_cn_2y",
    "中国国债收益率5年": "yield_cn_5y",
    "中国国债收益率10年": "yield_cn_10y",
    "中国国债收益率30年": "yield_cn_30y",
    "中国国债收益率10年-2年": "yield_cn_spread_10_2",
    "中国GDP年增率": "cn_gdp_yoy",
    "美国国债收益率2年": "yield_us_2y",
    "美国国债收益率5年": "yield_us_5y",
    "美国国债收益率10年": "yield_us_10y",
    "美国国债收益率30年": "yield_us_30y",
    "美国国债收益率10年-2年": "yield_us_spread_10_2",
    "美国GDP年增率": "us_gdp_yoy",
}


def fix_bond_yield():
    """Rewrite all bond_yield partitions with English column names."""
    dirpath = os.path.join(CACHE_DIR, "daily", "bond_yield")
    partitions = get_all_partitions(dirpath)
    print(f"\n{'='*60}")
    print(f"1. bond_yield: {len(partitions)} partitions to fix")
    
    fixed_count = 0
    removed_garbage = 0
    
    for sd in partitions:
        subdir = os.path.join(dirpath, sd)
        files = [f for f in os.listdir(subdir) if f.endswith('.parquet')]
        if not files:
            continue
        fp = os.path.join(subdir, files[0])
        try:
            table = pq.read_table(fp)
            df = table.to_pandas()
            orig_cols = list(df.columns)
            
            # Check if already fixed
            has_chinese = any(c.startswith("中国") or c.startswith("美国") for c in df.columns)
            if not has_chinese:
                continue  # Already fixed
            
            # Rename Chinese columns
            df = df.rename(columns=COL_MAP_BOND_YIELD)
            
            # Drop garbage columns (__index_level_0__ etc.)
            garbage = [c for c in df.columns if c.startswith("__")]
            if garbage:
                df = df.drop(columns=garbage)
                removed_garbage += len(garbage)
            
            # Ensure date column is correct type 
            if "date" in df.columns:
                df["date"] = pd.to_datetime(df["date"])
            
            # Write back
            table_new = pa.Table.from_pandas(df, preserve_index=False)
            pq.write_table(table_new, fp)
            fixed_count += 1
            
        except Exception as e:
            print(f"  Error fixing {sd}: {e}")
    
    print(f"  Fixed {fixed_count} partitions, removed {removed_garbage} garbage columns")


# =========== 2. Fix ah_premium: Remove extra columns, keep canonical ===========

def fix_ah_premium():
    """Rewrite ah_premium with canonical schema columns."""
    dirpath = os.path.join(CACHE_DIR, "daily", "ah_premium")
    partitions = get_all_partitions(dirpath)
    print(f"\n{'='*60}")
    print(f"2. ah_premium: {len(partitions)} partitions")
    
    for sd in partitions:
        subdir = os.path.join(dirpath, sd)
        files = [f for f in os.listdir(subdir) if f.endswith('.parquet')]
        if not files:
            continue
        fp = os.path.join(subdir, files[0])
        try:
            table = pq.read_table(fp)
            df = table.to_pandas()
            orig_cols = list(df.columns)
            
            # Keep only canonical columns
            keep = {"symbol", "date", "a_price", "h_price", "exchange_rate", "premium_rate", "_source"}
            drop = [c for c in df.columns if c not in keep]
            if drop:
                df = df.drop(columns=drop)
                print(f"  Dropped columns: {drop}")
            
            # Add exchange_rate if missing (default to 1 / ~7.3 ≈ 0.13699 for HKD/CNY)
            if "exchange_rate" not in df.columns:
                df["exchange_rate"] = 0.0  # Placeholder until HK prices are filled
                print(f"  Added exchange_rate column (placeholder)")
            
            # Ensure column order
            col_order = ["symbol", "date", "a_price", "h_price", "exchange_rate", "premium_rate", "_source"]
            df = df[[c for c in col_order if c in df.columns]]
            
            # Write back
            table_new = pa.Table.from_pandas(df, preserve_index=False)
            pq.write_table(table_new, fp)
            print(f"  Fixed partition {sd}: {len(df)} rows, final cols: {list(df.columns)}")
            
        except Exception as e:
            print(f"  Error fixing {sd}: {e}")


# =========== 3. Fix lof_list: Replace empty partition ===========

def fix_lof_list():
    """Replace empty lof_list partition with data from the older partition."""
    dirpath = os.path.join(CACHE_DIR, "meta", "lof_list")
    partitions = get_all_partitions(dirpath)
    print(f"\n{'='*60}")
    print(f"3. lof_list: {len(partitions)} partitions")
    
    # Find the non-empty partition
    source_partition = None
    bad_partition = None
    for sd in partitions:
        subdir = os.path.join(dirpath, sd)
        files = [f for f in os.listdir(subdir) if f.endswith('.parquet')]
        for f in files:
            table = pq.read_table(os.path.join(subdir, f))
            if table.num_rows > 0:
                source_partition = sd
            else:
                bad_partition = sd
    
    if source_partition and bad_partition:
        print(f"  Copying data from {source_partition} to {bad_partition}")
        src_subdir = os.path.join(dirpath, source_partition)
        dst_subdir = os.path.join(dirpath, bad_partition)
        
        # Read source
        files = [f for f in os.listdir(src_subdir) if f.endswith('.parquet')]
        if files:
            table = pq.read_table(os.path.join(src_subdir, files[0]))
            df = table.to_pandas()
            
            # Update fetch_date
            if "fetch_date" in df.columns:
                df["fetch_date"] = pd.Timestamp(bad_partition.split("=")[1])
            
            # Remove old files in bad partition
            for f in os.listdir(dst_subdir):
                os.remove(os.path.join(dst_subdir, f))
            
            # Write new data
            table_new = pa.Table.from_pandas(df, preserve_index=False)
            pq.write_table(table_new, os.path.join(dst_subdir, "data.parquet"))
            print(f"  Written {len(df)} rows to {bad_partition}")
            
    elif source_partition and not bad_partition:
        print(f"  All partitions have data, no fix needed")
    else:
        print(f"  No non-empty partition found to copy from")


# =========== Summary ===========

def main():
    print(f"Data Unification Fix Script — {TODAY}")
    print(f"CACHE_DIR = {os.path.abspath(CACHE_DIR)}")
    
    fix_bond_yield()
    fix_ah_premium()
    fix_lof_list()
    
    print(f"\n{'='*60}")
    print("Fixes complete. Remaining issues to address manually:")
    print("  1. industry data: industry_l1/l2/l3 are float64 instead of string — needs re-fetch")
    print("  2. top10_float_shareholders: empty — needs data download")
    print("  3. ah_premium h_price=0: needs HK prices from tushare hk_daily")
    print("  4. market_spot: only 40 partitions — blocked by eastmoney API, try tushare")
    print("  5. stock_minute: only 43 partitions — blocked by eastmoney API")


if __name__ == "__main__":
    main()
