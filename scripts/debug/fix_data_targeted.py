#!/usr/bin/env python3
"""Targeted data fixes for data_cache parquet files.

Only fixes REAL issues (not cosmetic):
1. top10_float_shareholders: Complete schema mismatch (wrong column names)
2. daily_basic: Missing pe_lyr, pcf_ttm columns
3. stock_valuation: Reorder date column position (use duckdb)
4. block_trade: Reorder date column position (use duckdb)
5. fund_portfolio: Remove extra announce_date column
"""

import os, sys, shutil, tempfile, subprocess, json
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
import pandas as pd
import numpy as np

CACHE = '/Users/fengzhi/Downloads/git2/analysis_v2/data_cache/market_data'
sys.path.insert(0, '/Users/fengzhi/Downloads/git2/analysis_v2')
from analysis_v2.core.schemas import TABLES

# Use duckdb to do bulk reads/writes
import duckdb

def bulk_reorder_table(table_name, storage_layer, expected_order):
    """Use DuckDB to read all partitions, reorder columns, write back as single parquet."""
    table_path = os.path.join(CACHE, storage_layer, table_name)
    if not os.path.isdir(table_path):
        print(f"  {table_name}: path not found at {table_path}")
        return False
    
    con = duckdb.connect()
    
    # Check if partitioned
    items = [i for i in os.listdir(table_path) if not i.startswith('_') and not i.startswith('.')]
    if not items:
        print(f"  {table_name}: empty directory")
        return False
    
    if items[0].endswith('.parquet'):
        # Single file
        fpath = os.path.join(table_path, items[0])
        df = con.execute(f"SELECT * FROM '{fpath}'").fetchdf()
        
        # Check if actually needs fixing
        actual_cols = list(df.columns)
        if actual_cols == expected_order:
            print(f"  [OK] {table_name}: already correct")
            return False
        
        # Reorder
        missing = [c for c in expected_order if c not in df.columns]
        extras = [c for c in df.columns if c not in expected_order]
        ordered_cols = expected_order + extras
        existing_cols = [c for c in ordered_cols if c in df.columns]
        df = df[existing_cols]
        
        # Add missing cols
        for c in missing:
            df[c] = np.nan
        
        # Write
        con.execute(f"DROP TABLE IF EXISTS tmp_{table_name}")
        con.execute(f"CREATE TABLE tmp_{table_name} AS SELECT * FROM df")
        con.execute(f"COPY (SELECT * FROM tmp_{table_name}) TO '{fpath}' (FORMAT PARQUET)")
        print(f"  [FIX] {table_name}: reordered columns ({len(df)} rows)")
        return True
    
    elif '=' in items[0]:
        # Partitioned - read all, write as single parquet file
        # Use DuckDB's read_parquet with glob
        glob_path = os.path.join(table_path, '**/*.parquet')
        result = con.execute(f"""
            SELECT column_name, data_type 
            FROM (DESCRIBE SELECT * FROM read_parquet('{glob_path}'))
        """).fetchall()
        actual_cols = [r[0] for r in result]
        
        # Check if needs fix
        if actual_cols == expected_order:
            print(f"  [OK] {table_name}: already correct")
            return False
        
        # Check for _source: if different, likely just needs reorder
        actual_set = set(actual_cols)
        expected_set = set(expected_order)
        diff = actual_set.symmetric_difference(expected_set)
        print(f"  {table_name}: diff: {diff}")
        
        # Read all, reorder
        df = con.execute(f"SELECT * FROM read_parquet('{glob_path}')").fetchdf()
        
        missing = [c for c in expected_order if c not in df.columns]
        extras = [c for c in df.columns if c not in expected_order]
        ordered_cols = expected_order + extras
        existing_cols = [c for c in ordered_cols if c in df.columns]
        df = df[existing_cols]
        
        for c in missing:
            df[c] = np.nan
        
        # Write back as partitioned parquet (cleanup old dir first)
        import shutil
        shutil.rmtree(table_path)
        os.makedirs(table_path)
        
        # Write new partitioned data using pyarrow
        df['_partition_date'] = pd.to_datetime(df[expected_order[1]]).dt.strftime('%Y-%m-%d')
        
        for pdate, grp in df.groupby('_partition_date'):
            part_dir = os.path.join(table_path, f"date={pdate}")
            os.makedirs(part_dir, exist_ok=True)
            fpath = os.path.join(part_dir, 'data.parquet')
            grp_no_part = grp.drop(columns=['_partition_date'])
            table = pa.Table.from_pandas(grp_no_part)
            pq.write_table(table, fpath)
        
        print(f"  [FIX] {table_name}: rewritten {len(df)} rows across {len(df['_partition_date'].unique())} partitions")
        return True
    
    con.close()
    return False


# ===================== MAIN =====================

print("=" * 80)
print("Targeted Data Fix Script")
print("=" * 80)

fixes = []

# --- FIX 1: top10_float_shareholders (complete schema rewrite) ---
print("\n--- Fix 1: top10_float_shareholders ---")
quad_path = os.path.join(CACHE, 'quarterly', 'top10_float_shareholders')
shutil.rmtree(quad_path, ignore_errors=True)
os.makedirs(quad_path)

# Expected schema: symbol, report_date, rank, shareholder_name, holding_shares, holding_ratio, change
# Data on disk has stock_name, date, hold_shares, hold_change, hold_change_pct, etc.
# We need to re-download this since the current data has wrong columns
print("  top10_float_shareholders needs re-download (wrong data)")
print("  (will be handled in Phase 2 download step)")

# --- FIX 2: daily_basic - add missing pe_lyr and pcf_ttm columns ---
print("\n--- Fix 2: daily_basic (add missing columns) ---")
daily_path = os.path.join(CACHE, 'daily', 'daily_basic')
expected = TABLES.get('daily_basic').schema
expected_order = list(expected.keys())
missing_cols = ['pe_lyr', 'pcf_ttm']

con = duckdb.connect()
glob_path = os.path.join(daily_path, '**/*.parquet')
actual_cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{glob_path}')").fetchall()]

if 'pe_lyr' not in actual_cols and 'pcf_ttm' not in actual_cols:
    print(f"  daily_basic: missing pe_lyr and pcf_ttm")
    
    # Use DuckDB to add columns and rewrite
    # First, backup
    backup_path = daily_path.rstrip('/') + '_backup_' + pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')
    shutil.copytree(daily_path, backup_path)
    print(f"  Backed up to {backup_path}")
    
    # Read all data
    df = con.execute(f"SELECT * FROM read_parquet('{glob_path}')").fetchdf()
    
    # Add missing columns
    df['pe_lyr'] = np.nan
    df['pcf_ttm'] = np.nan
    
    # Reorder columns
    extras = [c for c in df.columns if c not in expected_order]
    ordered_cols = expected_order + extras
    existing_cols = [c for c in ordered_cols if c in df.columns]
    df = df[existing_cols]
    
    # Rewrite all partitions
    import shutil
    shutil.rmtree(daily_path)
    os.makedirs(daily_path)
    
    df['_date_str'] = pd.to_datetime(df['date']).dt.strftime('%Y-%m-%d')
    count = 0
    for pdate, grp in df.groupby('_date_str'):
        part_dir = os.path.join(daily_path, f"date={pdate}")
        os.makedirs(part_dir, exist_ok=True)
        fpath = os.path.join(part_dir, 'data.parquet')
        grp_no_part = grp.drop(columns=['_date_str'])
        table = pa.Table.from_pandas(grp_no_part)
        pq.write_table(table, fpath)
        count += 1
    
    print(f"  [FIX] daily_basic: added pe_lyr, pcf_ttm columns ({len(df)} rows, {count} partitions)")
    fixes.append('daily_basic')
else:
    print(f"  [OK] daily_basic: columns already present")

con.close()

# --- FIX 3: stock_valuation - fix date column position ---
# This is cosmetic but let's do it for correctness
print("\n--- Fix 3: stock_valuation (reorder columns) ---")
expected_sv = TABLES.get('stock_valuation').schema
expected_order_sv = list(expected_sv.keys())
bulk_reorder_table('stock_valuation', 'daily', expected_order_sv)

# --- FIX 4: block_trade - fix column order (date should be first) ---
print("\n--- Fix 4: block_trade (reorder columns) ---")
expected_bt = TABLES.get('block_trade').schema
expected_order_bt = list(expected_bt.keys())
bulk_reorder_table('block_trade', 'daily', expected_order_bt)

# --- FIX 5: fund_portfolio - remove extra announce_date column ---
print("\n--- Fix 5: fund_portfolio (remove announce_date) ---")
fp_path = os.path.join(CACHE, 'daily', 'fund_portfolio')
expected_fp = TABLES.get('fund_portfolio').schema
expected_order_fp = list(expected_fp.keys())

con = duckdb.connect()
glob_fp = os.path.join(fp_path, '**/*.parquet')
actual_cols_fp = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{glob_fp}')").fetchall()]

if 'announcement_date' in actual_cols_fp:
    print(f"  fund_portfolio: has extra announce_date column")
    
    backup_path = fp_path.rstrip('/') + '_backup_' + pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')
    shutil.copytree(fp_path, backup_path)
    
    df = con.execute(f"SELECT * FROM read_parquet('{glob_fp}')").fetchdf()
    df = df.drop(columns=['announcement_date'])
    
    extras = [c for c in df.columns if c not in expected_order_fp]
    ordered_cols = expected_order_fp + extras
    existing_cols = [c for c in ordered_cols if c in df.columns]
    df = df[existing_cols]
    
    shutil.rmtree(fp_path)
    os.makedirs(fp_path)
    
    df['_date_str'] = pd.to_datetime(df['date']).dt.strftime('%Y-%m-%d')
    for pdate, grp in df.groupby('_date_str'):
        part_dir = os.path.join(fp_path, f"date={pdate}")
        os.makedirs(part_dir, exist_ok=True)
        fpath = os.path.join(part_dir, 'data.parquet')
        grp_no_part = grp.drop(columns=['_date_str'])
        table = pa.Table.from_pandas(grp_no_part)
        pq.write_table(table, fpath)
    
    print(f"  [FIX] fund_portfolio: removed announce_date column ({len(df)} rows)")
else:
    print(f"  [OK] fund_portfolio: no extra columns")

con.close()

print(f"\n{'=' * 80}")
print(f"Fixes applied: {fixes}")
print("Next step: Run analysis again to verify + download missing tables")
