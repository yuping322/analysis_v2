#!/usr/bin/env python3
"""Fix schema inconsistencies in data_cache parquet files.

Fixes:
1. Column reordering to match expected schemas
2. Missing columns (add NaN defaults)
3. Column rename/mapping for mismatched schemas
4. Preserves _source column even if not in schema (harmless + useful)
"""

import os, sys, shutil, tempfile, traceback
import pyarrow.parquet as pq
import pyarrow as pa
import pandas as pd
import numpy as np
from pathlib import Path

CACHE = '/Users/fengzhi/Downloads/git2/analysis_v2/data_cache/market_data'
sys.path.insert(0, '/Users/fengzhi/Downloads/git2/analysis_v2')
from analysis_v2.core.schemas import TABLES

# ==================== SPECIAL REWRITES ====================

def rewrite_top10_float_shareholders(path: str) -> bool:
    """Complete rewrite: existing data has different schema than expected."""
    print(f"    Rewriting top10_float_shareholders...")
    try:
        # Read single file
        fpath = os.path.join(path, 'top10_float_shareholders.parquet')
        if os.path.exists(fpath):
            f = pq.ParquetFile(fpath)
            df = f.read().to_pandas()
        else:
            # Check partitioned
            subs = os.listdir(path)
            dfs = []
            for sd in sorted(subs):
                sd_path = os.path.join(path, sd)
                if os.path.isdir(sd_path):
                    data_file = os.path.join(sd_path, 'data.parquet')
                    if os.path.exists(data_file):
                        dfs.append(pq.read_table(data_file).to_pandas())
            df = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
        
        if df.empty:
            print(f"      No data found")
            return False
        
        print(f"      Original shape: {df.shape}")
        print(f"      Original columns: {list(df.columns)}")
        
        # Expected schema: symbol, report_date, rank, shareholder_name, holding_shares, holding_ratio, change
        result = pd.DataFrame()
        result['symbol'] = df['symbol']
        result['report_date'] = pd.to_datetime(df['report_date']).dt.date
        result['rank'] = df['rank'].astype('int64')
        result['shareholder_name'] = df['shareholder_name']
        result['holding_shares'] = df['hold_shares'].astype('float64')
        # hold_change is the absolute change, use as 'change'
        result['change'] = df['hold_change'].fillna(0).astype('float64')
        
        # Holding ratio - calculate from total or leave NaN (need total shares data)
        # Use hold_change_pct if available, else NaN
        if 'hold_change_pct' in df.columns:
            # holding_ratio isn't directly in data, leave as NaN for download to fill
            pass
        result['holding_ratio'] = np.nan
        
        # Save back
        result = result.astype({
            'symbol': 'object',
            'report_date': 'object',
            'rank': 'int64',
            'shareholder_name': 'object',
            'holding_shares': 'float64',
            'holding_ratio': 'float64',
            'change': 'float64',
        })
        
        # Reorder to match schema
        expected_order = ['symbol', 'report_date', 'rank', 'shareholder_name', 'holding_shares', 'holding_ratio', 'change']
        result = result[expected_order]
        
        # Write back
        table = pa.Table.from_pandas(result)
        pq.write_table(table, fpath)
        print(f"      Rewritten: {len(result)} rows")
        return True
    except Exception as e:
        print(f"      ERROR: {e}")
        traceback.print_exc()
        return False


def fix_stock_valuation(path: str) -> bool:
    """Fix stock_valuation: move date to position 1."""
    print(f"    Fixing stock_valuation column order...")
    try:
        subs = sorted([d for d in os.listdir(path) if not d.startswith('_') and not d.startswith('.')])
        count = 0
        for sd in subs:
            sd_path = os.path.join(path, sd)
            data_file = os.path.join(sd_path, 'data.parquet')
            if not os.path.exists(data_file):
                continue
            f = pq.ParquetFile(data_file)
            cols = [c.name for c in f.schema_arrow]
            
            expected = TABLES.get('stock_valuation').schema
            expected_order = list(expected.keys())
            
            if cols == expected_order:
                continue  # Already correct
            
            # Reorder columns
            df = f.read().to_pandas()
            # Ensure all expected columns exist
            for c in expected_order:
                if c not in df.columns:
                    df[c] = np.nan
            # Also keep any extra columns (like _source)
            extra = [c for c in df.columns if c not in expected_order]
            df = df[expected_order + extra]
            
            # Write back
            table = pa.Table.from_pandas(df)
            pq.write_table(table, data_file)
            count += 1
        
        print(f"      Fixed {count} partitions")
        return True
    except Exception as e:
        print(f"      ERROR: {e}")
        return False


# ==================== GENERIC TABLE FIXER ====================

def fix_table(name: str, disk_path: str) -> dict:
    """Normalize a single table to match its expected schema."""
    result = {'fixed': False, 'partitions_fixed': 0, 'error': None}
    
    if not TABLES.has(name):
        result['error'] = 'Not in schema'
        return result
    
    expected = TABLES.get(name).schema
    expected_order = list(expected.keys())
    
    # Check if it's a single file or partitioned
    items = [i for i in os.listdir(disk_path) if not i.startswith('_') and not i.startswith('.')]
    
    if not items:
        result['error'] = 'Empty directory'
        return result
    
    # Check if partitioned
    if items[0].startswith('date=') or items[0].startswith('report_date=') or \
       items[0].startswith('announce_date=') or items[0].startswith('release_date=') or \
       items[0].startswith('survey_date=') or items[0].startswith('trade_date=') or \
       items[0].startswith('pub_date=') or items[0].startswith('ex_date=') or \
       items[0].startswith('fetch_date=') or items[0].startswith('q_date=') or \
       items[0].startswith('effective_date='):
        # Partitioned - fix each partition
        for sd in sorted(items):
            sd_path = os.path.join(disk_path, sd)
            data_file = os.path.join(sd_path, 'data.parquet')
            if not os.path.exists(data_file):
                continue
            
            try:
                f = pq.ParquetFile(data_file)
                actual_cols = [c.name for c in f.schema_arrow]
                
                if actual_cols == expected_order:
                    result['partitions_fixed'] += 0  # Already correct
                    continue
                
                df = f.read().to_pandas()
                
                # Add missing columns
                for c in expected_order:
                    if c not in df.columns:
                        df[c] = np.nan
                
                # Reorder to expected (keep extra cols at end)
                actual_keep = [c for c in df.columns if c in expected_order]
                extras = [c for c in df.columns if c not in expected_order]
                df = df[actual_keep + extras]
                
                # Ensure date types
                for col in ['date', 'report_date', 'announce_date', 'release_date', 'survey_date',
                           'trade_date', 'pub_date', 'ex_date', 'fetch_date', 'q_date', 'effective_date']:
                    if col in df.columns:
                        df[col] = pd.to_datetime(df[col]).dt.date
                
                # Write back
                table = pa.Table.from_pandas(df)
                pq.write_table(table, data_file)
                result['partitions_fixed'] += 1
            except Exception as e:
                print(f"      Error fixing partition {sd}: {e}")
                result['error'] = str(e)
        
        result['fixed'] = result['partitions_fixed'] > 0
    
    elif items[0].endswith('.parquet'):
        # Single file
        for pf in items:
            fpath = os.path.join(disk_path, pf)
            try:
                f = pq.ParquetFile(fpath)
                actual_cols = [c.name for c in f.schema_arrow]
                
                if actual_cols == expected_order:
                    result['partitions_fixed'] += 0
                    continue
                
                df = f.read().to_pandas()
                
                # Add missing columns
                for c in expected_order:
                    if c not in df.columns:
                        df[c] = np.nan
                
                # Reorder
                actual_keep = [c for c in df.columns if c in expected_order]
                extras = [c for c in df.columns if c not in expected_order]
                df = df[actual_keep + extras]
                
                # Fix dates
                for col in ['date', 'report_date', 'announce_date']:
                    if col in df.columns:
                        df[col] = pd.to_datetime(df[col]).dt.date
                
                table = pa.Table.from_pandas(df)
                pq.write_table(table, fpath)
                result['partitions_fixed'] += 1
            except Exception as e:
                print(f"      Error fixing {pf}: {e}")
                result['error'] = str(e)
        
        result['fixed'] = result['partitions_fixed'] > 0
    
    return result


# ==================== MAIN ====================

storage_layers = ['daily', 'event', 'quarterly', 'meta', 'snapshot']
layer_to_dirs = {
    'daily': os.path.join(CACHE, 'daily'),
    'event': os.path.join(CACHE, 'event'),
    'quarterly': os.path.join(CACHE, 'quarterly'),
    'meta': os.path.join(CACHE, 'meta'),
    'snapshot': os.path.join(CACHE, 'snapshot'),
}

print("=" * 80)
print("Step 1: Fixing schema inconsistencies in all data tables")
print("=" * 80)

# Build disk tables map
disk_tables = {}
for layer, lpath in layer_to_dirs.items():
    if not os.path.isdir(lpath):
        continue
    for d in sorted(os.listdir(lpath)):
        if d.startswith('_') or d.startswith('.'):
            continue
        disk_tables[d] = os.path.join(lpath, d)

# Handle special cases first
print("\n--- Special rewrites ---")

# 1. top10_float_shareholders
for d in disk_tables:
    if 'top10_float' in d:
        rewrite_top10_float_shareholders(disk_tables[d])
        break

# 2. stock_valuation - fix date position
if 'stock_valuation' in disk_tables:
    fix_stock_valuation(disk_tables['stock_valuation'])

# 3. Fix column ordering for all other tables
print("\n--- Normalizing all tables to expected schemas ---")
fix_summary = {'fixed': 0, 'already_ok': 0, 'errors': 0, 'skipped': 0}

for name in sorted(disk_tables.keys()):
    if name == 'corrupted_backup':
        continue  # Skip this
    
    result = fix_table(name, disk_tables[name])
    
    if result.get('error') and result['error'] == 'Not in schema':
        print(f"  [SKIP] {name}: not in schema registry")
        fix_summary['skipped'] += 1
    elif result.get('fixed'):
        print(f"  [FIX]  {name}: fixed {result['partitions_fixed']} partitions")
        fix_summary['fixed'] += 1
    elif result.get('partitions_fixed', 0) >= 0 and not result.get('error'):
        print(f"  [OK]   {name}: already correct ({result.get('partitions_fixed', 0)} unchanged)")
        fix_summary['already_ok'] += 1
    else:
        print(f"  [ERR]  {name}: {result.get('error', 'unknown')}")
        fix_summary['errors'] += 1

print(f"\nSummary: fixed={fix_summary['fixed']}, already_ok={fix_summary['already_ok']}, skipped={fix_summary['skipped']}, errors={fix_summary['errors']}")

print("\nDone! Run analysis again to verify:")
print("  python3 scripts/debug/analyze_data.py")
