"""
Fetch latest data directly - index, industry, macro
Bypasses the slow full sync that reprocesses all history
"""
import pandas as pd
from pathlib import Path
from analysis_v2.data import get_data_source

BASE = Path('/Users/fengzhi/Downloads/git2/analysis_v2/data_cache')
ds = get_data_source()

INDICES = [
    '000001.SH', '000016.SH', '000300.SH', '000905.SH', '000906.SH',
    '000985.SH', '399005.SZ', '399006.SZ', '399101.SZ', '399102.SZ', '399303.SZ',
]

print(f"Data source: {type(ds).__name__}")
print()

# 1. Fetch latest index data
print("=== INDEX DATA ===")
idx_dir = BASE / 'market_data/daily/index_daily'
latest_existing = max(d.name.replace('date=','') for d in idx_dir.glob('date=*')) if idx_dir.exists() else '2026-01-01'
print(f"Latest existing index date: {latest_existing}")

new_idx_data = []
for idx_code in INDICES:
    try:
        df = ds.get_index_daily(idx_code, start_date=latest_existing, end_date='2026-06-22')
        if df is not None and len(df) > 0:
            print(f"  {idx_code}: {len(df)} rows, dates {df['date'].min()} ~ {df['date'].max()}")
            new_idx_data.append(df)
        else:
            print(f"  {idx_code}: no new data")
    except Exception as e:
        print(f"  {idx_code}: ERROR - {type(e).__name__}")

if new_idx_data:
    all_idx = pd.concat(new_idx_data, ignore_index=True)
    print(f"\nTotal new index rows: {len(all_idx)}")
    # Save by date partition
    for date_val, group in all_idx.groupby('date'):
        date_str = pd.Timestamp(date_val).strftime('%Y-%m-%d')
        partition_dir = idx_dir / f'date={date_str}'
        partition_dir.mkdir(parents=True, exist_ok=True)
        existing_file = partition_dir / 'data.parquet'
        if existing_file.exists():
            existing = pd.read_parquet(existing_file)
            combined = pd.concat([existing, group], ignore_index=True)
            combined = combined.drop_duplicates(subset=['index_code'], keep='last')
            combined.to_parquet(existing_file, index=False)
        else:
            group.to_parquet(existing_file, index=False)
        print(f"  Saved {len(group)} rows for {date_str}")
    print("Index data saved!")
else:
    print("No new index data to save")

# 2. Fetch industry data
print("\n=== INDUSTRY DATA ===")
ind_dir = BASE / 'market_data/daily/industry_daily'
latest_ind = max(d.name.replace('date=','') for d in ind_dir.glob('date=*')) if ind_dir.exists() else '2026-01-01'
print(f"Latest existing industry date: {latest_ind}")

try:
    df_ind = ds.get_industry_daily(start_date=latest_ind, end_date='2026-06-22')
    if df_ind is not None and len(df_ind) > 0:
        print(f"Industry data: {len(df_ind)} rows, dates {df_ind['date'].min()} ~ {df_ind['date'].max()}")
        for date_val, group in df_ind.groupby('date'):
            date_str = pd.Timestamp(date_val).strftime('%Y-%m-%d')
            partition_dir = ind_dir / f'date={date_str}'
            partition_dir.mkdir(parents=True, exist_ok=True)
            group.to_parquet(partition_dir / 'data.parquet', index=False)
            print(f"  Saved {len(group)} rows for {date_str}")
    else:
        print("No new industry data")
except Exception as e:
    print(f"Industry ERROR: {type(e).__name__}: {e}")

# 3. Fetch north money
print("\n=== NORTH MONEY ===")
nm_dir = BASE / 'market_data/daily/north_money'
latest_nm = max(d.name.replace('date=','') for d in nm_dir.glob('date=*')) if nm_dir.exists() else '2026-01-01'
print(f"Latest existing north_money date: {latest_nm}")

try:
    df_nm = ds.get_north_money(start_date=latest_nm, end_date='2026-06-22')
    if df_nm is not None and len(df_nm) > 0:
        print(f"North money: {len(df_nm)} rows, dates {df_nm['date'].min()} ~ {df_nm['date'].max()}")
        for date_val, group in df_nm.groupby('date'):
            date_str = pd.Timestamp(date_val).strftime('%Y-%m-%d')
            partition_dir = nm_dir / f'date={date_str}'
            partition_dir.mkdir(parents=True, exist_ok=True)
            group.to_parquet(partition_dir / 'data.parquet', index=False)
            print(f"  Saved {len(group)} rows for {date_str}")
    else:
        print("No new north money data")
except Exception as e:
    print(f"North money ERROR: {type(e).__name__}: {e}")

# 4. Fetch SHIBOR
print("\n=== SHIBOR ===")
sh_dir = BASE / 'market_data/daily/shibor_rate'
latest_sh = max(d.name.replace('date=','') for d in sh_dir.glob('date=*')) if sh_dir.exists() else '2026-01-01'
print(f"Latest existing shibor date: {latest_sh}")

try:
    df_sh = ds.get_shibor_rate(start_date=latest_sh, end_date='2026-06-22')
    if df_sh is not None and len(df_sh) > 0:
        print(f"SHIBOR: {len(df_sh)} rows")
        for date_val, group in df_sh.groupby('date'):
            date_str = pd.Timestamp(date_val).strftime('%Y-%m-%d')
            partition_dir = sh_dir / f'date={date_str}'
            partition_dir.mkdir(parents=True, exist_ok=True)
            group.to_parquet(partition_dir / 'data.parquet', index=False)
        print(f"  Saved SHIBOR data")
    else:
        print("No new SHIBOR data")
except Exception as e:
    print(f"SHIBOR ERROR: {type(e).__name__}: {e}")

# 5. Fetch bond yield
print("\n=== BOND YIELD ===")
by_dir = BASE / 'market_data/daily/bond_yield'
latest_by = max(d.name.replace('date=','') for d in by_dir.glob('date=*')) if by_dir.exists() else '2026-01-01'
print(f"Latest existing bond_yield date: {latest_by}")

try:
    df_by = ds.get_bond_yield(start_date=latest_by, end_date='2026-06-22')
    if df_by is not None and len(df_by) > 0:
        print(f"Bond yield: {len(df_by)} rows")
        for date_val, group in df_by.groupby('date'):
            date_str = pd.Timestamp(date_val).strftime('%Y-%m-%d')
            partition_dir = by_dir / f'date={date_str}'
            partition_dir.mkdir(parents=True, exist_ok=True)
            group.to_parquet(partition_dir / 'data.parquet', index=False)
        print(f"  Saved bond yield data")
    else:
        print("No new bond yield data")
except Exception as e:
    print(f"Bond yield ERROR: {type(e).__name__}: {e}")

print("\n===== FETCH COMPLETE =====")
