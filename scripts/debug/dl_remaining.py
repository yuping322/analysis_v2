import pandas as pd, glob, sys, os, time

os.chdir("/Users/fengzhi/Downloads/git2/analysis_v2")
sys.path.insert(0, ".")

f = glob.glob('data_cache/market_data/daily/stock_daily/date=2026-04-30/*.parquet')
cached = set(pd.read_parquet(f[0])['symbol'].unique())
with open('all_symbols.txt') as fh:
    target = set(line.strip() for line in fh if line.strip())
missing = sorted(target - cached)
print(f'Missing: {len(missing)}')
if not missing:
    exit(0)

from analysis_v2.data.router import AutoDataSource
ds = AutoDataSource()

all_dfs = []
for sym in missing:
    try:
        df = ds.get_stock_daily(sym, count=2600, adjust="qfq")
        if df is not None and not df.empty:
            df = df.reset_index()
            df['symbol'] = sym
            all_dfs.append(df)
    except:
        pass

if not all_dfs:
    print("No data downloaded")
    exit(1)

combined = pd.concat(all_dfs, ignore_index=True)
combined['adjust'] = 'qfq'
if 'date' not in combined.columns:
    print(f"ERROR: no date column, cols={list(combined.columns)}")
    exit(1)
combined['date'] = pd.to_datetime(combined['date'])

BASE = "data_cache/market_data/daily/stock_daily"
written = 0
for date_val, grp in combined.groupby(combined['date'].dt.date):
    date_key = str(date_val)
    part_dir = f"{BASE}/date={date_key}"
    os.makedirs(part_dir, exist_ok=True)
    existing_files = glob.glob(f"{part_dir}/*.parquet")
    if existing_files:
        existing = pd.read_parquet(existing_files[0])
        merged = pd.concat([existing, grp], ignore_index=True)
        merged = merged.drop_duplicates(subset=["symbol", "date", "adjust"], keep="last")
        os.remove(existing_files[0])
    else:
        merged = grp
    merged.to_parquet(f"{part_dir}/part_remaining.parquet", index=False)
    written += len(grp)

total_now = len(pd.read_parquet(glob.glob(f'{BASE}/date=2026-04-30/*.parquet')[0]))
print(f"Added {written} rows across {combined['date'].dt.date.nunique()} dates")
print(f"Total symbols now: {total_now}")
remaining = target - set(pd.read_parquet(glob.glob(f'{BASE}/date=2026-04-30/*.parquet')[0])['symbol'].unique())
print(f"Still missing: {len(remaining)}")
