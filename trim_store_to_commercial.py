"""清理因子存储：裁减到只保留 commercial symbols (~913只)"""
import pandas as pd
from pathlib import Path
from analysis_v2.factor_compute.runner import get_commercial_symbols
from analysis_v2.core.config import CACHE_DIR

com_syms = set(get_commercial_symbols())
print(f'Commercial symbols: {len(com_syms)}')

factors_dir = CACHE_DIR / 'factors'
total_before, total_after = 0, 0

for year_dir in sorted(factors_dir.iterdir()):
    if not year_dir.is_dir() or not year_dir.name.isdigit():
        continue
    for date_dir in sorted(year_dir.iterdir()):
        parquet_file = date_dir / 'factors.parquet'
        if not parquet_file.exists():
            continue
        df = pd.read_parquet(parquet_file)
        before = len(df)
        total_before += before
        df = df[df['symbol'].isin(com_syms)].reset_index(drop=True)
        after = len(df)
        total_after += after
        if after < before:
            df.to_parquet(parquet_file, index=False)
            print(f'{date_dir.name}: {before} -> {after} stocks (removed {before-after})')

print(f'\nTotal: {total_before} -> {total_after} rows')
