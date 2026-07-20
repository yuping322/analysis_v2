import os
import sys
import pandas as pd

base = 'data_cache/market_data/daily/stock_valuation'
dates = sorted(os.listdir(base))[-3:]
for d in dates:
    path = f'{base}/{d}/data.parquet'
    if os.path.exists(path):
        df = pd.read_parquet(path)
        src = df['_source'].unique().tolist() if '_source' in df.columns else None
        sys.stdout.write(f'{d}: shape={df.shape} src={src}\n')
        sys.stdout.write(f'cols: {list(df.columns)}\n')
        sys.stdout.write(f'sym sample: {df["symbol"].head(3).tolist()}\n')
        sys.stdout.flush()
