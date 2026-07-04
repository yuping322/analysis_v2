#!/usr/bin/env python3
"""Backfill daily hist data for 10 missing SH bond ETFs via tushare fund_daily.

Missing codes (in V5 achievement data but no daily hist):
  511010, 511020, 511030, 511060, 511180, 511220, 511260, 511270, 511360, 511380

Merges into existing hivedate partitions under data_cache/market_data/daily/etf_hist/
"""
import os, sys
from analysis_v2.core.config import TUSHARE_TOKEN
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ['ANALYSIS_LOG_LEVEL'] = 'WARNING'

import tushare as ts
ts.set_token('4b33969578cd316eb788f60605711745360834aded78ac672f2a0537')
pro = ts.pro_api()

MISSING_CODES = ['511010', '511020', '511030', '511060', '511180',
                  '511220', '511260', '511270', '511360', '511380']
DATA_DIR = 'data_cache/market_data/daily/etf_hist'

def main():
    # Determine date range from existing data
    existing_dates = sorted([
        d.replace('date=', '') for d in os.listdir(DATA_DIR)
        if d.startswith('date=') and os.path.isdir(os.path.join(DATA_DIR, d))
    ])
    if not existing_dates:
        start_date = '20260401'
    else:
        # Start 1 month before earliest existing date
        earliest = existing_dates[0].replace('-', '')
        from datetime import datetime, timedelta
        dt = datetime.strptime(earliest, '%Y%m%d')
        dt -= timedelta(days=30)
        start_date = dt.strftime('%Y%m%d')
    
    end_date = '20260630'
    print(f'Date range: {start_date} -> {end_date}')

    for code in MISSING_CODES:
        ts_code = f'{code}.SH'
        print(f'\nDownloading {ts_code}...', end=' ')
        sys.stdout.flush()
        
        df = pro.fund_daily(ts_code=ts_code, start_date=start_date, end_date=end_date)
        if df.empty:
            print(f'NO DATA')
            continue
        
        # Map columns
        df = df.rename(columns={
            'ts_code': 'etf_code',
            'trade_date': 'date',
            'vol': 'volume',
        })
        # Convert date to datetime
        df['date'] = pd.to_datetime(df['date'])
        # Keep only needed columns
        keep = ['etf_code', 'date', 'open', 'high', 'low', 'close', 'volume', 'amount']
        df = df[[c for c in keep if c in df.columns]]
        df = df.sort_values('date')
        
        print(f'{len(df)} rows, date range: {df["date"].min().date()} -> {df["date"].max().date()}')
        
        # Merge into hivedate partitions
        for date_val, grp in df.groupby(df['date'].dt.date):
            partition = f'date={date_val}'
            part_path = os.path.join(DATA_DIR, partition)
            os.makedirs(part_path, exist_ok=True)
            fpath = os.path.join(part_path, 'data.parquet')
            
            grp_out = grp.drop(columns=['date']).copy()
            
            if os.path.exists(fpath):
                existing = pd.read_parquet(fpath)
                # Remove duplicate entries for this code if any
                existing = existing[existing['etf_code'] != ts_code]
                combined = pd.concat([existing, grp_out], ignore_index=True)
                combined.to_parquet(fpath, index=False)
                print(f'  Merged {len(grp_out)} rows -> {partition} (total {len(combined)})')
            else:
                grp_out.to_parquet(fpath, index=False)
                print(f'  Created {partition} with {len(grp_out)} rows')

    # Verify
    print('\n=== Verification ===')
    all_codes_now = set()
    for d in sorted(os.listdir(DATA_DIR)):
        if d.startswith('date='):
            df = pd.read_parquet(os.path.join(DATA_DIR, d, 'data.parquet'))
            all_codes_now.update(df['etf_code'].unique())
    sh_codes = sorted([c for c in all_codes_now if c.startswith('511')])
    print(f'SH 511xxx codes now in daily hist: {sh_codes}')
    print(f'Total: {len(sh_codes)}')
    missing_still = [f'{c}.SH' for c in MISSING_CODES if f'{c}.SH' not in all_codes_now]
    if missing_still:
        print(f'STILL MISSING: {missing_still}')
    else:
        print('All 10 backfilled successfully!')

if __name__ == '__main__':
    main()
