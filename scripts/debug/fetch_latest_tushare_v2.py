"""
Fetch latest stock daily + industry data via Tushare
"""
import os
import pandas as pd
from pathlib import Path
import tushare as ts
import time

os.environ['ANALYSIS_TUSHARE_TOKEN'] = '4b33969578cd316eb788f60605711745360834aded78ac672f2a0537'
pro = ts.pro_api(os.environ['ANALYSIS_TUSHARE_TOKEN'])

BASE = Path('/Users/fengzhi/Downloads/git2/analysis_v2/data_cache')

# 1. Fetch SW industry daily for all dates May29-June22
print("=== INDUSTRY DAILY (SW index) ===")
IND_DIR = BASE / 'market_data/daily/industry_daily'

try:
    sw_list = pro.index_basic(market='SW')
    print(f"SW industries: {len(sw_list)} total")

    # Fetch all SW industries
    sw_codes = sw_list['ts_code'].tolist()
    name_map = dict(zip(sw_list['ts_code'], sw_list['name']))

    DATES = ['20260529','20260601','20260602','20260603','20260604','20260605',
             '20260608','20260609','20260610','20260611','20260612','20260615',
             '20260616','20260617','20260618','20260622']

    all_ind = []
    for sc in sw_codes:
        try:
            df = pro.index_daily(ts_code=sc, start_date='20260529', end_date='20260622')
            if df is not None and len(df) > 0:
                df['industry_code'] = sc
                df['industry_name'] = name_map.get(sc, sc)
                df['date'] = pd.to_datetime(df['trade_date'], format='%Y%m%d')
                df = df.rename(columns={'vol': 'volume', 'pct_chg': 'change_pct'})
                all_ind.append(df[['industry_code','industry_name','date','open','high','low','close','volume','amount','change_pct']])
            time.sleep(0.2)
        except Exception as e:
            pass

    if all_ind:
        combined = pd.concat(all_ind, ignore_index=True)
        print(f"Total industry rows: {len(combined)}, {combined['industry_code'].nunique()} industries, {combined['date'].nunique()} dates")
        for date_val, group in combined.groupby('date'):
            date_str = date_val.strftime('%Y-%m-%d')
            partition_dir = IND_DIR / f'date={date_str}'
            partition_dir.mkdir(parents=True, exist_ok=True)
            group.to_parquet(partition_dir / 'data.parquet', index=False)
        print(f"Saved industry data for {combined['date'].nunique()} dates")
except Exception as e:
    print(f"Industry ERROR: {e}")

# 2. Fetch stock daily for latest 5 trading days (for factor calc)
print("\n=== STOCK DAILY (Tushare) ===")
STOCK_DIR = BASE / 'market_data/daily/stock_daily'
TRADE_DATES = ['20260618','20260622']

for td in TRADE_DATES:
    try:
        df = pro.daily(trade_date=td)
        if df is not None and len(df) > 0:
            df['date'] = pd.to_datetime(df['trade_date'], format='%Y%m%d')
            df = df.rename(columns={'ts_code': 'symbol', 'vol': 'volume', 'pct_chg': 'pct_change'})
            # Keep relevant columns
            cols = ['symbol','date','open','high','low','close','volume','amount','pct_change']
            cols = [c for c in cols if c in df.columns]
            df = df[cols]
            date_str = df.iloc[0]['date'].strftime('%Y-%m-%d')
            partition_dir = STOCK_DIR / f'date={date_str}'
            partition_dir.mkdir(parents=True, exist_ok=True)
            df.to_parquet(partition_dir / 'data.parquet', index=False)
            print(f"  {td}: {len(df)} stocks saved for {date_str}")
        time.sleep(0.5)
    except Exception as e:
        print(f"  {td}: ERROR - {e}")

# 3. Fetch latest concept/sector data
print("\n=== CONCEPT DATA ===")
try:
    concept = pro.concept()
    print(f"Concepts: {len(concept)} total")
    # Get concept daily for top concepts
    concept_codes = concept['code'].tolist()[:50]
    all_concept = []
    for cc in concept_codes:
        try:
            df = pro.concept_daily(ts_code=cc, start_date='20260529', end_date='20260622')
            if df is not None and len(df) > 0:
                df['concept_code'] = cc
                all_concept.append(df)
            time.sleep(0.25)
        except:
            pass
    if all_concept:
        combined = pd.concat(all_concept, ignore_index=True)
        print(f"Concept daily: {len(combined)} rows, {combined['concept_code'].nunique()} concepts")
        # Save to concept directory
        CONCEPT_DIR = BASE / 'market_data/daily/concept_daily'
        if 'trade_date' in combined.columns:
            combined['date'] = pd.to_datetime(combined['trade_date'], format='%Y%m%d')
            for date_val, group in combined.groupby('date'):
                date_str = date_val.strftime('%Y-%m-%d')
                partition_dir = CONCEPT_DIR / f'date={date_str}'
                partition_dir.mkdir(parents=True, exist_ok=True)
                group.to_parquet(partition_dir / 'data.parquet', index=False)
            print(f"Saved concept data for {combined['date'].nunique()} dates")
except Exception as e:
    print(f"Concept ERROR: {e}")

# 4. Fetch latest macro: social financing, foreign trade
print("\n=== ADDITIONAL MACRO ===")
try:
    df = pro.cn_sf(month='202605')
    if df is not None and len(df) > 0:
        print(f"Social Financing May 2026: {len(df)} rows")
        print(df.tail(3))
except Exception as e:
    print(f"SF ERROR: {e}")

try:
    df = pro.cn_gdp()
    if df is not None:
        print(f"\nGDP latest:")
        print(df.head(3))
except Exception as e:
    print(f"GDP ERROR: {e}")

print("\n===== FETCH COMPLETE =====")
