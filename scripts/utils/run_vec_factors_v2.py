"""Vectorized factor compute - rich factor set, doesn't overwrite high-quality existing files"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


import sys, os, time
import numpy as np
import pandas as pd
import duckdb

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(PROJECT_ROOT)
sys.path.insert(0, PROJECT_ROOT)

import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(name)s: %(message)s')
logger = logging.getLogger('vec_v2')

from analysis_v2.core.cache import FactorStore
from analysis_v2.core.config import FACTOR_CACHE_DIR

store = FactorStore(str(FACTOR_CACHE_DIR))

# Only process dates where existing factors have < 50 stocks (i.e. low quality)
existing_dates = set(store.list_dates())
skip_dates = set()
for d in existing_dates:
    meta = store.read_meta(d)
    if meta and meta.get('symbol_count', 0) >= 100:
        skip_dates.add(d)

logger.info(f'Existing high-quality dates to skip: {len(skip_dates)}')

# Load ALL stock daily data at once
logger.info('Loading data...')
t0 = time.time()
con = duckdb.connect()
df = con.execute("""
    SELECT symbol, date::VARCHAR as date, close, open, high, low, volume, amount
    FROM read_parquet('data_cache/market_data/daily/stock_daily/**/data.parquet', union_by_name=true)
    ORDER BY symbol, date
""").fetchdf()
con.close()
logger.info(f'Loaded {len(df)} rows, {df["symbol"].nunique()} stocks, {df["date"].nunique()} days in {time.time()-t0:.1f}s')

# Pivot
t0 = time.time()
close = df.pivot_table(index='date', columns='symbol', values='close')
high = df.pivot_table(index='date', columns='symbol', values='high')
low = df.pivot_table(index='date', columns='symbol', values='low')
open_p = df.pivot_table(index='date', columns='symbol', values='open')
volume = df.pivot_table(index='date', columns='symbol', values='volume')
amount = df.pivot_table(index='date', columns='symbol', values='amount')
logger.info(f'Pivoted {close.shape} in {time.time()-t0:.1f}s')

# Compute all factors
t0 = time.time()
R = {}

for n in [5,10,20,60,120]:
    R[f'ma_{n}'] = close.rolling(n).mean()
for n in [5,12,26]:
    R[f'ema_{n}'] = close.ewm(span=n, adjust=False).mean()

e12=close.ewm(span=12,adjust=False).mean(); e26=close.ewm(span=26,adjust=False).mean()
R['macd_dif']=e12-e26; R['macd_dea']=R['macd_dif'].ewm(span=9,adjust=False).mean(); R['macd_hist']=2*(R['macd_dif']-R['macd_dea'])

for n in [6,14]:
    ch=close.diff(); g=ch.clip(lower=0).rolling(n).mean(); l=(-ch.clip(upper=0)).rolling(n).mean()
    rs=g/l.replace(0,np.nan); R[f'rsi_{n}']=100-(100/(1+rs))

# KDJ (with safe division)
hh=high.rolling(9).max(); ll=low.rolling(9).min()
denom=hh-ll; denom=denom.replace(0,np.nan)
rsv=(close-ll)/denom*100
R['kdj_k']=rsv.ewm(span=3,adjust=False).mean()
R['kdj_d']=R['kdj_k'].ewm(span=3,adjust=False).mean()
R['kdj_j']=3*R['kdj_k']-2*R['kdj_d']

# Bollinger
for n in [20]:
    m=close.rolling(n).mean(); s=close.rolling(n).std()
    R['boll_mid']=m; R['boll_upper']=m+2*s; R['boll_lower']=m-2*s

# ATR
for n in [14]:
    h_minus_l = (high - low).values
    h_minus_c = (high - close.shift()).abs().values
    l_minus_c = (low - close.shift()).abs().values
    tr = pd.DataFrame(np.maximum(np.maximum(h_minus_l, h_minus_c), l_minus_c), index=close.index, columns=close.columns)
    R['atr_14']=tr.rolling(n).mean()

# Volatility
for n in [20,60]:
    R[f'volatility_{n}']=close.pct_change().rolling(n).std()

# Volume indicators
for n in [5,10,20]:
    R[f'vol_ma_{n}']=volume.rolling(n).mean()
    R[f'amount_ma_{n}']=amount.rolling(n).mean()

# ROC
for n in [6,12,20]:
    R[f'roc_{n}']=close.pct_change(n)*100

# BIAS
for n in [5,10,20]:
    R[f'bias_{n}']=(close-close.rolling(n).mean())/close.rolling(n).mean()*100

# Momentum
for n in [10,20]:
    R[f'momentum_{n}']=close - close.shift(n)

logger.info(f'Computed {len(R)} factors in {time.time()-t0:.1f}s')

# Write dates
dates_to_write = [d for d in sorted(close.index.unique()) if d not in skip_dates]
logger.info(f'Dates to write: {len(dates_to_write)} (skipping {len(skip_dates)} high-quality)')

t_write = time.time()
for i, date in enumerate(dates_to_write):
    rows = []
    for sym in close.columns:
        row = {'date': date, 'symbol': sym}
        for name, data in R.items():
            if date in data.index:
                val = data.loc[date, sym]
                if pd.notna(val):
                    row[name] = float(val)
        rows.append(row)
    
    out = pd.DataFrame(rows)
    meta = {
        'symbol_count': len(out),
        'factor_count': len([c for c in out.columns if c not in ('date','symbol')]),
        'method': 'vectorized_v2',
    }
    store.write(date, out, meta)
    
    if (i+1)%20==0:
        logger.info(f'[{i+1}/{len(dates_to_write)}] wrote, {time.time()-t_write:.0f}s elapsed')

logger.info(f'Done! Wrote {len(dates_to_write)} dates, total {time.time()-t_write:.0f}s')
