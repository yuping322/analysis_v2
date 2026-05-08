import time, duckdb, pandas as pd, numpy as np, gc
from analysis_v2.core.cache import FactorStore
from analysis_v2.core.config import CACHE_DIR
from analysis_v2.factor_compute.runner import get_commercial_symbols

t0 = time.time()
con = duckdb.connect()
con.execute("CREATE TABLE daily AS SELECT date::VARCHAR as date, symbol, open, high, low, close, volume, amount, turnover_rate FROM 'data_cache/market_data/daily/stock_daily/**/*.parquet' WHERE date >= '2024-01-01' AND date <= '2026-04-29' AND adjust='qfq'")
com_syms = set(get_commercial_symbols())
print(f'Commercial symbols: {len(com_syms)}')
dates = sorted(set(r[0] for r in con.execute("SELECT date FROM daily WHERE date >= '2026-01-05'").fetchall()))
print(f'Dates: {len(dates)}, {time.time()-t0:.0f}s')

# Load all data into pandas, filter to commercial symbols only
all = con.execute("SELECT * FROM daily ORDER BY symbol, date").fetchdf()
all = all.drop_duplicates(['symbol','date']).reset_index(drop=True)
all = all[all['symbol'].isin(com_syms)].reset_index(drop=True)
print(f'Data (filtered to {len(com_syms)} syms): {len(all):,} rows, {time.time()-t0:.0f}s')
con.close()

for c in ['close','open','high','low','volume','amount','turnover_rate']:
    all[c] = all.groupby('symbol')[c].transform(lambda x: x.ffill())
all[['volume','amount']] = all[['volume','amount']].fillna(0)
all[['close','open','high','low','turnover_rate']] = all[['close','open','high','low','turnover_rate']].ffill().bfill()

bv = all['turnover_rate'].fillna(0); sg = all['symbol']
print(f'Data: {len(all):,} rows, {time.time()-t0:.0f}s')

# Precompute
pt = time.time()
for w in [5,10,20,60,120,240]:
    all[f'_v{w}'] = bv.groupby(sg).transform(lambda x,ww=w: x.rolling(ww,1).mean())
for w in [10,20]:
    all[f'_vs{w}'] = all.groupby('symbol')['volume'].transform(lambda x,ww=w: x.rolling(ww,2).std())
for w in [6,12]:
    sft = all.groupby('symbol')['volume'].transform(lambda x,ww=w: x.shift(ww)).replace(0,np.nan)
    all[f'_vr{w}'] = (all['volume']-sft)/sft*100
for w in [5,10,12,26]:
    all[f'_ve{w}'] = bv.groupby(sg).transform(lambda x,ww=w: x.ewm(span=ww,adjust=False).mean())
v12 = all['_ve12'].copy(); v26 = all['_ve26'].copy().replace(0,np.nan)
all['_vos'] = (v12-v26)/v26*100
for w in [6,20]:
    all[f'_tm{w}'] = all.groupby('symbol')['amount'].transform(lambda x,ww=w: x.rolling(ww,1).mean())
    all[f'_ts{w}'] = all.groupby('symbol')['amount'].transform(lambda x,ww=w: x.rolling(ww,2).std())
all['_mf'] = all.groupby('symbol')['amount'].transform(lambda x: x.rolling(20,1).sum())

def _abr(g):
    ho=(g['high']-g['open']).rolling(26,1).sum()
    ol=(g['open']-g['low']).rolling(26,1).sum().replace(0,np.nan)
    ar=ho/ol*100
    hc=(g['high']-g['close'].shift(1)).clip(lower=0)
    lc=(g['close'].shift(1)-g['low']).clip(lower=0)
    br=hc.rolling(26,1).sum()/lc.rolling(26,1).sum().replace(0,np.nan)*100
    return pd.DataFrame({'_ar':ar,'_br':br,'_abr':ar-br})
rb = all.groupby('symbol',group_keys=False).apply(_abr, include_groups=False)
for c in ['_ar','_br','_abr']: all[c] = rb[c]

def _wv(g):
    cr = (g['close']-g['open'])/(g['high']-g['low']).replace(0,np.nan)
    return pd.Series((cr*g['volume']).rolling(6,1).sum(), name='_wvad')
wv = all.groupby('symbol',group_keys=False).apply(_wv, include_groups=False)
all['_wvad'] = wv

e12 = all.groupby('symbol')['close'].transform(lambda x: x.ewm(span=12,adjust=False).mean())
e26 = all.groupby('symbol')['close'].transform(lambda x: x.ewm(span=26,adjust=False).mean())
di = e12-e26; dea = di.groupby(sg).transform(lambda x: x.ewm(span=9,adjust=False).mean())
all['_macdc'] = (di-dea)*2/all['close'].replace(0,np.nan)

vd = all['_ve12'].copy()-all['_ve26'].copy()
vdea = vd.groupby(sg).transform(lambda x: x.ewm(span=9,adjust=False).mean())
all['_vmacd'] = vd-vdea

hl = all['high']-all['low']
e1 = hl.groupby(sg).transform(lambda x: x.ewm(span=9,adjust=False).mean())
e2 = e1.groupby(sg).transform(lambda x: x.ewm(span=9,adjust=False).mean()).replace(0,np.nan)
all['_mass'] = (e1/e2).groupby(sg).transform(lambda x: x.rolling(25,1).sum())

p1 = all.groupby('symbol')['close'].transform(lambda x: x.shift(1)).replace(0,np.nan)
all['_cr'] = ((all['high']-all['low'])/p1).groupby(sg).transform(lambda x: x.rolling(20,1).mean())

r21 = all.groupby('symbol')['close'].transform(lambda x: x/x.shift(21)-1)
all['_r21'] = r21
print(f'Precompute: {time.time()-pt:.0f}s')

store = FactorStore(CACHE_DIR/'factors')
tgt_idx = all.date.isin(dates)
for i, date in enumerate(dates):
    dt0 = time.time()
    idx = all[all.date==date].index
    out = pd.DataFrame({'symbol': all.loc[idx,'symbol'].values, 'date': date})
    col_map = {'vol_5':'_v5','vol_10':'_v10','vol_20':'_v20','vol_60':'_v60','vol_120':'_v120','vol_240':'_v240',
        'vstd_10':'_vs10','vstd_20':'_vs20','vroc_6':'_vr6','vroc_12':'_vr12',
        'vema_5':'_ve5','vema_10':'_ve10','vema_12':'_ve12','vema_26':'_ve26',
        'vosc':'_vos','tvma_6':'_tm6','tvma_20':'_tm20','tvstd_6':'_ts6','tvstd_20':'_ts20',
        'money_flow_20':'_mf','ar':'_ar','br':'_br','arbr':'_abr',
        'wvad':'_wvad','macdc':'_macdc','vmacd':'_vmacd','mass':'_mass',
        'cumulative_range':'_cr'}
    for c,s in col_map.items(): out[c] = all.loc[idx,s].values
    
    out['mawvad'] = all.loc[idx,'_wvad'].groupby(out['symbol']).transform(lambda x: x.rolling(6,1).mean()).values
    out['vdiff'] = (all.loc[idx,'_ve12'].values-all.loc[idx,'_ve26'].values)
    out['vdea'] = vd.loc[idx].groupby(out['symbol']).transform(lambda x: x.ewm(span=9,adjust=False).mean()).values
    out['vmacd'] = (out['vdiff']-out['vdea']).values
    rt = all.loc[idx,'_r21']
    out['rank_1m'] = (1.0-rt.groupby(out['symbol']).transform(lambda x: x.rank(pct=True,na_option='bottom'))).values
    
    merged,_ = store.merge_and_write(date, out, meta={'fast3':True,'f':len(out.columns)-2},
        force=False, on=['date','symbol'], preserve_old=['date','symbol'])
    # Trim to commercial symbols only (old file may have extra stocks from previous full runs)
    if len(merged) > len(out):
        merged = merged[merged['symbol'].isin(com_syms)].reset_index(drop=True)
        merged.to_parquet(CACHE_DIR/'factors'/date[:4]/date/'factors.parquet', index=False)
    print(f'[{i+1}/{len(dates)}] {date}: {len(merged)} stocks ({len(merged)-len(out):+d}), {time.time()-dt0:.0f}s')

print(f'Done: {time.time()-t0:.0f}s')
