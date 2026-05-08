import time, duckdb, pandas as pd, numpy as np, sys
from analysis_v2.core.cache import FactorStore
from analysis_v2.core.config import CACHE_DIR

def compute_one_date(con, date, store):
    syms = [r[0] for r in con.execute(f"SELECT DISTINCT symbol FROM all_d WHERE date='{date}'").fetchall()]
    syms_str = ','.join("'"+s+"'" for s in syms)
    start = (pd.Timestamp(date) - pd.Timedelta(days=400)).strftime('%Y-%m-%d')
    df = con.execute(f"SELECT * FROM all_d WHERE symbol IN ({syms_str}) AND date >= '{start}' ORDER BY symbol, date").fetchdf()
    
    for c in ['close','open','high','low','volume','amount','turnover_rate']:
        df[c] = df.groupby('symbol')[c].transform(lambda x: x.ffill())
    df[['volume','amount']] = df[['volume','amount']].fillna(0)
    df[['close','open','high','low','turnover_rate']] = df[['close','open','high','low','turnover_rate']].ffill().bfill()
    
    bv = df['turnover_rate'].fillna(0); sg = df['symbol']; tgt = df.date == date
    out = pd.DataFrame({'symbol': df.loc[tgt,'symbol'].values, 'date': date})
    
    for w in [5,10,20,60,120,240]:
        out[f'vol_{w}'] = bv.groupby(sg).transform(lambda x,ww=w: x.rolling(ww,1).mean()).loc[tgt].values
    out['money_flow_20'] = df.groupby('symbol')['amount'].transform(lambda x: x.rolling(20,1).sum()).loc[tgt].values
    for w in [10,20]:
        out[f'vstd_{w}'] = df.groupby('symbol')['volume'].transform(lambda x,ww=w: x.rolling(ww,2).std()).loc[tgt].values
    for w in [6,12]:
        sft = df.groupby('symbol')['volume'].transform(lambda x,ww=w: x.shift(ww)).replace(0,np.nan)
        out[f'vroc_{w}'] = ((df['volume']-sft)/sft*100).loc[tgt].values
    for w in [5,10,12,26]:
        out[f'vema_{w}'] = bv.groupby(sg).transform(lambda x,ww=w: x.ewm(span=ww,adjust=False).mean()).loc[tgt].values
    v12 = bv.groupby(sg).transform(lambda x: x.ewm(span=12,adjust=False).mean())
    v26 = bv.groupby(sg).transform(lambda x: x.ewm(span=26,adjust=False).mean()).replace(0,np.nan)
    out['vosc'] = ((v12-v26)/v26*100).loc[tgt].values
    for w in [6,20]:
        out[f'tvma_{w}'] = df.groupby('symbol')['amount'].transform(lambda x,ww=w: x.rolling(ww,1).mean()).loc[tgt].values
        out[f'tvstd_{w}'] = df.groupby('symbol')['amount'].transform(lambda x,ww=w: x.rolling(ww,2).std()).loc[tgt].values
    
    def _abr(g):
        ho=(g['high']-g['open']).rolling(26,1).sum()
        ol=(g['open']-g['low']).rolling(26,1).sum().replace(0,np.nan)
        ar=ho/ol*100
        hc=(g['high']-g['close'].shift(1)).clip(lower=0)
        lc=(g['close'].shift(1)-g['low']).clip(lower=0)
        br=hc.rolling(26,1).sum()/lc.rolling(26,1).sum().replace(0,np.nan)*100
        return pd.DataFrame({'_ar':ar,'_br':br,'_arbr':ar-br})
    ab=df.groupby('symbol',group_keys=False).apply(_abr, include_groups=False)
    for c in ['_ar','_br','_arbr']: out[c[1:]]=ab[c].loc[tgt].values
    
    wv = df.groupby('symbol',group_keys=False).apply(lambda g: pd.Series(
        ((g['close']-g['open'])/(g['high']-g['low']).replace(0,np.nan)*g['volume']).rolling(6,1).sum(), name='_wv'), include_groups=False)
    df['_wvad'] = wv
    out['wvad'] = df['_wvad'].loc[tgt].values
    out['mawvad'] = df['_wvad'].groupby(out['symbol']).transform(lambda x: x.rolling(6,1).mean()).values
    
    e12 = df.groupby('symbol')['close'].transform(lambda x: x.ewm(span=12,adjust=False).mean())
    e26 = df.groupby('symbol')['close'].transform(lambda x: x.ewm(span=26,adjust=False).mean())
    di = e12-e26; dea = di.groupby(sg).transform(lambda x: x.ewm(span=9,adjust=False).mean())
    out['macdc'] = ((di-dea)*2/df['close'].replace(0,np.nan)).loc[tgt].values
    
    out['vdiff'] = (out['vema_12']-out['vema_26']).values
    out['vdea'] = (out['vema_12']-out['vema_26']).groupby(out['symbol']).transform(lambda x: x.ewm(span=9,adjust=False).mean()).values
    out['vmacd'] = (out['vdiff']-out['vdea']).values
    
    hl = df['high']-df['low']
    e1 = hl.groupby(sg).transform(lambda x: x.ewm(span=9,adjust=False).mean())
    e2 = e1.groupby(sg).transform(lambda x: x.ewm(span=9,adjust=False).mean()).replace(0,np.nan)
    out['mass'] = ((e1/e2).groupby(sg).transform(lambda x: x.rolling(25,1).sum())).loc[tgt].values
    
    p1 = df.groupby('symbol')['close'].transform(lambda x: x.shift(1)).replace(0,np.nan)
    out['cumulative_range'] = (((df['high']-df['low'])/p1).groupby(sg).transform(lambda x: x.rolling(20,1).mean())).loc[tgt].values
    
    r21 = df.groupby('symbol')['close'].transform(lambda x: x/x.shift(21)-1)
    out['rank_1m'] = (1.0-r21.loc[tgt].groupby(out['symbol']).transform(lambda x: x.rank(pct=True,na_option='bottom'))).values
    
    merged,_ = store.merge_and_write(date, out, meta={'r3':True,'f':len(out.columns)-2},
        force=False, on=['date','symbol'], preserve_old=['date','symbol'])
    return len(out)


if __name__ == '__main__':
    t0 = time.time()
    con = duckdb.connect(':memory:')
    con.execute("CREATE TABLE all_d AS SELECT date, symbol, open, high, low, close, volume, amount, turnover_rate FROM 'data_cache/market_data/daily/stock_daily/**/*.parquet' WHERE date >= '2025-01-01' AND date <= '2026-04-29' AND adjust='qfq'")
    dates = sorted(str(r[0]) for r in con.execute("SELECT DISTINCT date FROM all_d WHERE date >= '2026-01-05' ORDER BY date").fetchall())
    print(f'Dates: {len(dates)}, {time.time()-t0:.0f}s')
    
    store = FactorStore(CACHE_DIR/'factors')
    for i, date in enumerate(dates):
        try:
            n = compute_one_date(con, date, store)
            print(f'[{i+1}/{len(dates)}] {date}: {n} stocks, {time.time()-dt0:.0f}s')
        except Exception as e:
            print(f'[{i+1}/{len(dates)}] {date}: ERROR - {e}')
        sys.stdout.flush()
    
    print(f'Done: {time.time()-t0:.0f}s')
