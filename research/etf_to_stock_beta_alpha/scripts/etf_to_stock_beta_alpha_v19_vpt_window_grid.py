"""v19: VPT window grid optimization — focused test.

Builds on v18, only tests VPT window variations + VPT-aligned Beta.
Data loading copied from v18, but only runs the v19 experiments.
"""

import json, time, warnings
from pathlib import Path
import duckdb, numpy as np, pandas as pd

warnings.filterwarnings("ignore")

START, END = "2020-01-01", "2026-06-30"
COMM = SLIP = 0.0005
STAMP_DUTY = 0.0005
BETA_TOP_N, ALPHA_TOP_N, BROAD_TOP_N = 3, 5, 20
CASH_ETF = "511880.SH"

OUT = Path("data_cache/temp/research/beta_alpha_v19_vpt_window_grid")
OUT.mkdir(parents=True, exist_ok=True)

ETF_CODES: dict[str, str] = {
    "510300.SH": "沪深300", "510050.SH": "上证50", "510500.SH": "中证500",
    "512100.SH": "中证1000", "159915.SZ": "创业板", "512880.SH": "证券",
    "512800.SH": "银行", "512200.SH": "房地产", "512690.SH": "酒",
    "159928.SZ": "消费", "512010.SH": "医药", "512170.SH": "医疗",
    "512760.SH": "芯片", "512480.SH": "半导体", "515700.SH": "新能源车",
    "515030.SH": "新能源车2", "515050.SH": "通信", "159980.SZ": "有色",
    "518880.SH": "黄金", "513100.SH": "纳指", "513500.SH": "标普500",
    "513050.SH": "中概互联网", "513180.SH": "恒生科技",
    "511010.SH": "国债", "511220.SH": "城投债", "511880.SH": "货币",
}
ETF2IND: dict = {
    "512010.SH": "医药生物", "512170.SH": "医药生物",
    "512690.SH": "食品饮料", "512760.SH": "电子", "512480.SH": "电子",
    "512880.SH": "非银金融", "512800.SH": "银行", "512200.SH": "房地产",
    "159928.SZ": ["食品饮料", "商贸零售", "家用电器"],
    "515700.SH": "汽车", "515030.SH": "汽车",
    "515050.SH": "通信", "159980.SZ": "有色金属",
}
BROAD_ETFS = {"510300.SH", "510050.SH", "510500.SH", "512100.SH", "159915.SZ", "588000.SH"}
FIXED_INCOME_ETFS = {"511010.SH", "511220.SH", "511880.SH"}
FOLDS = [("2020-09-01","2021-02-28"),("2021-03-01","2021-08-31"),("2021-09-01","2022-02-28"),
         ("2022-03-01","2022-08-31"),("2022-09-01","2023-02-28"),("2023-03-01","2023-08-31"),
         ("2023-09-01","2024-02-29"),("2024-03-01","2024-08-31"),("2024-09-01","2025-02-28"),
         ("2025-03-01","2025-08-31"),("2025-09-01","2026-02-28"),("2026-03-01","2026-06-30")]

# ── Helpers ──

def compute_roc_momentum(close, w):
    return close.pct_change(w).fillna(0)

def compute_volatility(close, w):
    return np.log(close/close.shift(1)).rolling(w).std().fillna(0)*np.sqrt(250)

def compute_volume_ratio(vol, w):
    return (vol/vol.rolling(w).mean().replace(0,np.nan)).fillna(1.0).clip(0,5)

def compute_trend_r2(close, w):
    n, x_idx = len(close), np.arange(len(close), dtype=float)
    result = close.copy()*np.nan
    for col in close.columns:
        vals, ci = close[col].values, result.columns.get_loc(col)
        for i in range(w, n):
            y = vals[i-w:i]; mask=np.isfinite(y)
            if mask.sum()<5: continue
            yc,xc = y[mask]-y[mask].mean(), x_idx[i-w:i][mask]-x_idx[i-w:i][mask].mean()
            denom = np.sum(xc**2)*np.sum(yc**2)
            if denom<1e-12: continue
            result.iloc[i,ci] = (np.sum(xc*yc)**2)/denom
    return result.fillna(0)

def compute_price_position(close, w):
    h, l = close.rolling(w).max(), close.rolling(w).min()
    return ((close-l)/(h-l).replace(0,np.nan)).fillna(0.5)

def compute_vpt(close, volume, w):
    """Windowed VPT with arbitrary window."""
    pct = close.pct_change().fillna(0)
    v = (pct * volume).rolling(w).sum() / volume.rolling(w).sum().replace(0, np.nan)
    return v.rank(axis=1, pct=True).fillna(0.5)

def compute_metrics(prices, bench=None):
    rets = prices.pct_change().dropna()
    ar = (1+rets.mean())**252-1; av = rets.std()*np.sqrt(252)
    sp = ar/av if av>0 else 0
    dd = (prices.values/np.maximum.accumulate(prices.values)-1).min()
    ir = 0.0
    if bench is not None:
        br = bench.pct_change().dropna(); c = rets.index.intersection(br.index)
        ex = rets.loc[c]-br.loc[c]; ir = ex.mean()/ex.std()*np.sqrt(252) if ex.std()>0 else 0
    return {"ann_ret":ar, "sharpe":sp, "max_dd":dd, "ir":ir}

def run_pure_beta(ec, es, comm=COMM, slip=SLIP, stamp=STAMP_DUTY, top_n=3):
    dates, nav = ec.index.tolist(), pd.Series(1.0, index=ec.index, dtype=float)
    rebal = set(pd.date_range(dates[0],dates[-1],freq="ME").intersection(dates))
    pos, cost = [], comm*2+slip*2+stamp
    for i,t in enumerate(dates):
        if i==0: continue
        y=dates[i-1]
        if pos:
            dr = sum(w*(ec.loc[t,i]/ec.loc[y,i]-1) for i,w in pos if pd.notna(ec.loc[t,i]) and ec.loc[y,i]>0)
            nav.iloc[i]=nav.iloc[i-1]*(1+dr)
        if t not in rebal: continue
        v = es.loc[y].dropna() if y in es.index else es.loc[t].dropna()
        if len(v)==0: pos=[(CASH_ETF,1.0)]; continue
        best = v.sort_values(ascending=False).head(top_n)
        pos = [(c,1.0/len(best)) for c in best.index]; nav.iloc[i]*=(1-cost)
    return nav

def run_beta_alpha(ec, es, sc, ss, ind2, hb, comm=COMM, slip=SLIP, stamp=STAMP_DUTY):
    dates, nav = ec.index.tolist(), pd.Series(1.0, index=ec.index, dtype=float)
    rebal = set(pd.date_range(dates[0],dates[-1],freq="ME").intersection(dates))
    pos, cp_stk, cp_etf = [], comm*2+slip*2+stamp, comm*2+slip*2
    for i,t in enumerate(dates):
        if i==0: continue
        y=dates[i-1]
        if pos:
            dr=0.0
            for it,w in pos:
                if it in ec.columns: p_t,p_y=ec.loc[t,it],ec.loc[y,it]
                else: p_t,p_y=sc.loc[t,it] if t in sc.index else np.nan, sc.loc[y,it] if y in sc.index else np.nan
                if pd.notna(p_t) and pd.notna(p_y) and p_y>0: dr+=w*(p_t/p_y-1)
            nav.iloc[i]=nav.iloc[i-1]*(1+dr)
        if t not in rebal: continue
        v=es.loc[y].dropna() if y in es.index else es.loc[t].dropna()
        if len(v)==0: pos=[(CASH_ETF,1.0)]; continue
        top3=v.sort_values(ascending=False).head(3).index.tolist()
        ys=str(y)[:10]; sd=sorted(d for d in hb if d<=ys); pm=hb.get(sd[-1],set()) if sd else set()
        sel=[]
        for e in top3:
            if e in BROAD_ETFS:
                at=ss.loc[y].dropna().sort_values(ascending=False) if y in ss.index else ss.loc[t].dropna().sort_values(ascending=False)
                for s in at.index:
                    if s not in sel and s in sc.columns and s in pm: sel.append(s)
                    if len(sel)>=20: break
            elif e in ETF2IND:
                ind_s=ETF2IND[e]; iss=[]
                if isinstance(ind_s,list): [iss.extend(ind2.get(i,[])) for i in ind_s]
                else: iss=ind2.get(ind_s,[])
                iss=[s for s in iss if s in pm and s in sc.columns]
                ia=ss.loc[y,[s for s in iss if s in ss.columns]].dropna() if y in ss.index else ss.loc[t,[s for s in iss if s in ss.columns]].dropna()
                top_is=ia.sort_values(ascending=False).head(5).index.tolist()
                for s in top_is:
                    if s not in sel and s in sc.columns: sel.append(s)
            elif e in FIXED_INCOME_ETFS: continue
            elif e not in sel: sel.append(e)
        if not sel:
            at=ss.loc[y].dropna().sort_values(ascending=False) if y in ss.index else ss.loc[t].dropna().sort_values(ascending=False)
            for s in at.index[:20]:
                if s in sc.columns and s in pm: sel.append(s)
            if not sel: pos=[(CASH_ETF,1.0)]; continue
        sc_cnt=len([s for s in sel if s in sc.columns]); ef_cnt=len([s for s in sel if s in ec.columns])
        pos=[(s,1.0/max(sc_cnt,1)) if s in sc.columns else (s,1.0/max(ef_cnt,1)) for s in sel]
        n=max(len(sel),1); avg=(sc_cnt*cp_stk+ef_cnt*cp_etf)/n; nav.iloc[i]*=(1-min(avg,0.02))
    return nav


t0 = time.time()
C = duckdb.connect()

print("="*70, flush=True)
print("Phase 1: Loading Data")
print("="*70, flush=True)

ec_str = ", ".join(repr(c) for c in ETF_CODES)
etf_close = C.execute(f"""SELECT UPPER(etf_code)s,date::DATE d,close FROM read_parquet('data_cache/market_data/daily/etf_hist/**/*.parquet',union_by_name=True) WHERE UPPER(etf_code)IN({ec_str}) AND date>='{START}' AND date<='{END}'""").fetchdf()
etf_close = etf_close.drop_duplicates(["d","s"]).pivot(index="d",columns="s",values="close").sort_index().astype(float)
print(f"  ETF close: {etf_close.shape} [{time.time()-t0:.0f}s]")

etf_volume = C.execute(f"""SELECT UPPER(etf_code)s,date::DATE d,volume FROM read_parquet('data_cache/market_data/daily/etf_hist/**/*.parquet',union_by_name=True) WHERE UPPER(etf_code)IN({ec_str}) AND date>='{START}' AND date<='{END}'""").fetchdf()
etf_volume = etf_volume.drop_duplicates(["d","s"]).pivot(index="d",columns="s",values="volume").sort_index().astype(float)
print(f"  ETF volume: {etf_volume.shape} [{time.time()-t0:.0f}s]")

idf = C.execute("""SELECT DISTINCT UPPER(symbol)s,industry_l1 FROM read_parquet('data_cache/market_data/meta/industry/**/*.parquet',union_by_name=True)""").fetchdf()
ind2 = {}
for _,r in idf.iterrows(): ind2.setdefault(str(r["industry_l1"]),[]).append(str(r["s"]))
print(f"  Industries: {len(ind2)} [{time.time()-t0:.0f}s]")

hsn = C.execute("""SELECT date,UPPER(symbol)s FROM read_parquet('data_cache/market_data/snapshot/index_components/**/*.parquet',union_by_name=True) WHERE index_code='000300.SH' AND date>='2019-01-01'""").fetchdf()
hb = {}
for _,r in hsn.iterrows(): hb.setdefault(str(r["date"])[:10],set()).add(str(r["s"]))
print(f"  PIT: {len(hb)} dates [{time.time()-t0:.0f}s]")

latest_snap = max(hb.keys()); hs300_all = sorted(hb[latest_snap])
scl_list = []; ss = list(hs300_all)
for i in range(0,len(ss),50):
    cs=",".join(repr(s) for s in ss[i:i+50])
    scl_list.append(C.execute(f"""SELECT UPPER(symbol)s,date::DATE d,close FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet',union_by_name=True) WHERE UPPER(symbol)IN({cs}) AND date>='{START}' AND date<='{END}' AND adjust='none'""").fetchdf())
dfc=pd.concat(scl_list,ignore_index=True)
stock_close=dfc.drop_duplicates(["d","s"]).pivot(index="d",columns="s",values="close").sort_index().astype(float)
gs=[s for s in stock_close.columns if stock_close[s].notna().sum()>=250]
stock_close=stock_close[gs]
print(f"  Stock close: {stock_close.shape} [{time.time()-t0:.0f}s]")

svl_list=[]
for i in range(0,len(stock_close.columns),50):
    cs=",".join(repr(c) for c in list(stock_close.columns)[i:i+50])
    svl_list.append(C.execute(f"""SELECT UPPER(symbol)s,date::DATE d,volume FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet',union_by_name=True) WHERE UPPER(symbol)IN({cs}) AND date>='{START}' AND date<='{END}' AND adjust='none'""").fetchdf())
dfv=pd.concat(svl_list,ignore_index=True)
stock_volume=dfv.drop_duplicates(["d","s"]).pivot(index="d",columns="s",values="volume").sort_index().astype(float)
stock_volume=stock_volume.reindex(columns=stock_close.columns).fillna(0)
print(f"  Stock volume: {stock_volume.shape} [{time.time()-t0:.0f}s]")

shl_list,sll_list=[],[]
for i in range(0,len(stock_close.columns),50):
    cs=",".join(repr(c) for c in list(stock_close.columns)[i:i+50])
    cd=C.execute(f"""SELECT UPPER(symbol)s,date::DATE d,high,low FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet',union_by_name=True) WHERE UPPER(symbol)IN({cs}) AND date>='{START}' AND date<='{END}' AND adjust='none'""").fetchdf()
    if len(cd)>0:
        shl_list.append(cd[["d","s","high"]].drop_duplicates(["d","s"]).pivot(index="d",columns="s",values="high").sort_index().astype(float))
        sll_list.append(cd[["d","s","low"]].drop_duplicates(["d","s"]).pivot(index="d",columns="s",values="low").sort_index().astype(float))
stock_high=pd.concat(shl_list,axis=1).reindex(columns=stock_close.columns).ffill().bfill()
stock_low=pd.concat(sll_list,axis=1).reindex(columns=stock_close.columns).ffill().bfill()
print(f"  Stock high/low: {stock_high.shape} [{time.time()-t0:.0f}s]")

stock_close=stock_close.reindex(etf_close.index).ffill()
stock_volume=stock_volume.reindex(etf_close.index).ffill().fillna(0)
stock_high=stock_high.reindex(stock_close.index).ffill().ffill().bfill()
stock_low=stock_low.reindex(stock_close.index).ffill().ffill().bfill()
bench=etf_close["510300.SH"]/etf_close["510300.SH"].iloc[0]
print(f"  Done [{time.time()-t0:.0f}s]")

# ── Beta scan (standard) ──
BETA_COMBOS = [(1,0,0,0),(0,1,0,0),(0,0,1,0),(0,0,0,1),(.7,.3,0,0),(.6,0,.4,0),(.6,0,0,.4),(0,.5,.5,0),(0,.5,0,.5),(0,0,.5,.5),
               (.5,.3,.2,0),(.5,.3,0,.2),(.5,0,.3,.2),(0,.4,.3,.3),(.3,.25,.2,.25),(.35,.15,.35,.15),(.4,.3,.1,.2),(.25,.25,.25,.25),
               (.2,.4,.2,.2),(.5,.2,.2,.1),(.33,.33,0,.34),(.33,0,.33,.34)]
BETA_LABELS=["mom","vol","volm","trnd"]
BETA_FACTORS=["momentum","vol","volume","trend"]

print("\n"+"="*70, flush=True)
print("Beta Scan")
print("="*70, flush=True)

bm_m = sum([compute_roc_momentum(etf_close,w) for w in [10,20,60]])/3
bm_r = bm_m.rank(axis=1,pct=True).fillna(0.5)
bv20,bv60 = compute_volatility(etf_close,20),compute_volatility(etf_close,60)
bv_r = (bv20.rank(axis=1,pct=True,ascending=False)+bv60.rank(axis=1,pct=True,ascending=False))/2; bv_r=bv_r.fillna(0.5)
bvr = compute_volume_ratio(etf_volume,20).rank(axis=1,pct=True).fillna(0.5)
br2 = compute_trend_r2(etf_close,20).rank(axis=1,pct=True).fillna(0.5)
bc = {"momentum":bm_r,"vol":bv_r,"volume":bvr,"trend":br2}

br_all=[]
for i,ws in enumerate(BETA_COMBOS):
    cs=sum(w*bc[f] for w,f in zip(ws,BETA_FACTORS)).reindex(etf_close.index).ffill()
    n=run_pure_beta(etf_close,cs); m=compute_metrics(n,bench)
    br_all.append({"name":" ".join(f"{l}={w:.2f}" for l,w in zip(BETA_LABELS,ws) if w>0.01),"weights":ws,**m})
bf=pd.DataFrame(br_all).sort_values("sharpe",ascending=False)
bb=bf.iloc[0]
print(f"  Best Beta: {bb['name']} Sharpe={bb['sharpe']:.3f}")

bbc=sum(w*bc[f] for w,f in zip(bb["weights"],BETA_FACTORS)).reindex(etf_close.index).ffill()


# ── VPT window grid experiment ──
print("\n"+"="*70, flush=True)
print("VPT Window Grid (Full Period)")
print("="*70, flush=True)

VPT_WINDOWS = [5, 10, 15, 20, 25, 30, 40, 60]

# Compute all VPT windows
vpt_factors = {}
for w in VPT_WINDOWS:
    vpt_factors[w] = compute_vpt(stock_close, stock_volume, w)

# Test each pure VPT window
vpt_results = []
for w in VPT_WINDOWS:
    nav = run_beta_alpha(etf_close, bbc, stock_close, vpt_factors[w], ind2, hb)
    m = compute_metrics(nav, bench)
    vpt_results.append({"window": w, **m})

vpt_df = pd.DataFrame(vpt_results).sort_values("sharpe", ascending=False)
vpt_df.to_csv(OUT / "vpt_window_grid.csv", index=False)

print(f"\n  {'Window':>6} {'AnnRet':>8} {'Sharpe':>8} {'MaxDD':>8}")
print(f"  {'-'*6} {'-'*8} {'-'*8} {'-'*8}")
for _, r in vpt_df.iterrows():
    print(f"  {int(r['window']):>6d} {r['ann_ret']:>7.2%} {r['sharpe']:>7.2f} {r['max_dd']:>7.2%}")

# Dual-window VPT combos
print("\n  --- Dual-window VPT combos ---", flush=True)
DUAL_COMBOS = [(10,15),(10,20),(15,20),(15,25),(20,25),(10,25),(5,20)]
dual_results = []
for w1, w2 in DUAL_COMBOS:
    dual = ((vpt_factors[w1] + vpt_factors[w2]) / 2.0).rank(axis=1, pct=True).fillna(0.5)
    nav = run_beta_alpha(etf_close, bbc, stock_close, dual, ind2, hb)
    m = compute_metrics(nav, bench)
    dual_results.append({"windows": f"{w1}+{w2}", **m})

dual_df = pd.DataFrame(dual_results).sort_values("sharpe", ascending=False)
dual_df.to_csv(OUT / "vpt_dual_window.csv", index=False)

print(f"  {'Win':>8} {'AnnRet':>8} {'Sharpe':>8} {'MaxDD':>8}")
print(f"  {'-'*8} {'-'*8} {'-'*8} {'-'*8}")
for _, r in dual_df.iterrows():
    print(f"  {r['windows']:>8} {r['ann_ret']:>7.2%} {r['sharpe']:>7.2f} {r['max_dd']:>7.2%}")

# Walkforward: top 3 single VPT + top 2 dual VPT
print("\n"+"="*70, flush=True)
print("Walkforward: Best VPT Windows")
print("="*70, flush=True)

# Select top configs for walkforward
wf_configs = []

# Top 3 pure VPT
for rank in range(min(3, len(vpt_df))):
    r = vpt_df.iloc[rank]
    cfg_label = f"vpt{int(r['window']):02d}d_pure"
    wf_configs.append((cfg_label, bbc, vpt_factors[r["window"]], "ba"))

# Top 2 dual
for rank in range(min(2, len(dual_df))):
    r = dual_df.iloc[rank]
    ws = tuple(int(x) for x in r["windows"].split("+"))
    dual = ((vpt_factors[ws[0]] + vpt_factors[ws[1]]) / 2.0).rank(axis=1, pct=True).fillna(0.5)
    wf_configs.append((f"vpt{r['windows']}_dual", bbc, dual, "ba"))

# VPT-aligned Beta: use VPT20 for ETF selection
print("\n  --- VPT-aligned Beta: VPT20 on ETFs ---", flush=True)
# Compute VPT20 on ETFs
etf_vpt20 = compute_vpt(etf_close, etf_volume, 20)

# Run Beta with VPT20 instead of vol+trnd
nav_vpt_beta = run_pure_beta(etf_close, etf_vpt20)
m_vpt_beta = compute_metrics(nav_vpt_beta, bench)
print(f"    VPT20 Beta: Sharpe={m_vpt_beta['sharpe']:.3f} AnnRet={m_vpt_beta['ann_ret']:.2%} MaxDD={m_vpt_beta['max_dd']:.2%}")
print(f"    vol+trnd Beta: Sharpe={bb['sharpe']:.3f} AnnRet={bb['ann_ret']:.2%} MaxDD={bb['max_dd']:.2%}")

# Beta+Alpha with VPT20 beta scoring
print("  --- VPT20 Beta + VPT20 Alpha ---", flush=True)
vpt_beta_comp = etf_vpt20.reindex(etf_close.index).ffill()
nav_vpt20_ba = run_beta_alpha(etf_close, vpt_beta_comp, stock_close, vpt_factors[20], ind2, hb)
m_vpt20_ba = compute_metrics(nav_vpt20_ba, bench)
print(f"    VPT20 Beta+VPT20 Alpha: Sharpe={m_vpt20_ba['sharpe']:.3f} AnnRet={m_vpt20_ba['ann_ret']:.2%} MaxDD={m_vpt20_ba['max_dd']:.2%}")
vpt20_sharpe = [x['sharpe'] for x in vpt_results if x['window']==20][0]; print(f"    Standard Beta+VPT20 Alpha: Sharpe={vpt20_sharpe:.3f}")

# Also test VPT15 Beta (if 15d is better)
best_vpt_win = int(vpt_df.iloc[0]["window"])
etf_vpt_best = compute_vpt(etf_close, etf_volume, best_vpt_win)
nav_vpt_best_beta = run_pure_beta(etf_close, etf_vpt_best)
m_vpt_best_beta = compute_metrics(nav_vpt_best_beta, bench)
print(f"    VPT{best_vpt_win:02d}d Beta: Sharpe={m_vpt_best_beta['sharpe']:.3f} AnnRet={m_vpt_best_beta['ann_ret']:.2%} MaxDD={m_vpt_best_beta['max_dd']:.2%}")

wf_configs.append(("vpt_beta_standard", bbc, vpt_factors[20], "ba"))
wf_configs.append(("vpt_beta_vpt20", vpt_beta_comp, vpt_factors[20], "ba"))
wf_configs.append(("beta_vol_trnd", bbc, None, "beta"))
wf_configs.append(("beta_vpt20", etf_vpt20, None, "beta_vpt"))
wf_configs.append(("HS300_bench", None, None, "bench"))


for cost_label, stamp in [("wstamp", STAMP_DUTY)]:
    print(f"\n  === Cost: {cost_label} (stamp={stamp:.1%}) ===", flush=True)
    wf_data = {}
    for cl, etf_sc, ss_val, st in wf_configs:
        if st == "bench":
            wf_data[cl] = {"agg": compute_metrics(bench), "folds": []}
            continue
        oos_r, fold_r = [], []
        for fi,(fs,fe) in enumerate(FOLDS):
            if st == "beta":
                ln = run_pure_beta(etf_close.loc[fs:fe], etf_sc.loc[fs:fe], stamp=stamp)
            elif st == "beta_vpt":
                ln = run_pure_beta(etf_close.loc[fs:fe], etf_vpt20.loc[fs:fe], stamp=stamp)
            else:
                sc_f = stock_close.loc[fs:fe]; ss_f = ss_val.loc[fs:fe]
                for d in list(sc_f.index):
                    ys=str(d)[:10]; sd=sorted(x for x in hb if x<=ys); pm=hb.get(sd[-1],set()) if sd else set()
                    kp=[s for s in sc_f.columns if s in pm]
                    if len(kp)<50: sc_f=sc_f[kp] if kp else sc_f; ss_f=ss_f[kp] if kp else ss_f
                fd=C.execute("""SELECT DISTINCT UPPER(symbol)s,industry_l1 FROM read_parquet('data_cache/market_data/meta/industry/**/*.parquet',union_by_name=True)""").fetchdf()
                fi2={}
                for _,r in fd.iterrows():
                    s=str(r["s"]).upper(); i=str(r["industry_l1"])
                    if s in stock_close.columns: fi2.setdefault(i,[]).append(s)
                ln=run_beta_alpha(etf_close.loc[fs:fe], etf_sc.loc[fs:fe], sc_f, ss_f, fi2, hb, stamp=stamp)
            bf=bench.loc[fs:fe]
            if len(ln)>1:
                m=compute_metrics(ln, bf); fold_r.append({"fold":fi+1,"period":f"{fs}->{fe}","sharpe":m["sharpe"],"ann_ret":m["ann_ret"],"max_dd":m["max_dd"]})
                dr=ln.pct_change().dropna()
                oos_r.append(pd.DataFrame({"date":dr.index,"ret":dr.values,"strategy":cl}))
        if oos_r:
            oc=pd.concat(oos_r).sort_values("date"); on=(1+oc["ret"]).cumprod(); on.index=oc["date"]
            wf_data[cl]={"agg":compute_metrics(on, bench), "folds":fold_r}

    print(f"\n    Walk-Forward OOS:")
    print(f"    {'Config':<30} {'AnnRet':>8} {'Sharpe':>8} {'MaxDD':>8}")
    print(f"    {'-'*30} {'-'*8} {'-'*8} {'-'*8}")
    for cl,wd in sorted(wf_data.items(), key=lambda x:x[1]["agg"]["sharpe"], reverse=True):
        m=wd["agg"]; print(f"    {cl:<30} {m['ann_ret']:>7.2%} {m['sharpe']:>7.2f} {m['max_dd']:>7.2%}")
    if "HS300_bench" in wf_data:
        bm=wf_data["HS300_bench"]["agg"]; print(f"    {'HS300_bench':<30} {bm['ann_ret']:>7.2%} {bm['sharpe']:>7.2f} {bm['max_dd']:>7.2%}")
    
    wf_out={}
    for cl,wd in wf_data.items(): wf_out[cl]={"oos_aggregated":wd["agg"],"folds":wd.get("folds",[])}
    with open(OUT/f"result_{cost_label}.json","w") as f: json.dump(wf_out,f,indent=2,ensure_ascii=False)

C.close()

print("\n"+"="*70, flush=True)
print("SUMMARY")
print("="*70, flush=True)
print(f"\n  Best Pure Beta: {bb['name']} Sharpe={bb['sharpe']:.3f}")
print(f"\n  VPT Window Grid (Full Period):")
for _, r in vpt_df.iterrows():
    print(f"    VPT({r['window']:>2d}d): Sharpe={r['sharpe']:.3f} AnnRet={r['ann_ret']:.2%} MaxDD={r['max_dd']:.2%}")
print(f"\n  Dual VPT Top:")
for _, r in dual_df.head(3).iterrows():
    print(f"    {r['windows']}: Sharpe={r['sharpe']:.3f} AnnRet={r['ann_ret']:.2%} MaxDD={r['max_dd']:.2%}")
print(f"\n  VPT-aligned Beta:")
print(f"    VPT20 Beta (pure): Sharpe={m_vpt_beta['sharpe']:.3f} AnnRet={m_vpt_beta['ann_ret']:.2%} MaxDD={m_vpt_beta['max_dd']:.2%}")
print(f"    VPT{best_vpt_win:02d}d Beta (pure): Sharpe={m_vpt_best_beta['sharpe']:.3f}")
print(f"\n  Beta+Alpha with VPT20 Beta:")
print(f"    VPT20 Beta+VPT20 Alpha: Sharpe={m_vpt20_ba['sharpe']:.3f} AnnRet={m_vpt20_ba['ann_ret']:.2%} MaxDD={m_vpt20_ba['max_dd']:.2%}")
print(f"\n  Walkforward:")
try:
    with open(OUT/"result_wstamp.json") as f: wr=json.load(f)
    for c,d in sorted(wr.items(),key=lambda x:x[1]["oos_aggregated"]["sharpe"],reverse=True):
        m=d["oos_aggregated"]; print(f"    {c:<30} Sharpe={m['sharpe']:.3f} AnnRet={m['ann_ret']:.2%} MaxDD={m['max_dd']:.2%}")
except: print("    (not saved)")
print(f"\n  Time: {time.time()-t0:.0f}s", flush=True)
print(f"  Output: {OUT}/", flush=True)

