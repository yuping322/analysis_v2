#!/usr/bin/env python3
"""v3 Fixed: ETF → Stock Beta+Alpha — 幸存者偏差修复版。

修复:
  1. 幸存者偏差 — 流通市值滚动重建 HS300 成分股
  2. 纯 Beta 对照 — 同时跑 ETF-only 验证个股 alpha 价值
  3. 成本真实化 — 股票滑点 0.1%+佣金 0.05%+印花税 0.05%
"""
from __future__ import annotations

import json, time, warnings, glob
from pathlib import Path
import duckdb, numpy as np, pandas as pd
warnings.filterwarnings("ignore")

START, END = "2020-01-01", "2026-06-30"
IS_END = "2024-12-31"
COMM, SLIP_S, SLIP_E = 0.0005, 0.001, 0.0003
STAMP = 0.0005
BN, AN, BRD = 3, 5, 20
CASH_P = 0.3; WIN = 20; VPW = 0.3; MIN_I = 3; FREQ = "ME"
CASH_C = "511880.SH"
OUT = Path("output/etf_to_stock_beta_alpha_fixed_v3")

EC = {"510300.SH":"沪深300","510050.SH":"上证50","510500.SH":"中证500",
      "512100.SH":"中证1000","159915.SZ":"创业板","588000.SH":"科创50",
      "512880.SH":"证券","512800.SH":"银行","512200.SH":"房地产",
      "512690.SH":"酒","159928.SZ":"消费","512010.SH":"医药","512170.SH":"医疗",
      "512760.SH":"芯片","512480.SH":"半导体","515700.SH":"新能源车",
      "515030.SH":"新能源车2","515050.SH":"通信","159980.SZ":"有色",
      "518880.SH":"黄金","513100.SH":"纳指","513500.SH":"标普500",
      "513050.SH":"中概互联网","513180.SH":"恒生科技",
      "511010.SH":"国债","511220.SH":"城投债","511880.SH":"货币"}

EM = {"512010.SH":"医药生物","512170.SH":"医药生物","512690.SH":"食品饮料",
      "512760.SH":"电子","512480.SH":"电子","512880.SH":"非银金融","512800.SH":"银行",
      "512200.SH":"房地产","515700.SH":"汽车","515030.SH":"汽车","515050.SH":"通信",
      "159980.SZ":"有色金属",
      "159928.SZ":["食品饮料","商贸零售","家用电器"],
      "510300.SH":"__b__","510050.SH":"__b__","510500.SH":"__b__",
      "512100.SH":"__b__","159915.SZ":"__b__","588000.SH":"__b__",
      "513100.SH":"__e__","513500.SH":"__e__","513050.SH":"__e__","513180.SH":"__e__",
      "518880.SH":"__e__","511010.SH":"__c__","511220.SH":"__c__","511880.SH":"__c__"}

def rm(arr):
    if len(arr)<5 or np.any(~np.isfinite(np.log(arr))): return np.nan
    y=np.log(arr); x=np.arange(len(y))
    s,_=np.polyfit(x,y,1); p=s*x+_
    r2=1-np.sum((y-p)**2)/max(np.sum((y-np.mean(y))**2),1e-10)
    return (np.exp(s*250)-1)*r2

def cs(close, w=20):
    m=close.rolling(w).apply(rm,raw=False)
    m=m.rank(axis=1,pct=True).fillna(0)
    v=np.log(close/close.shift(1)).rolling(w).std()*np.sqrt(250)
    v=v.rank(axis=1,pct=True).fillna(0)
    return (1-VPW)*m+VPW*v

def met(nav, bench=None):
    if len(nav)<5: return {"ar":0,"sp":0,"mdd":0}
    r=nav.pct_change().dropna()
    if len(r)<2: return {"ar":0,"sp":0,"mdd":0}
    ar=(nav.iloc[-1]/nav.iloc[0])**(250/len(r))-1
    av=r.std()*np.sqrt(250); sp=ar/av if av>0 else 0
    c=(1+r).cumprod(); dd=(c-c.cummax())/c.cummax(); mdd=dd.min()
    cl=ar/abs(mdd) if mdd<0 else float("inf")
    mw=float(((1+r).resample("ME").prod()-1>0).mean())
    m={"ar":round(ar,4),"sp":round(sp,4),"mdd":round(mdd,4),"cl":round(cl,4),"av":round(av,4),"mw":round(mw,4)}
    if bench is not None:
        br=bench.pct_change().dropna()
        ix=r.index.intersection(br.index)
        ex=r.loc[ix]-br.loc[ix]
        ir=(ex.mean()*250)/(ex.std()*np.sqrt(250)) if ex.std()>0 else 0
        ba=(bench.iloc[-1]/bench.iloc[0])**(250/len(r))-1
        m["ir"]=round(ir,4); m["ba"]=round(ba,4)
    yret={}
    for y in sorted(nav.index.year.unique()):
        yn=nav[nav.index.year==y]
        if len(yn): yret[str(y)]=round(float(yn.iloc[-1]/yn.iloc[0]-1),4)
    m["yr"]=yret
    return m

def build_hs300_pit(con):
    """Point-in-time HS300 from index_components snapshots. Uses filesystem partition listing."""
    from pathlib import Path
    import pyarrow.parquet as pq
    
    base = Path("data_cache/market_data/snapshot/index_components")
    if not base.exists():
        print("  ERROR: index_components dir not found!"); return {}
    
    # List all partitions (include pre-2020 for Jan 2020 rebalance fallback)
    all_parts = sorted(d.name.replace("date=", "") for d in base.iterdir() if d.name.startswith("date="))
    if not all_parts:
        print("  ERROR: No HS300 snapshots!"); return {}
    
    # Only keep partitions >= 2019-12 (we need Dec 2019 for Jan 2020 rebalance)
    partitions = [p for p in all_parts if p >= "2019-06-01"]
    print(f"  Partitions: {len(partitions)} ({partitions[0]} ~ {partitions[-1]})")
    
    proxy = {}
    for me in pd.date_range("2020-01-31", "2026-06-30", freq="ME"):
        me_str = me.strftime("%Y-%m-%d")
        # Find most recent partition <= me_str
        best = None
        for p in partitions:
            if p <= me_str:
                best = p
            else:
                break
        if not best:
            continue
        pf = base / f"date={best}" / "data.parquet"
        if not pf.exists():
            continue
        table = pq.read_table(str(pf))
        df = table.to_pandas()
        hs = df[df['index_code'] == '000300.SH']['symbol'].str.upper().tolist()
        if hs:
            proxy[me_str] = sorted(hs)
    
    print(f"  HS300 PIT: {len(proxy)} snapshots ({min(proxy.keys())} ~ {max(proxy.keys())})")
    for k in sorted(proxy)[:2]: print(f"    {k}: {len(proxy[k])} stocks")
    if len(proxy) > 4: print(f"    ...")
    for k in sorted(proxy)[-2:]: print(f"    {k}: {len(proxy[k])} stocks")
    return proxy

def h300(proxy, date):
    for eff in sorted(proxy.keys(),reverse=True):
        if date>=pd.Timestamp(eff): return proxy[eff]
    return list(proxy.values())[0]

def bt(etf_c, st_c, i2s, hs_p, name, use_a=True):
    t0=time.time(); print(f"\n  [{name}] ...")
    es=cs(etf_c)
    # 只对有行业映射的股票算分（~300 只），其余用 ETF fallback
    ss=cs(st_c) if use_a and len(st_c.columns)>0 else None
    if use_a and ss is not None:
        hist=st_c.apply(lambda c: c.notna().cumsum())
        act=hist.ge(250)
        act_a=act.reindex(etf_c.index,method="ffill").fillna(False)
    b=etf_c["510300.SH"]/etf_c["510300.SH"].iloc[0]
    dates=etf_c.index.tolist()
    nav=pd.Series(1.0,index=dates)
    rd=set(pd.date_range(dates[0],dates[-1],freq=FREQ).intersection(dates))
    pos=[]; ec=set(etf_c.columns); sc=set(st_c.columns) if use_a else set()

    for i,t in enumerate(dates):
        if i==0: continue
        y=dates[i-1]
        if pos:
            dr=0.0
            for it,w in pos:
                if it in ec:
                    if t in etf_c.index and y in etf_c.index:
                        vt,vy=etf_c.loc[t,it],etf_c.loc[y,it]
                        if pd.notna(vt) and pd.notna(vy) and vy>0: dr+=w*(vt/vy-1)
                elif it in sc:
                    if t in st_c.index and y in st_c.index:
                        vt,vy=st_c.loc[t,it],st_c.loc[y,it]
                        if pd.notna(vt) and pd.notna(vy) and vy>0: dr+=w*(vt/vy-1)
            nav.iloc[i]=nav.iloc[i-1]*(1+dr)
        else: nav.iloc[i]=nav.iloc[i-1]
        if t not in rd: continue

        cur=h300(hs_p, t); hs=set(cur)
        st=es.loc[y]; ss_=st.dropna().sort_values(ascending=False)
        if len(ss_)==0: continue
        if ss_.iloc[0]<=ss_.quantile(CASH_P):
            pos=[(CASH_C,1.0)]
            nav.iloc[i]*=max(0.85,1-(COMM*2+SLIP_E*2))
            continue

        top=ss_.head(BN).index.tolist()
        ew=1.0/len(top)
        np_=[]
        for e in top:
            m=EM.get(e,"__e__")
            if isinstance(m,list):
                for ind in m:
                    si=[s for s in i2s.get(ind,[]) if s in hs and s in sc and (not use_a or use_a and s in act_a.columns and act_a.loc[y,s])]
                    if len(si)<MIN_I: continue
                    if not use_a: np_.append((e,ew/len(m))); break
                    sc_=sorted([(s,ss.loc[y,s]) for s in si],key=lambda x:x[1] if pd.notna(x[1]) else -1e9,reverse=True)
                    iw=ew/len(m); sw_=iw/len(sc_[:AN])
                    for s,_ in sc_[:AN]: np_.append((s,sw_))
            elif m=="__b__":
                ca=[s for s in cur if s in sc and (not use_a or use_a and s in act_a.columns and act_a.loc[y,s])]
                if not ca: np_.append((e,ew)); continue
                if not use_a: np_.append((e,ew)); continue
                sc_=sorted([(s,ss.loc[y,s]) for s in ca],key=lambda x:x[1] if pd.notna(x[1]) else -1e9,reverse=True)
                sw_=ew/len(sc_[:BRD])
                for s,_ in sc_[:BRD]: np_.append((s,sw_))
            elif m in ("__e__","__c__"): np_.append((e,ew))
            else:
                si=[s for s in i2s.get(m,[]) if s in hs and s in sc and (not use_a or use_a and s in act_a.columns and act_a.loc[y,s])]
                if len(si)<MIN_I or not use_a: np_.append((e,ew)); continue
                sc_=sorted([(s,ss.loc[y,s]) for s in si],key=lambda x:x[1] if pd.notna(x[1]) else -1e9,reverse=True)
                sw_=ew/len(sc_[:AN])
                for s,_ in sc_[:AN]: np_.append((s,sw_))
        if not np_:
            np_=[(e,1.0/len(top)) for e in top] if top else [(CASH_C,1.0)]
        has_ss=any(it in sc for it,_ in np_)
        sl=SLIP_S if use_a else SLIP_E
        c=COMM*2+sl*2+(STAMP if has_ss else 0)
        nav.iloc[i]*=max(0.80,1-c)
        pos=np_
        if (i+1)%500==0: print(f"    {i+1}/{len(dates)} [{time.time()-t0:.0f}s]")
    print(f"    Done [{time.time()-t0:.1f}s]")
    fu=met(nav,b)
    im=nav.index<=pd.Timestamp(IS_END); om=~im
    return {"f":fu,"is":met(nav[im],b[im] if b[im].sum()>0 else None),
            "oos":met(nav[om],b[om] if b[om].sum()>0 else None),"nav":nav,"b":b}

def pr(r, n):
    print(f"\n{'='*60}\n  {n}\n{'='*60}")
    for p,l in [("f","Full"),("is","IS 2020-2024"),("oos","OOS 2025-2026")]:
        m=r[p]; ex=f" IR={m['ir']:.2f}" if "ir" in m else ""
        print(f"  [{l}] AR={m['ar']:.2%} SP={m['sp']:.2f} MDD={m['mdd']:.2%} Cal={m['cl']:.2f}{ex}")

def sv(name, r):
    OUT.mkdir(parents=True,exist_ok=True)
    r["nav"].to_frame("nav").to_parquet(OUT/f"nav_{name}.parquet")
    tr={"full":r["f"],"insample":r["is"],"oosample":r["oos"]}
    with open(OUT/f"result_{name}.json","w") as f: json.dump(tr,f,indent=2,ensure_ascii=False)
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(12,6))
    ax.plot(r["nav"].index,r["nav"].values,label=name,lw=1.5)
    bi=r["nav"].index.intersection(r["b"].index)
    ax.plot(bi,r["b"].loc[bi].values/r["b"].loc[bi].iloc[0],"gray",alpha=.7,label="HS300")
    ax.axvline(pd.Timestamp("2025-01-01"),color="red",ls="--",alpha=.5,label="OOS")
    ax.set_title(f"Final v3 — {name}"); ax.legend(); ax.grid(alpha=.3)
    fig.savefig(OUT/f"nav_{name}.png",dpi=150); plt.close()
    print(f"  Saved: {OUT}")

if __name__=="__main__":
    t0=time.time(); con=duckdb.connect()
    print("Loading ETF data...")
    cs_=", ".join(repr(c) for c in EC)
    df=con.execute(f"SELECT etf_code AS symbol, date, close FROM read_parquet('data_cache/market_data/daily/etf_hist/**/*.parquet',union_by_name=True) WHERE etf_code IN ({cs_}) AND date>='{START}' AND date<='{END}'").fetchdf()
    etf_c=df.drop_duplicates(["date","symbol"]).pivot(index="date",columns="symbol",values="close").sort_index()
    print(f"  ETF: {etf_c.shape} [{time.time()-t0:.0f}s]")

    print("Building HS300 proxy...")
    hs_p=build_hs300_pit(con)
    
    print("Loading industry map...")
    ind_files = glob.glob("data_cache/market_data/meta/industry/**/*.parquet", recursive=True)
    indf = pd.read_parquet(ind_files[0])
    col = "industry_l1" if "industry_l1" in indf.columns else "industry"
    im_all = {k: v for k, v in zip(indf["symbol"], indf[col]) if pd.notna(v)}
    
    # Only keep industry mappings for stocks ever in HS300 (2020-2026)
    all_hs_ever = set()
    for v in hs_p.values():
        all_hs_ever.update(v)
    im_ = {k: im_all[k] for k in all_hs_ever if k in im_all}
    i2s = {}
    for s, i in im_.items():
        i2s.setdefault(i, []).append(s)
    print(f"  Industry-mapped HS300 stocks: {len(im_)} / {len(all_hs_ever)} ({len(all_hs_ever) - len(im_)} missing)")
    print(f"  {len(i2s)} industries represented")

    # Load stock data for ALL HS300 stocks ever (for scoring + constraint)
    all_ss = ", ".join(repr(s) for s in sorted(all_hs_ever))
    print(f"  Loading stock data for {len(all_hs_ever)} HS300 stocks...")
    df = con.execute(f"SELECT UPPER(symbol) AS symbol, date, close FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet',union_by_name=True) WHERE UPPER(symbol) IN ({all_ss}) AND date>='{START}' AND date<='{END}'").fetchdf()
    st_c = df.drop_duplicates(["date","symbol"]).pivot(index="date", columns="symbol", values="close").sort_index()
    print(f"  Stock: {st_c.shape} [{time.time()-t0:.1f}s]")
    con.close()

    ba=bt(etf_c, st_c[list(im_.keys())], i2s, hs_p, "Beta+Alpha", use_a=True)
    pr(ba,"Beta+Alpha")
    
    pb=bt(etf_c, st_c[list(im_.keys())], i2s, hs_p, "Pure Beta", use_a=False)
    pr(pb,"Pure Beta")

    print(f"\nSaving...")
    sv("beta_alpha",ba); sv("pure_beta",pb)
    
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(12,6))
    for n,r in [("Beta+Alpha",ba),("Pure Beta",pb)]:
        ax.plot(r["nav"].index,r["nav"].values,label=n,lw=1.5)
    b=ba["b"]; ax.plot(b.index,b.values/b.iloc[0],"gray",alpha=.7,ls="--",label="HS300")
    ax.axvline(pd.Timestamp("2025-01-01"),color="red",ls="--",alpha=.5)
    ax.set_title("Final v3 — Comparison"); ax.legend(); ax.grid(alpha=.3)
    fig.savefig(OUT/"nav_comparison.png",dpi=150); plt.close()
    
    print(f"\n{'='*60}\n  SUMMARY\n{'='*60}")
    for n,r in [("Beta+Alpha",ba),("Pure Beta",pb)]:
        print(f"  {n}:")
        for p,l in [("is","IS"),("oos","OOS")]:
            m=r[p]
            print(f"    {l}: AR={m['ar']:.2%} SP={m['sp']:.2f} MDD={m['mdd']:.2%}")
    print(f"  Total: {time.time()-t0:.0f}s")
    print(f"  Output: {OUT}")
