"""并行测试 ETF 轮动全优化方案。"""
import json, time, warnings, sys
from pathlib import Path
import numpy as np, pandas as pd, duckdb

warnings.filterwarnings("ignore")
START, END = "2020-06-01", "2026-06-30"
COMM, SLIP = 0.0003, 0.001
OUT = Path("output/etf_opt_compare")
t0 = time.time()
C = duckdb.connect()

CORE = {"510300.SH":"沪深300","510050.SH":"上证50","510500.SH":"中证500","512100.SH":"中证1000","159915.SZ":"创业板","512880.SH":"证券","512800.SH":"银行","512200.SH":"房地产","512690.SH":"酒","159928.SZ":"消费","512010.SH":"医药","512170.SH":"医疗","512760.SH":"芯片","512480.SH":"半导体","515700.SH":"新能源车","515030.SH":"新能源车2","515050.SH":"通信","159980.SZ":"有色","518880.SH":"黄金","513100.SH":"纳指","513500.SH":"标普500","513050.SH":"中概互联网","511010.SH":"国债","511220.SH":"城投债","511880.SH":"货币",}
CATS = {"A股指数":["510300.SH","510050.SH","510500.SH","512100.SH","159915.SZ"],"行业主题":["512880.SH","512800.SH","512200.SH","512690.SH","159928.SZ","512010.SH","512170.SH","512760.SH","512480.SH","515700.SH","515030.SH","515050.SH"],"商品":["159980.SZ","518880.SH"],"全球股票":["513100.SH","513500.SH","513050.SH"],"固收":["511010.SH","511220.SH","511880.SH"],}

cs = ",".join(repr(c) for c in list(set(CORE) | set(c for cl in CATS.values() for c in cl)))
df = C.execute(f"""SELECT etf_code AS s, date AS d, close FROM read_parquet('data_cache/market_data/daily/etf_hist/**/*.parquet',union_by_name=True) WHERE etf_code IN ({cs}) AND date >= '{START}' AND date <= '{END}'""").fetchdf()
cp = df.drop_duplicates(["d","s"]).pivot(index="d",columns="s",values="close").sort_index()
cp.index = pd.to_datetime(cp.index)
print(f"ETF: {cp.shape} [{time.time()-t0:.0f}s]")

ix = C.execute(f"""SELECT index_code AS s, date AS d, high, low, close FROM read_parquet('data_cache/market_data/daily/index_daily/**/*.parquet',union_by_name=True) WHERE index_code='000300.SH' AND date >= '{START}' AND date <= '{END}'""").fetchdf()
idx = ix.set_index("d")[["high","low","close"]]
idx.index = pd.to_datetime(idx.index)
print(f"Index: {len(idx)} [{time.time()-t0:.1f}s]")

bn = cp["510300.SH"] / cp["510300.SH"].iloc[0]
cc = cp[[c for c in CORE if c in cp.columns]]
print(f"Core: {cc.shape}")

def rmom(a):
    if len(a)<5: return np.nan
    y=np.log(a); x=np.arange(len(y))
    if np.any(~np.isfinite(y)): return np.nan
    s,i=np.polyfit(x,y,1)
    r2=1-np.sum((y-(s*x+i))**2)/max(np.sum((y-np.mean(y))**2),1e-10)
    return (np.exp(s*250)-1)*r2

def dm(a):
    if len(a)<95: return np.nan
    y=a[-90:]/np.mean(a[:-90])
    if np.any(~np.isfinite(y)): return np.nan
    s,_=np.polyfit(np.arange(90),y/y[0],1)
    return s*10000

def ss(c,fn=rmom,w=20):
    m=c.rolling(w).apply(fn,raw=False).rank(axis=1,pct=True).fillna(0)
    v=np.log(c/c.shift(1)).rolling(20).std()
    if v is not None:
        v=v*np.sqrt(252)
    v=v.rank(axis=1,pct=True).fillna(0)
    return 0.7*m+0.3*v

def zz(s): return (s[-1]-np.mean(s))/max(np.std(s),1e-10)

def r2(h,l,N=18,M=600,thr=0.7,dim=False):
    M_=min(M,len(h)-N)
    if M_<10: return "KEEP",0
    sl=[np.polyfit(l[i:i+N],h[i:i+N],1)[0] for i in range(M_)]
    s,_=np.polyfit(l[-N:],h[-N:],1)
    r2v=1-np.sum((h[-N:]-(s*l[-N:]+_))**2)/max(np.sum((h[-N:]-np.mean(h[-N:]))**2),1e-10)
    z=zz(np.array(sl+[s]))
    v=z*r2v
    if dim and len(l)>N+M_:
        rt=np.diff(np.log(l[-M_:]))
        if len(rt)>N:
            q=pd.Series(rt).rolling(N).std().rank(pct=True).iloc[-1] if len(rt)>=N+N else 0.5
            v=z*(r2v**(2*q))
    return ("SELL" if v<-thr else "BUY" if v>thr else "KEEP"),v

def met(n,b):
    r=n.pct_change().dropna(); br=b.pct_change().dropna()
    ci=r.index.intersection(br.index); r=r.loc[ci]
    a=(n.iloc[-1]/n.iloc[0])-1; ar=(1+a)**(252/len(r))-1 if len(r)>0 else 0
    av=r.std()*np.sqrt(252) if len(r)>0 else 0
    sp=ar/av if av>0 else 0
    cum=(1+r).cumprod(); dd=(cum-cum.cummax())/cum.cummax(); mdd=dd.min() if len(dd)>0 else 0
    ca=ar/abs(mdd) if mdd<0 else 0
    ex=r-br.loc[ci]; ir=(ex.mean()*252)/(ex.std()*np.sqrt(252)) if ex.std()>0 else 0
    mn=(1+r).resample("ME").prod()-1
    return {"ann_ret":ar,"sharpe":sp,"max_dd":mdd,"calmar":ca,"ir":ir,"monthly_win":float((mn>0).mean())}

t1=time.time()
s_std=ss(cc); s_dev=ss(cc,fn=dm,w=90)
print(f"Scores [{time.time()-t1:.1f}s]")

def nav_std():
    d=cc.index.tolist(); n=pd.Series(1.0,index=d)
    rd=set(pd.date_range(d[0],d[-1],freq="ME").intersection(d)); p=[]
    for i,t in enumerate(d):
        if i==0: continue
        y=d[i-1]
        if p: n.iloc[i]=n.iloc[i-1]*(1+sum(w*(cc.loc[t,it]/cc.loc[y,it]-1) for it,w in p))
        else: n.iloc[i]=n.iloc[i-1]
        if t in rd:
            pk=s_std.loc[y].dropna().sort_values(ascending=False).head(3).index.tolist()
            p=[(e,1/3) for e in pk] if pk else []
            n.iloc[i]*=1-0.0026
    return n

def nav_rsrs(dm=False):
    d=cc.index.tolist(); n=pd.Series(1.0,index=d)
    rd=set(pd.date_range(d[0],d[-1],freq="ME").intersection(d)); p=[]
    for i,t in enumerate(d):
        if i==0: continue
        y=d[i-1]
        if p: n.iloc[i]=n.iloc[i-1]*(1+sum(w*(cc.loc[t,it]/cc.loc[y,it]-1) for it,w in p))
        else: n.iloc[i]=n.iloc[i-1]
        if t in rd:
            if y in idx.index:
                h=idx.loc[:y,"high"].values; l=idx.loc[:y,"low"].values
                if len(h)>=618:
                    sg,_=r2(h,l,dim=dm)
                    if sg=="SELL": p=[]; continue
            pk=s_std.loc[y].dropna().sort_values(ascending=False).head(3).index.tolist()
            p=[(e,1/3) for e in pk] if pk else []
            n.iloc[i]*=1-0.0026
    return n

def nav_dev():
    d=cc.index.tolist(); n=pd.Series(1.0,index=d)
    rd=set(pd.date_range(d[0],d[-1],freq="ME").intersection(d)); p=[]
    for i,t in enumerate(d):
        if i==0: continue
        y=d[i-1]
        if p: n.iloc[i]=n.iloc[i-1]*(1+sum(w*(cc.loc[t,it]/cc.loc[y,it]-1) for it,w in p))
        else: n.iloc[i]=n.iloc[i-1]
        if t in rd:
            pk=s_dev.loc[y].dropna().sort_values(ascending=False).head(3).index.tolist()
            p=[(e,1/3) for e in pk] if pk else []
            n.iloc[i]*=1-0.0026
    return n

def nav_deriv(thr=19):
    d=cc.index.tolist(); n=pd.Series(1.0,index=d)
    rd=set(pd.date_range(d[0],d[-1],freq="ME").intersection(d)); p=[]; mh={}
    for i,t in enumerate(d):
        if i==0: continue
        y=d[i-1]
        if p: n.iloc[i]=n.iloc[i-1]*(1+sum(w*(cc.loc[t,it]/cc.loc[y,it]-1) for it,w in p))
        else: n.iloc[i]=n.iloc[i-1]
        if t in rd:
            pk=s_std.loc[y].dropna().sort_values(ascending=False).head(3).index.tolist()
            if pk:
                if pk[0] in mh and len(mh[pk[0]])>=2:
                    if abs(mh[pk[0]][-1]-mh[pk[0]][-2])>thr: p=[]; continue
                p=[(e,1/3) for e in pk]
                for e,_ in p: mh.setdefault(e,[]).append(s_std.loc[y,e])
            else: p=[]
            n.iloc[i]*=1-0.0026
    return n

def nav_cat(rsrs=False):
    d=cp.index.tolist(); n=pd.Series(1.0,index=d)
    rd=set(pd.date_range(d[0],d[-1],freq="ME").intersection(d))
    cs={}
    for cn,et in CATS.items():
        v=[c for c in et if c in cp.columns]
        if v: cs[cn]=ss(cp[v])
    p=[]
    for i,t in enumerate(d):
        if i==0: continue
        y=d[i-1]
        if p: n[i]=n[i-1]*(1+sum(w*(cp.loc[t,it]/cp.loc[y,it]-1) for it,w in p))
        else: n[i]=n[i-1]
        if t in rd:
            if rsrs and y in idx.index:
                h=idx.loc[:y,"high"].values; l=idx.loc[:y,"low"].values
                if len(h)>=618:
                    sg,_=r2(h,l)
                    if sg=="SELL": p=[]; continue
            np2=[]
            for cn,et in CATS.items():
                v=[c for c in et if c in cp.columns and c in cs.get(cn,pd.DataFrame()).columns]
                if not v: continue
                s=cs[cn].loc[y,v].dropna()
                if len(s)==0: continue
                top=s.sort_values(ascending=False).head(1).index.tolist()
                for c in top: np2.append((c,1/len(CATS)))
            p=np2 if np2 else []
            n.iloc[i]*=1-0.0026
    return n

def nav_comb():
    """RSRS+乖离+一阶导"""
    d=cc.index.tolist(); n=pd.Series(1.0,index=d)
    rd=set(pd.date_range(d[0],d[-1],freq="ME").intersection(d)); p=[]; mh={}
    for i,t in enumerate(d):
        if i==0: continue
        y=d[i-1]
        if p: n.iloc[i]=n.iloc[i-1]*(1+sum(w*(cc.loc[t,it]/cc.loc[y,it]-1) for it,w in p))
        else: n.iloc[i]=n.iloc[i-1]
        if t in rd:
            if y in idx.index:
                h=idx.loc[:y,"high"].values; l=idx.loc[:y,"low"].values
                if len(h)>=618:
                    sg,_=r2(h,l)
                    if sg=="SELL": p=[]; continue
            pk=s_dev.loc[y].dropna().sort_values(ascending=False).head(3).index.tolist()
            if pk:
                if pk[0] in mh and len(mh[pk[0]])>=2:
                    if abs(mh[pk[0]][-1]-mh[pk[0]][-2])>19: p=[]; continue
                p=[(e,1/3) for e in pk]
                for e,_ in p: mh.setdefault(e,[]).append(s_dev.loc[y,e])
            else: p=[]
            n.iloc[i]*=1-0.0026
    return n

def nav_rsrs_dev():
    d=cc.index.tolist(); n=pd.Series(1.0,index=d)
    rd=set(pd.date_range(d[0],d[-1],freq="ME").intersection(d)); p=[]
    for i,t in enumerate(d):
        if i==0: continue
        y=d[i-1]
        if p: n.iloc[i]=n.iloc[i-1]*(1+sum(w*(cc.loc[t,it]/cc.loc[y,it]-1) for it,w in p))
        else: n.iloc[i]=n.iloc[i-1]
        if t in rd:
            if y in idx.index:
                h=idx.loc[:y,"high"].values; l=idx.loc[:y,"low"].values
                if len(h)>=618:
                    sg,_=r2(h,l)
                    if sg=="SELL": p=[]; continue
            pk=s_dev.loc[y].dropna().sort_values(ascending=False).head(3).index.tolist()
            p=[(e,1/3) for e in pk] if pk else []
            n.iloc[i]*=1-0.0026
    return n

res=[]
def go(l,n):
    m=met(n,bn); m["label"]=l
    res.append({"label":l,"nav_end":float(n.iloc[-1]),**m})
    print(f"  {l:30s}  Ann={m['ann_ret']:>7.1%}  Sharpe={m['sharpe']:>6.2f}  DD={m['max_dd']:>7.1%}  nav={float(n.iloc[-1]):.3f}", flush=True)

print("Running...")
go("0.Baseline", nav_std())
go("1.RSRS", nav_rsrs(False))
go("2.钝化RSRS", nav_rsrs(True))
go("3.乖离动量", nav_dev())
go("4.一阶导风控", nav_deriv(19))
go("5.一阶导(松30)", nav_deriv(30))
go("6.多类别", nav_cat(False))
go("7.多类别+RSRS", nav_cat(True))
go("8.RSRS+乖离", nav_rsrs_dev())
go("9.RSRS+乖离+一阶导", nav_comb())

res.sort(key=lambda x:-x["sharpe"])
print(f"\n{'Rk':>3s}  {'变体':35s} {'Sharpe':>7s} {'年化':>8s} {'回撤':>8s} {'Calmar':>7s} {'IR':>6s} {'月胜':>7s}")
print("="*85)
for i,r in enumerate(res,1):
    print(f"{i:>3d}  {r['label']:35s} {r['sharpe']:>6.2f} {r['ann_ret']:>7.1%} {r['max_dd']:>7.1%} {r['calmar']:>6.2f} {r['ir']:>5.2f} {r['monthly_win']:>6.1%}")
print(f"{'HS300基准':35s} {'':>24s} {(bn.iloc[-1]/bn.iloc[0])**(252/len(bn))-1:>7.1%}")

OUT.mkdir(parents=True,exist_ok=True)
pd.DataFrame(res).to_csv(OUT/"results.csv",index=False)
with open(OUT/"results.json","w") as f: json.dump(res,f,indent=2)
print(f"Saved {OUT}  [{time.time()-t0:.0f}s]")