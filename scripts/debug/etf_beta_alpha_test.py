"""测试 Alpha 层收益贡献：纯 ETF 层 vs Beta+Alpha 选股"""
import json, time, warnings
from pathlib import Path
import numpy as np, pandas as pd, duckdb
warnings.filterwarnings("ignore")

START, END = "2020-06-01", "2026-06-30"
COMM = 0.0003
SLIP = 0.001
STOCK_COMM = 0.0005
OUT = Path("output/etf_beta_alpha_compare")
t0 = time.time()
C = duckdb.connect()

CORE = {"510300.SH":"沪深300","510050.SH":"上证50","510500.SH":"中证500","512100.SH":"中证1000","159915.SZ":"创业板","512880.SH":"证券","512800.SH":"银行","512200.SH":"房地产","512690.SH":"酒","159928.SZ":"消费","512010.SH":"医药","512170.SH":"医疗","512760.SH":"芯片","512480.SH":"半导体","515700.SH":"新能源车","515030.SH":"新能源车2","515050.SH":"通信","159980.SZ":"有色","518880.SH":"黄金","513100.SH":"纳指","513500.SH":"标普500","513050.SH":"中概互联网","511010.SH":"国债","511220.SH":"城投债","511880.SH":"货币"}
ETF2IND = {"512010.SH":"医药生物","512170.SH":"医药生物","512690.SH":"食品饮料","512760.SH":"电子","512480.SH":"电子","512880.SH":"非银金融","512800.SH":"银行","512200.SH":"房地产","159928.SZ":"商贸零售","515700.SH":"汽车","515030.SH":"汽车","515050.SH":"通信","159980.SZ":"有色金属"}

cs = ",".join(repr(c) for c in CORE)
ec = C.execute(f"""SELECT etf_code AS s,date AS d,close FROM read_parquet('data_cache/market_data/daily/etf_hist/**/*.parquet',union_by_name=True) WHERE etf_code IN ({cs}) AND date>='{START}' AND date<='{END}'""").fetchdf()
ec = ec.drop_duplicates(["d","s"]).pivot(index="d",columns="s",values="close").sort_index().ffill()
ec.index = pd.to_datetime(ec.index)
print(f"ETF: {ec.shape} [{time.time()-t0:.0f}s]")

ix = C.execute(f"""SELECT index_code AS s,date AS d,high,low,close FROM read_parquet('data_cache/market_data/daily/index_daily/**/*.parquet',union_by_name=True) WHERE index_code='000300.SH' AND date>='{START}' AND date<='{END}'""").fetchdf()
idx = ix.set_index("d")[["high","low","close"]]
idx.index = pd.to_datetime(idx.index)
bn = ec["510300.SH"] / ec["510300.SH"].iloc[0]

ind_df = pd.read_parquet("data_cache/temp/hs300_industry.parquet")
im = {k:v for k,v in zip(ind_df["symbol"],ind_df["industry_l1"]) if pd.notna(v)}
ss = ",".join(repr(s.upper()) for s in sorted(im))
sc = C.execute(f"""SELECT UPPER(symbol) AS s,date AS d,close FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet',union_by_name=True) WHERE UPPER(symbol) IN ({ss}) AND date>='{START}' AND date<='{END}'""").fetchdf()
sc = sc.drop_duplicates(["d","s"]).pivot(index="d",columns="s",values="close").sort_index().ffill().reindex(ec.index,method="ffill")
sc.index = pd.to_datetime(sc.index)
print(f"Stock: {sc.shape} [{time.time()-t0:.1f}s]")

i2s = {}
for s,i in im.items(): i2s.setdefault(i,[]).append(s)

# ─── 因子 ───
def rmom(a):
    if len(a)<5: return np.nan
    y=np.log(a); x=np.arange(len(y))
    if np.any(~np.isfinite(y)): return np.nan
    s,i=np.polyfit(x,y,1); p=s*x+i
    r2=1-np.sum((y-p)**2)/max(np.sum((y-np.mean(y))**2),1e-10)
    return (np.exp(s*250)-1)*r2

def scr(c):
    m=c.rolling(20).apply(rmom,raw=False).rank(axis=1,pct=True).fillna(0)
    v=np.log(c/c.shift(1)).rolling(20).std()*np.sqrt(252).rank(axis=1,pct=True).fillna(0)
    return 0.7*m+0.3*v

def zz(s): return (s[-1]-np.mean(s))/max(np.std(s),1e-10)

def rsrs_sig(h,l,N=18,M=600):
    M_=min(M,len(h)-N)
    if M_<10: return "KEEP"
    sl=[np.polyfit(l[i:i+N],h[i:i+N],1)[0] for i in range(M_)]
    s,_=np.polyfit(l[-N:],h[-N:],1)
    r2=1-np.sum((h[-N:]-(s*l[-N:]+_))**2)/max(np.sum((h[-N:]-np.mean(h[-N:]))**2),1e-10)
    z=zz(np.array(sl+[s])); v=z*r2
    rt=np.diff(np.log(l[-M_:]))
    if len(rt)>N: q=pd.Series(rt).rolling(N).std().rank(pct=True).iloc[-1] if len(rt)>=N+N else 0.5; v=z*(r2**(2*q))
    return "SELL" if v<-0.7 else "BUY" if v>0.7 else "KEEP"

def met(n):
    r=n.pct_change().dropna(); br=bn.pct_change().dropna()
    ci=r.index.intersection(br.index); r=r.loc[ci]
    a=(n.iloc[-1]/n.iloc[0])-1; ar=(1+a)**(252/len(r))-1 if len(r)>0 else 0
    av=r.std()*np.sqrt(252) if len(r)>0 else 0; sp=ar/av if av>0 else 0
    cum=(1+r).cumprod(); dd=(cum-cum.cummax())/cum.cummax(); mdd=dd.min() if len(dd)>0 else 0
    ca=ar/abs(mdd) if mdd<0 else 0
    ex=r-br.loc[ci]
    ir=(ex.mean()*252)/(ex.std()*np.sqrt(252)) if ex.std()>0 else 0
    mn=(1+r).resample("ME").prod()-1
    return {"ann_ret":ar,"sharpe":sp,"max_dd":mdd,"calmar":ca,"ir":ir,"monthly_win":float((mn>0).mean())}

t1=time.time()
s_etf=scr(ec[[c for c in CORE if c in ec.columns]])
s_stk=scr(sc)
print(f"Scores [{time.time()-t1:.1f}s]")

# ─── 回测: 共用循环，只改 alpha_top_n ───
def run_beta_alpha(alpha_top_n=0):
    d=ec.index.tolist(); n=pd.Series(1.0,index=d)
    rd=set(pd.date_range(d[0],d[-1],freq="ME").intersection(d))
    pos=[]; log=[]
    for i,t in enumerate(d):
        if i==0: continue
        y=d[i-1]
        if pos:
            dr=0
            for it,w in pos:
                if it in ec.columns: dr+=w*(ec.loc[t,it]/ec.loc[y,it]-1)
                elif it in sc.columns: dr+=w*(sc.loc[t,it]/sc.loc[y,it]-1)
            n.iloc[i]=n.iloc[i-1]*(1+dr)
        else: n.iloc[i]=n.iloc[i-1]
        if t in rd:
            # RSRS gate
            if y in idx.index:
                h=idx.loc[:y,"high"].values; l=idx.loc[:y,"low"].values
                if len(h)>=618 and rsrs_sig(h,l)=="SELL": pos=[]; continue
            # Beta: Top-3 ETF
            pk=s_etf.loc[y].dropna().sort_values(ascending=False).head(3).index.tolist()
            ew=1/3
            if alpha_top_n>0 and pk:
                sw={}
                for e in pk:
                    ind=ETF2IND.get(e)
                    if ind and ind in i2s: sw[ind]=sw.get(ind,0)+ew
                new_pos=[]
                for ind,ww in sw.items():
                    cand=[s for s in i2s[ind] if s in sc.columns]
                    if not cand: continue
                    ts=s_stk.loc[y,cand].dropna()
                    if len(ts)==0: continue
                    top=ts.sort_values(ascending=False).head(alpha_top_n).index.tolist()
                    for s in top: new_pos.append((s,ww/len(top)))
                pos=new_pos if new_pos else [(e,ew) for e in pk]
            elif pk: pos=[(e,ew) for e in pk]
            else: pos=[]
            cost=COMM*2+SLIP*2 if len(pos)==0 or pos[0][0] in ec.columns else STOCK_COMM*2+SLIP*2
            n.iloc[i]*=1-cost
    return n

res=[]
print("\nRunning...")
for alp in [0,3,5,7,10]:
    nav=run_beta_alpha(alp)
    m=met(nav); m["alpha_top_n"]=alp
    res.append(m)

print(f"\n{'配置':>6s} {'Sharpe':>7s} {'年化':>9s} {'回撤':>9s} {'Calmar':>7s} {'IR':>6s} {'月胜':>7s}")
print("="*55)
for r in res:
    lbl=f"纯ETF" if r["alpha_top_n"]==0 else f"Top-{r['alpha_top_n']}"
    print(f"{lbl:>6s} {r['sharpe']:>6.2f} {r['ann_ret']:>8.1%} {r['max_dd']:>8.1%} {r['calmar']:>6.2f} {r['ir']:>5.2f} {r['monthly_win']:>6.1%}")

OUT.mkdir(parents=True,exist_ok=True)
pd.DataFrame(res).to_csv(OUT/"result.csv",index=False)
print(f"Saved {OUT}  [{time.time()-t0:.0f}s]")