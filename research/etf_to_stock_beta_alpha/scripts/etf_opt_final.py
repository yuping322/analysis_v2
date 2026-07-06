"""并行测试剩余 4 个优化点：止损 + CSI500 选股池 + top_n 扫描 + 周度调仓。"""
import json, time, warnings, sys
from pathlib import Path
import numpy as np, pandas as pd, duckdb, os

warnings.filterwarnings("ignore")
START, END = "2020-06-01", "2026-06-30"
COMM, SLIP = 0.0005, 0.001
OUT = Path("output/etf_opt_final")
t0 = time.time(); C = duckdb.connect()

CORE = {"510300.SH":"沪深300","510050.SH":"上证50","510500.SH":"中证500","512100.SH":"中证1000","159915.SZ":"创业板","512880.SH":"证券","512800.SH":"银行","512200.SH":"房地产","512690.SH":"酒","159928.SZ":"消费","512010.SH":"医药","512170.SH":"医疗","512760.SH":"芯片","512480.SH":"半导体","515700.SH":"新能源车","515030.SH":"新能源车2","515050.SH":"通信","159980.SZ":"有色","518880.SH":"黄金","513100.SH":"纳指","513500.SH":"标普500","513050.SH":"中概互联网","511010.SH":"国债","511220.SH":"城投债","511880.SH":"货币"}
ETF2IND = {"512010.SH":"医药生物","512170.SH":"医药生物","512690.SH":"食品饮料","512760.SH":"电子","512480.SH":"电子","512880.SH":"非银金融","512800.SH":"银行","512200.SH":"房地产","159928.SZ":"商贸零售","515700.SH":"汽车","515030.SH":"汽车","515050.SH":"通信","159980.SZ":"有色金属"}

cs=",".join(repr(c) for c in CORE)
ec = C.execute(f"""SELECT etf_code AS s,date AS d,close FROM read_parquet('data_cache/market_data/daily/etf_hist/**/*.parquet',union_by_name=True) WHERE etf_code IN ({cs}) AND date>='{START}' AND date<='{END}'""").fetchdf()
ec = ec.drop_duplicates(["d","s"]).pivot(index="d",columns="s",values="close").sort_index().ffill()
ec.index = pd.to_datetime(ec.index)
bn = ec["510300.SH"] / ec["510300.SH"].iloc[0]
print(f"ETF: {ec.shape} [{time.time()-t0:.0f}s]")

# ── 加载行业分类 + 股票数据（HS300 + ZZ500） ──
hs_ind = pd.read_parquet("data_cache/temp/hs300_industry.parquet")
hs_im = {k:v for k,v in zip(hs_ind["symbol"],hs_ind["industry_l1"]) if pd.notna(v)}
zz5_path = "data_cache/temp/zz500_industry.parquet"
if os.path.exists(zz5_path):
    zz5_ind = pd.read_parquet(zz5_path)
    zz5_im = {k:v for k,v in zip(zz5_ind["symbol"],zz5_ind["industry_l1"]) if pd.notna(v)}
else:
    from analysis_v2.core.symbols import get_stock_pool; from analysis_v2.data.tushare_adapter import TushareDataSource
    syms = get_stock_pool("ZZ500",date="2026-07-03")
    zz5_ind = TushareDataSource().get_industry_classification(syms)
    zz5_ind.to_parquet(zz5_path)
    zz5_im = {k:v for k,v in zip(zz5_ind["symbol"],zz5_ind["industry_l1"]) if pd.notna(v)}
print(f"HS300 stocks: {len(hs_im)}  ZZ500 stocks: {len(zz5_im)} [{time.time()-t0:.1f}s]")

ss = ",".join(repr(s.upper()) for s in sorted(set(hs_im)|set(zz5_im)))
df = C.execute(f"""SELECT UPPER(symbol) AS s,date AS d,close FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet',union_by_name=True) WHERE UPPER(symbol) IN ({ss}) AND date>='{START}' AND date<='{END}'""").fetchdf()
sc = df.drop_duplicates(["d","s"]).pivot(index="d",columns="s",values="close").sort_index().ffill().reindex(ec.index,method="ffill")
sc.index = pd.to_datetime(sc.index)
print(f"Stock: {sc.shape} [{time.time()-t0:.1f}s]")

hs_i2s={}
for s,i in hs_im.items(): hs_i2s.setdefault(i,[]).append(s)
zz5_i2s={}
for s,i in zz5_im.items(): zz5_i2s.setdefault(i,[]).append(s)

# ── 分数 ──
def rmom(a):
    if len(a)<5: return np.nan
    y=np.log(a); x=np.arange(len(y))
    if np.any(~np.isfinite(y)): return np.nan
    s,i=np.polyfit(x,y,1); p=s*x+i
    r2=1-np.sum((y-p)**2)/max(np.sum((y-np.mean(y))**2),1e-10)
    return (np.exp(s*250)-1)*r2

def scr(c,w=20):
    m=c.rolling(w).apply(rmom,raw=False).rank(axis=1,pct=True).fillna(0)
    v=np.log(c/c.shift(1)).rolling(20).std()
    v=v*np.sqrt(252); v=v.rank(axis=1,pct=True).fillna(0)
    return 0.7*m+0.3*v

t1=time.time()
es=scr(ec[[c for c in CORE if c in ec.columns]])
hs_s=scr(sc[[c for c in hs_im if c in sc.columns]])
zz5_s=scr(sc[[c for c in zz5_im if c in sc.columns]])
print(f"Scores [{time.time()-t1:.1f}s]")

def met(n):
    r=n.pct_change().dropna(); br=bn.pct_change().dropna()
    ci=r.index.intersection(br.index); r=r.loc[ci]
    a=(n.iloc[-1]/n.iloc[0])-1; ar=(1+a)**(252/len(r))-1 if len(r)>0 else 0
    av=r.std()*np.sqrt(252) if len(r)>0 else 0; sp=ar/av if av>0 else 0
    cum=(1+r).cumprod(); dd=(cum-cum.cummax())/cum.cummax(); mdd=dd.min() if len(dd)>0 else 0
    ca=ar/abs(mdd) if mdd<0 else 0
    ex=r-br.loc[ci]; ir=(ex.mean()*252)/(ex.std()*np.sqrt(252)) if ex.std()>0 else 0
    mn=(1+r).resample("ME").prod()-1
    return {"ann_ret":ar,"sharpe":sp,"max_dd":mdd,"calmar":ca,"ir":ir,"monthly_win":float((mn>0).mean())}

def run_ba(scr_p, sc_p, i2s, top_n=5, sl=None, weekly=False):
    dates=ec.index.tolist(); n=pd.Series(1.0,index=dates)
    rd=set(pd.date_range(dates[0],dates[-1],freq="W-FRI" if weekly else "ME").intersection(dates))
    rd_e=set(pd.date_range(dates[0],dates[-1],freq="ME").intersection(dates))
    pos=[]; cost_b={}
    for i,t in enumerate(dates):
        if i==0: continue
        y=dates[i-1]
        if pos:
            dr=0; np=[]
            for it,w in pos:
                if it in ec.columns:
                    dr+=w*(ec.loc[t,it]/ec.loc[y,it]-1); np.append((it,w))
                elif it in sc_p.columns and pd.notna(sc_p.loc[t,it]) and pd.notna(sc_p.loc[y,it]) and sc_p.loc[y,it]>0:
                    if sl and it in cost_b and sc_p.loc[t,it]/cost_b[it]-1 < -sl: continue
                    dr+=w*(sc_p.loc[t,it]/sc_p.loc[y,it]-1); np.append((it,w))
            pos=np; n.iloc[i]=n.iloc[i-1]*(1+dr)
        else: n.iloc[i]=n.iloc[i-1]
        if t in rd:
            if t in rd_e:
                pk=es.loc[y].dropna().sort_values(ascending=False).head(3).index.tolist()
                etf_w=1/3 if pk else 0; sw={}
                for e in pk:
                    ind=ETF2IND.get(e)
                    if ind and ind in i2s: sw[ind]=sw.get(ind,0)+etf_w
                etf_top=pk if pk else []
            np2=[]
            for ind,ww in (sw.items() if t in rd_e else (sw.items() if 'sw' in dir() else [])):
                cand=[s for s in i2s[ind] if s in sc_p.columns]
                if not cand: continue
                ts=scr_p.loc[y,cand].dropna()
                if len(ts)==0: continue
                top=ts.sort_values(ascending=False).head(top_n).index.tolist()
                for s in top:
                    cost_b[s]=sc_p.loc[y,s]; np2.append((s,ww/len(top)))
            if not np2 and 'etf_top' in dir() and etf_top: np2=[(e,etf_w) for e in etf_top]
            pos=np2
            n.iloc[i]*=1-(COMM*2+SLIP*2)
    return n

res=[]

for args in [
    ("0.Baseline HS300 Top5", hs_s, sc[[c for c in hs_im if c in sc.columns]], hs_i2s, 5, None, False),
    ("P1.止损-10%", hs_s, sc[[c for c in hs_im if c in sc.columns]], hs_i2s, 5, 0.10, False),
    ("P1.止损-15%", hs_s, sc[[c for c in hs_im if c in sc.columns]], hs_i2s, 5, 0.15, False),
    ("P1.止损-20%", hs_s, sc[[c for c in hs_im if c in sc.columns]], hs_i2s, 5, 0.20, False),
    ("P2.Top-3", hs_s, sc[[c for c in hs_im if c in sc.columns]], hs_i2s, 3, None, False),
    ("P2.Top-10", hs_s, sc[[c for c in hs_im if c in sc.columns]], hs_i2s, 10, None, False),
    ("P2.Top-15", hs_s, sc[[c for c in hs_im if c in sc.columns]], hs_i2s, 15, None, False),
    ("P2.Top-20", hs_s, sc[[c for c in hs_im if c in sc.columns]], hs_i2s, 20, None, False),
    ("P2.Top-30", hs_s, sc[[c for c in hs_im if c in sc.columns]], hs_i2s, 30, None, False),
    ("P3.ZZ500池 Top5", zz5_s, sc[[c for c in zz5_im if c in sc.columns]], zz5_i2s, 5, None, False),
    ("P3.ZZ500池 Top3", zz5_s, sc[[c for c in zz5_im if c in sc.columns]], zz5_i2s, 3, None, False),
    ("P4.周度 Top5", hs_s, sc[[c for c in hs_im if c in sc.columns]], hs_i2s, 5, None, True),
]:
    lbl, s_p, sc_p, i2s_m, tn, sl, wk = args
    nav=run_ba(s_p, sc_p, i2s_m, top_n=tn, sl=sl, weekly=wk)
    m=met(nav); m["label"]=lbl; res.append(m)
    print(f"  {lbl:25s} Sharpe={m['sharpe']:.2f} Ann={m['ann_ret']:.1%} DD={m['max_dd']:.1%} Calmar={m['calmar']:.2f} IR={m['ir']:.2f}", flush=True)

res.sort(key=lambda x:-x["sharpe"])
print(f"\n{'Rk':>3s}  {'变体':30s} {'Sharpe':>7s} {'年化':>8s} {'回撤':>8s} {'Calmar':>7s} {'IR':>6s} {'月胜':>7s}")
print("="*80)
for i,r in enumerate(res,1):
    print(f"{i:>3d}  {r['label']:30s} {r['sharpe']:>6.2f} {r['ann_ret']:>7.1%} {r['max_dd']:>7.1%} {r['calmar']:>6.2f} {r['ir']:>5.2f} {r['monthly_win']:>6.1%}")

OUT.mkdir(parents=True,exist_ok=True)
pd.DataFrame(res).to_csv(OUT/"results.csv",index=False)
with open(OUT/"results.json","w") as f: json.dump(res,f,indent=2)
print(f"Saved {OUT}  [{time.time()-t0:.0f}s]")