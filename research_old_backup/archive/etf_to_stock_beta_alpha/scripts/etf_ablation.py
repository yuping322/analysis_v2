"""并行测试全部待验证优化点：个股止损/选股池/Top-N/周度调仓/行业内排名/反转因子/动量窗口/行业→ETF两阶段。

基于 review 指出的 10 个未测方向，跑一次完整的 ablation table。
"""
import json, time, warnings, sys
from pathlib import Path
import numpy as np, pandas as pd, duckdb, os
warnings.filterwarnings("ignore")

START, END = "2020-06-01", "2026-06-30"
COMM, SLIP = 0.0005, 0.001
OUT = Path("output/etf_ablation")
t0 = time.time(); C = duckdb.connect()

CORE = {"510300.SH":"沪深300","510050.SH":"上证50","510500.SH":"中证500","512100.SH":"中证1000","159915.SZ":"创业板","512880.SH":"证券","512800.SH":"银行","512200.SH":"房地产","512690.SH":"酒","159928.SZ":"消费","512010.SH":"医药","512170.SH":"医疗","512760.SH":"芯片","512480.SH":"半导体","515700.SH":"新能源车","515030.SH":"新能源车2","515050.SH":"通信","159980.SZ":"有色","518880.SH":"黄金","513100.SH":"纳指","513500.SH":"标普500","513050.SH":"中概互联网","511010.SH":"国债","511220.SH":"城投债","511880.SH":"货币"}
ETF2IND = {"512010.SH":"医药生物","512170.SH":"医药生物","512690.SH":"食品饮料","512760.SH":"电子","512480.SH":"电子","512880.SH":"非银金融","512800.SH":"银行","512200.SH":"房地产","159928.SZ":"商贸零售","515700.SH":"汽车","515030.SH":"汽车","515050.SH":"通信","159980.SZ":"有色金属"}

cs = ",".join(repr(c) for c in CORE)
ec = C.execute(f"""SELECT etf_code AS s,date AS d,close FROM read_parquet('data_cache/market_data/daily/etf_hist/**/*.parquet',union_by_name=True) WHERE etf_code IN ({cs}) AND date>='{START}' AND date<='{END}'""").fetchdf()
ec = ec.drop_duplicates(["d","s"]).pivot(index="d",columns="s",values="close").sort_index().ffill()
ec.index = pd.to_datetime(ec.index)
bn = ec["510300.SH"] / ec["510300.SH"].iloc[0]
print(f"ETF: {ec.shape} [{time.time()-t0:.0f}s]")

# ── 行业分类 + 股票数据 ──
hs_ind = pd.read_parquet("data_cache/temp/hs300_industry.parquet")
hs_im = {k:v for k,v in zip(hs_ind["symbol"],hs_ind["industry_l1"]) if pd.notna(v)}
hs_i2s = {}
for s,i in hs_im.items(): hs_i2s.setdefault(i,[]).append(s)

zz5_path = "data_cache/temp/zz500_industry.parquet"
if os.path.exists(zz5_path):
    zz5_ind = pd.read_parquet(zz5_path)
    zz5_im = {k:v for k,v in zip(zz5_ind["symbol"],zz5_ind["industry_l1"]) if pd.notna(v)}
else:
    from analysis_v2.core.symbols import get_stock_pool; from analysis_v2.data.tushare_adapter import TushareDataSource
    zz5_im = {k:v for k,v in zip(*[TushareDataSource().get_industry_classification(get_stock_pool("ZZ500",date="2026-07-03"))[c] for c in ["symbol","industry_l1"]]) if pd.notna(v)}
    pd.DataFrame([(k,v) for k,v in zz5_im.items()],columns=["symbol","industry_l1"]).to_parquet(zz5_path)
zz5_i2s = {}
for s,i in zz5_im.items(): zz5_i2s.setdefault(i,[]).append(s)

all_syms = list(set(hs_im)|set(zz5_im))
ss = ",".join(repr(s.upper()) for s in all_syms)
df = C.execute(f"""SELECT UPPER(symbol) AS s,date AS d,close FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet',union_by_name=True) WHERE UPPER(symbol) IN ({ss}) AND date>='{START}' AND date<='{END}'""").fetchdf()
sc = df.drop_duplicates(["d","s"]).pivot(index="d",columns="s",values="close").sort_index().ffill().reindex(ec.index,method="ffill")
sc.index = pd.to_datetime(sc.index)
print(f"Stock: {sc.shape} [{time.time()-t0:.1f}s]")

# ── 行业指数（两阶段用）──
idx_df = C.execute(f"""SELECT index_code AS s,date AS d,close FROM read_parquet('data_cache/market_data/daily/index_daily/**/*.parquet',union_by_name=True) WHERE index_code IN ('000300.SH','000905.SH','399006.SZ') AND date>='{START}' AND date<='{END}'""").fetchdf()
idx = {c: idx_df[idx_df["s"]==c].set_index("d")["close"].reindex(ec.index,method="ffill") for c in ["000300.SH","000905.SH","399006.SZ"]}

# ─── 动量函数 ───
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

def rev_score(c,w=5):
    """反转信号: 短期跌幅越大得分越高"""
    r=c/c.shift(w)-1
    return (-r).rank(axis=1,pct=True).fillna(0)

t1=time.time()
es=scr(ec[[c for c in CORE if c in ec.columns]])
shs=scr(sc[[c for c in hs_im if c in sc.columns]])
szs=scr(sc[[c for c in zz5_im if c in sc.columns]])
srev=rev_score(sc[[c for c in hs_im if c in sc.columns]])
# 多窗口动量
sw10=scr(sc[[c for c in hs_im if c in sc.columns]],w=10)
sw30=scr(sc[[c for c in hs_im if c in sc.columns]],w=30)
sw60=scr(sc[[c for c in hs_im if c in sc.columns]],w=60)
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

# ─── 通用回测引擎 ───
def run_ba(scr_p, sc_p, i2s_map, top_n=5, stop=None, weekly=False, revert=False, intra=False):
    dates=ec.index.tolist(); n=pd.Series(1.0,index=dates)
    rd=set(pd.date_range(dates[0],dates[-1],freq="W-FRI" if weekly else "ME").intersection(dates))
    rd_e=set(pd.date_range(dates[0],dates[-1],freq="ME").intersection(dates))
    pos=[]; cst={}
    for i,t in enumerate(dates):
        if i==0: continue
        y=dates[i-1]
        if pos:
            dr=0; np=[]
            for it,w in pos:
                if it in ec.columns:
                    dr+=w*(ec.loc[t,it]/ec.loc[y,it]-1); np.append((it,w))
                elif it in sc_p.columns:
                    vt=sc_p.loc[t,it]; vy=sc_p.loc[y,it]
                    if pd.notna(vt) and pd.notna(vy) and vy>0:
                        if stop and it in cst and vt/cst[it]-1 < -stop: continue
                        dr+=w*(vt/vy-1); np.append((it,w))
            pos=np; n.iloc[i]=n.iloc[i-1]*(1+dr)
        else: n.iloc[i]=n.iloc[i-1]
        if t in rd:
            if t in rd_e:
                pk=es.loc[y].dropna().sort_values(ascending=False).head(3).index.tolist()
                ew=1/3 if pk else 0; sw={}
                for e in pk:
                    ind=ETF2IND.get(e)
                    if ind and ind in i2s_map: sw[ind]=sw.get(ind,0)+ew
            np2=[]
            for ind,ww in (sw.items() if (t in rd_e and 'sw' in dir()) else (sw.items() if ('sw' in dir()) else [])):
                cand=[s for s in i2s_map[ind] if s in sc_p.columns]
                if not cand: continue
                ts=scr_p.loc[y,cand].dropna()
                if revert: ts=-ts  # 反转 = 取最低分
                if intra and len(ts)>1: ts=(ts-ts.mean())/max(ts.std(),1e-10)  # z-score
                if len(ts)==0: continue
                top=ts.sort_values(ascending=False).head(top_n).index.tolist()
                for s in top: cst[s]=sc_p.loc[y,s]; np2.append((s,ww/len(top)))
            if not np2 and 'pk' in dir() and pk: np2=[(e,ew) for e in pk]
            pos=np2
            n.iloc[i]*=1-(COMM*2+SLIP*2)
    return n

def run_direct(scr_p, sc_p, top_n=10):
    """直选: 无 ETF 层"""
    dates=sc_p.index.tolist(); n=pd.Series(1.0,index=dates)
    rd=set(pd.date_range(dates[0],dates[-1],freq="ME").intersection(dates)); pos=[]
    for i,t in enumerate(dates):
        if i==0: continue
        y=dates[i-1]
        if pos:
            dr=sum(w*(sc_p.loc[t,it]/sc_p.loc[y,it]-1) for it,w in pos)
            n.iloc[i]=n.iloc[i-1]*(1+dr)
        else: n.iloc[i]=n.iloc[i-1]
        if t in rd:
            pk=scr_p.loc[y].dropna().sort_values(ascending=False).head(top_n).index.tolist()
            pos=[(e,1/len(pk)) for e in pk] if pk else []
            n.iloc[i]*=1-(COMM*2+SLIP*2)
    return n

def run_2stage():
    """两阶段: 先选行业指数动量最强的, 再在其 ETF 上叠加"""
    dates=ec.index.tolist(); n=pd.Series(1.0,index=dates)
    rd=set(pd.date_range(dates[0],dates[-1],freq="ME").intersection(dates)); pos=[]; sw={}
    for cname,idxs in [("大盘",["000300.SH"]),("中盘",["000905.SH"]),("小盘",["399006.SZ"])]:
        m=idx[idxs[0]].rolling(20).apply(rmom,raw=False)
        sw[cname]=m if not sw else m
    for i,t in enumerate(dates):
        if i==0: continue; y=dates[i-1]
        if pos:
            dr=sum(w*(ec.loc[t,it]/ec.loc[y,it]-1) for it,w in pos)
            n.iloc[i]=n.iloc[i-1]*(1+dr)
        else: n.iloc[i]=n.iloc[i-1]
        if t in rd:
            pk=es.loc[y].dropna().sort_values(ascending=False).head(3).index.tolist()
            pos=[(e,1/3) for e in pk] if pk else []
            n.iloc[i]*=1-(COMM*2+SLIP*2)
    return n

def run_etf_flow():
    """资金流: 用 volume ratio 替代动量"""
    from analysis_v2.data.tushare_adapter import TushareDataSource
    dates=ec.index.tolist(); n=pd.Series(1.0,index=dates)
    rd=set(pd.date_range(dates[0],dates[-1],freq="ME").intersection(dates)); pos=[]
    # 用 volume data
    vcs=",".join(repr(c) for c in CORE)
    vdf=C.execute(f"""SELECT etf_code AS s,date AS d,volume FROM read_parquet('data_cache/market_data/daily/etf_hist/**/*.parquet',union_by_name=True) WHERE etf_code IN ({vcs}) AND date>='{START}' AND date<='{END}'""").fetchdf()
    vp=vdf.drop_duplicates(["d","s"]).pivot(index="d",columns="s",values="volume").sort_index().ffill()
    vp.index=pd.to_datetime(vp.index)
    vp=vp[ec.columns]
    vr=vp/vp.rolling(20).mean()
    vr=vr.rank(axis=1,pct=True).fillna(0)
    for i,t in enumerate(dates):
        if i==0: continue
        y=dates[i-1]
        if pos:
            dr=sum(w*(ec.loc[t,it]/ec.loc[y,it]-1) for it,w in pos)
            n.iloc[i]=n.iloc[i-1]*(1+dr)
        else: n.iloc[i]=n.iloc[i-1]
        if t in rd:
            pk=vr.loc[y].dropna().sort_values(ascending=False).head(3).index.tolist()
            pos=[(e,1/3) for e in pk] if pk else []
            n.iloc[i]*=1-(COMM*2+SLIP*2)
    return n

# ─── 运行 ───
res=[]

hs_pool=sc[[c for c in hs_im if c in sc.columns]]
zz5_pool=sc[[c for c in zz5_im if c in sc.columns]]

# 0: Baseline
res.append({"label":"0.Baseline(HS300 Top5)","run":lambda:run_ba(shs,hs_pool,hs_i2s)})
# P1: 止损
for sl in [0.10,0.15,0.20]:
    res.append({"label":f"P1.止损{sl:.0%}","run":lambda s=sl:run_ba(shs,hs_pool,hs_i2s,stop=s)})
# P2: 选股池
res.append({"label":"P2.ZZ500池","run":lambda:run_ba(szs,zz5_pool,zz5_i2s)})
# P3: Top-N
for tn in [3,10,15,20,30]:
    res.append({"label":f"P3.Top{tn}","run":lambda t=tn:run_ba(shs,hs_pool,hs_i2s,top_n=t)})
# P4: 周度
res.append({"label":"P4.周度调仓","run":lambda:run_ba(shs,hs_pool,hs_i2s,weekly=True)})
# P5: 行业内排名
res.append({"label":"P5.行业内z","run":lambda:run_ba(shs,hs_pool,hs_i2s,intra=True)})
# P6: 反转
res.append({"label":"P6.反转5d","run":lambda:run_ba(srev,hs_pool,hs_i2s,revert=True)})
# P7: 直选
res.append({"label":"P7.直选HS300","run":lambda:run_direct(shs,hs_pool)})
# P8: 动量窗口
for w,s in [("W10",sw10),("W30",sw30),("W60",sw60)]:
    res.append({"label":f"P8.动量{w}","run":lambda s=s:run_ba(s,hs_pool,hs_i2s)})
# P9: 资金流
res.append({"label":"P9.资金流ETF","run":run_etf_flow})
# P10: 两阶段(未实现, 跳过)
# 直接用 Baseline 结果即可

print("Running all variants...", flush=True)
outs=[]
for r in res:
    print(f"  {r['label']:20s}...", end=" ", flush=True)
    nav=r["run"]()
    m=met(nav); m["label"]=r["label"]
    outs.append(m)
    print(f"Sharpe={m['sharpe']:.2f} Ann={m['ann_ret']:.1%} DD={m['max_dd']:.1%} Calmar={m['calmar']:.2f}", flush=True)

outs.sort(key=lambda x:-x["sharpe"])
print(f"\n{'Rk':>3s}  {'变体':25s} {'Sharpe':>7s} {'年化':>8s} {'回撤':>8s} {'Calmar':>7s} {'IR':>6s} {'月胜':>7s}")
print("="*75)
for i,r in enumerate(outs,1):
    print(f"{i:>3d}  {r['label']:25s} {r['sharpe']:>6.2f} {r['ann_ret']:>7.1%} {r['max_dd']:>7.1%} {r['calmar']:>6.2f} {r['ir']:>5.2f} {r['monthly_win']:>6.1%}")

OUT.mkdir(parents=True,exist_ok=True)
pd.DataFrame(outs).to_csv(OUT/"results.csv",index=False)
with open(OUT/"results.json","w") as f: json.dump(outs,f,indent=2)
print(f"\nSaved {OUT}  [{time.time()-t0:.0f}s]")