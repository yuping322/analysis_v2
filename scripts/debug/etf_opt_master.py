"""并行测试所有 8 个优化点，批量输出对比表。"""
import json, time, warnings, sys
from pathlib import Path
import numpy as np, pandas as pd, duckdb
warnings.filterwarnings("ignore")

START, END = "2020-06-01", "2026-06-30"
COMM, SLIP = 0.0005, 0.001
OUT = Path("output/etf_opt_master")
t0 = time.time()
C = duckdb.connect()

CORE = {"510300.SH":"沪深300","510050.SH":"上证50","510500.SH":"中证500","512100.SH":"中证1000","159915.SZ":"创业板","512880.SH":"证券","512800.SH":"银行","512200.SH":"房地产","512690.SH":"酒","159928.SZ":"消费","512010.SH":"医药","512170.SH":"医疗","512760.SH":"芯片","512480.SH":"半导体","515700.SH":"新能源车","515030.SH":"新能源车2","515050.SH":"通信","159980.SZ":"有色","518880.SH":"黄金","513100.SH":"纳指","513500.SH":"标普500","513050.SH":"中概互联网","511010.SH":"国债","511220.SH":"城投债","511880.SH":"货币"}
ETF2IND = {"512010.SH":"医药生物","512170.SH":"医药生物","512690.SH":"食品饮料","512760.SH":"电子","512480.SH":"电子","512880.SH":"非银金融","512800.SH":"银行","512200.SH":"房地产","159928.SZ":"商贸零售","515700.SH":"汽车","515030.SH":"汽车","515050.SH":"通信","159980.SZ":"有色金属"}

cs = ",".join(repr(c) for c in CORE)
df = C.execute(f"""SELECT etf_code AS s,date AS d,close FROM read_parquet('data_cache/market_data/daily/etf_hist/**/*.parquet',union_by_name=True) WHERE etf_code IN ({cs}) AND date>='{START}' AND date<='{END}'""").fetchdf()
ec = df.drop_duplicates(["d","s"]).pivot(index="d",columns="s",values="close").sort_index().ffill()
ec.index = pd.to_datetime(ec.index)
bn = ec["510300.SH"] / ec["510300.SH"].iloc[0]
print(f"ETF: {ec.shape} [{time.time()-t0:.0f}s]")

ind_df = pd.read_parquet("data_cache/temp/hs300_industry.parquet")
im = {k:v for k,v in zip(ind_df["symbol"],ind_df["industry_l1"]) if pd.notna(v)}

# ZZ500 行业分类
import os
zz5_cache = "data_cache/temp/zz500_industry.parquet"
if os.path.exists(zz5_cache):
    zz5_ind = pd.read_parquet(zz5_cache)
else:
    from analysis_v2.core.symbols import get_stock_pool
    from analysis_v2.data.tushare_adapter import TushareDataSource
    zz5_syms = get_stock_pool("ZZ500", date="2026-07-03")
    ds = TushareDataSource()
    zz5_ind = ds.get_industry_classification(zz5_syms)
    zz5_ind.to_parquet(zz5_cache)
zz5_im = {k:v for k,v in zip(zz5_ind["symbol"], zz5_ind["industry_l1"]) if pd.notna(v)}

ss = ",".join(repr(s.upper()) for s in sorted(set(im)|set(zz5_im)))
df = C.execute(f"""SELECT UPPER(symbol) AS s,date AS d,close FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet',union_by_name=True) WHERE UPPER(symbol) IN ({ss}) AND date>='{START}' AND date<='{END}'""").fetchdf()
sc = df.drop_duplicates(["d","s"]).pivot(index="d",columns="s",values="close").sort_index().ffill().reindex(ec.index,method="ffill")
sc.index = pd.to_datetime(sc.index)
print(f"Stock: {sc.shape} [{time.time()-t0:.1f}s]")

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
    v=v*np.sqrt(252)
    v=v.rank(axis=1,pct=True).fillna(0)
    return 0.7*m+0.3*v

t1=time.time()
es=scr(ec[[c for c in CORE if c in ec.columns]])
sc_hs300=sc[[c for c in im if c in sc.columns]]
sc_hs300_s=scr(sc_hs300)
sc_zz5=sc[[c for c in zz5_im if c in sc.columns]]
sc_zz5_s=scr(sc_zz5)
print(f"Scores [{time.time()-t1:.1f}s]")

i2s={}
for s,i in im.items(): i2s.setdefault(i,[]).append(s)
zz5_i2s={}
for s,i in zz5_im.items(): zz5_i2s.setdefault(i,[]).append(s)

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

# 基础回测引擎 (ETF->行业->选股)
def run_ba(sc_panel, sc_scores, i2s_map, stop_loss=None, weekly=False, top_n=5, rev=False, intra_rank=False):
    """通用 Beta+Alpha 回测引擎"""
    dates=ec.index.tolist(); n=pd.Series(1.0,index=dates)
    rd=set(pd.date_range(dates[0],dates[-1],freq="W-FRI" if weekly else "ME").intersection(dates))
    rd_etf=set(pd.date_range(dates[0],dates[-1],freq="ME").intersection(dates))
    pos=[]; last_picks={}
    for i,t in enumerate(dates):
        if i==0: continue
        y=dates[i-1]
        if pos:
            dr=0; new_pos=[]
            for it,w in pos:
                if it in ec.columns:
                    dr+=w*(ec.loc[t,it]/ec.loc[y,it]-1)
                    new_pos.append((it,w))
                elif it in sc_panel.columns:
                    vt=sc_panel.loc[t,it]; vy=sc_panel.loc[y,it]
                    if pd.notna(vt) and pd.notna(vy) and vy>0:
                        # 止损
                        if stop_loss:
                            avg_cost=last_picks.get(it,vy)
                            if vt/avg_cost-1 < -stop_loss:
                                continue  # 砍掉该股
                        dr+=w*(vt/vy-1)
                        new_pos.append((it,w))
                    else: continue
            pos=new_pos
            n.iloc[i]=n.iloc[i-1]*(1+dr)
        else: n.iloc[i]=n.iloc[i-1]
        # 调仓
        rebal_dates=rd if weekly else rd_etf
        if t in rebal_dates:
            # ETF 层 (仅每月)
            if t in rd_etf:
                pk=es.loc[y].dropna().sort_values(ascending=False).head(3).index.tolist()
                etf_w=1/3 if pk else 0
                if pk:
                    sw={}; etf_top=pk
                    for e in pk:
                        ind=ETF2IND.get(e)
                        if ind and ind in i2s_map: sw[ind]=sw.get(ind,0)+etf_w
                else: sw={}; etf_top=[]
            else: sw=sw if 'sw' in dir() else {}; etf_top=etf_top if 'etf_top' in dir() else []
            # Alpha 选股
            new_pos=[]
            if t in rd_etf and pk:
                last_picks={}
                for ind,ww in sw.items():
                    cand=[s for s in i2s_map[ind] if s in sc_panel.columns]
                    if not cand: continue
                    ts=sc_scores.loc[y,cand].dropna()
                    if rev: ts=-ts  # 反转 = 取最低分
                    if intra_rank:
                        # 行业内标准化
                        ts=(ts-ts.mean())/max(ts.std(),1e-10)
                    if len(ts)==0: continue
                    top=ts.sort_values(ascending=False).head(top_n).index.tolist()
                    for s in top: last_picks[s]=sc_panel.loc[y,s]; new_pos.append((s,ww/len(top)))
                if not new_pos: new_pos=[(e,etf_w) for e in pk]
            elif t not in rd_etf and sw:
                # 周度 = 保持行业权重不变, 重新选股
                for ind,ww in sw.items():
                    cand=[s for s in i2s_map[ind] if s in sc_panel.columns]
                    if not cand: continue
                    ts=sc_scores.loc[y,cand].dropna()
                    if rev: ts=-ts
                    if intra_rank: ts=(ts-ts.mean())/max(ts.std(),1e-10)
                    if len(ts)==0: continue
                    top=ts.sort_values(ascending=False).head(top_n).index.tolist()
                    for s in top: last_picks[s]=sc_panel.loc[y,s]; new_pos.append((s,ww/len(top)))
            pos=new_pos
            n.iloc[i]*=1-(COMM*2+SLIP*2)
    return n

def run_direct(scores, close):
    """直选: 无 ETF 层, 直接 HS300 动量选股"""
    dates=close.index.tolist(); n=pd.Series(1.0,index=dates)
    rd=set(pd.date_range(dates[0],dates[-1],freq="ME").intersection(dates))
    pos=[]
    for i,t in enumerate(dates):
        if i==0: continue
        y=dates[i-1]
        if pos:
            dr=sum(w*(close.loc[t,it]/close.loc[y,it]-1) for it,w in pos)
            n.iloc[i]=n.iloc[i-1]*(1+dr)
        else: n.iloc[i]=n.iloc[i-1]
        if t in rd:
            pk=scores.loc[y].dropna().sort_values(ascending=False).head(10).index.tolist()
            if pk: pos=[(e,1/len(pk)) for e in pk]
            else: pos=[]
            n.iloc[i]*=1-(COMM*2+SLIP*2)
    return n

# ─── 运行所有变体 ───
res=[]
def go(lbl,nav): m=met(nav);m["label"]=lbl;res.append(m);print(f"  {lbl:40s} Sharpe={m['sharpe']:.2f} Ann={m['ann_ret']:.1%} DD={m['max_dd']:.1%} Calmar={m['calmar']:.2f}",flush=True)

print("Running...")

# Baseline: ETF+Alpha HS300 Top-5
go("0.Baseline ETF+Alpha(HS300)", run_ba(sc_hs300, sc_hs300_s, i2s))

# P1: 止损 10%/15%/20%
for sl in [0.10,0.15,0.20]:
    go(f"P1a.止损{sl:.0%}", run_ba(sc_hs300,sc_hs300_s,i2s,stop_loss=sl))

# P2: CSI500
go("P2a.CSI500池", run_ba(sc_zz5,sc_zz5_s,zz5_i2s))

# P3: top_n_stock 扫描
for tn in [3,10,15,20,30]:
    go(f"P3a.Top-{tn}选股", run_ba(sc_hs300,sc_hs300_s,i2s,top_n=tn))

# P4: 周度调仓
go("P4a.周度选股", run_ba(sc_hs300,sc_hs300_s,i2s,weekly=True))

# P5: 行业内排名
go("P5a.行业内排名", run_ba(sc_hs300,sc_hs300_s,i2s,intra_rank=True))

# P6: 反转因子
go("P6a.反转因子(RSI低)", run_ba(sc_hs300,sc_hs300_s,i2s,rev=True))

# P7: 直选 HS300
go("P7a.直选HS300动量", run_direct(sc_hs300_s, sc_hs300))

# P8: 动量窗口
for w in [10,30,40,60]:
    ts=scr(sc_hs300,w=w)
    go(f"P8a.动量W{w}", run_ba(sc_hs300,ts,i2s))

# ─── 汇总 ───
res.sort(key=lambda x:-x["sharpe"])
print(f"\n{'Rk':>3s}  {'变体':40s} {'Sharpe':>7s} {'年化':>8s} {'回撤':>8s} {'Calmar':>7s} {'IR':>6s} {'月胜':>7s}")
print("="*90)
for i,r in enumerate(res,1):
    short=r['label'][:40]
    print(f"{i:>3d}  {short:40s} {r['sharpe']:>6.2f} {r['ann_ret']:>7.1%} {r['max_dd']:>7.1%} {r['calmar']:>6.2f} {r['ir']:>5.2f} {r['monthly_win']:>6.1%}")

OUT.mkdir(parents=True,exist_ok=True)
pd.DataFrame(res).to_csv(OUT/"master.csv",index=False)
with open(OUT/"master.json","w") as f: json.dump(res,f,indent=2)
print(f"\nSaved {OUT}  [{time.time()-t0:.0f}s]")