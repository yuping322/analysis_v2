#!/usr/bin/env python3
"""并行测试 ETF 轮动 + Alpha 选股策略 (vs Baseline 和纯 ETF)。

对比方案：
  A. 纯 ETF Baseline (动量+vol)              ← benchmark
  B. ETF + Alpha (HS300 选股, 5/行业)
  C. ETF + Alpha + RSRS 择时
  D. ETF + Alpha + 钝化 RSRS
  E. ETF + Alpha + RSRS + 一阶导风控
"""
import json, time, warnings, sys
from pathlib import Path
import numpy as np, pandas as pd, duckdb

warnings.filterwarnings("ignore")
START, END = "2020-06-01", "2026-06-30"
COMM, SLIP = 0.0003, 0.001
TOP_N_ETF = 3
TOP_N_STOCK = 5
FREQ = "ME"
OUT = Path("output/etf_alpha_comparison")
t0 = time.time()
C = duckdb.connect()

CORE = {"510300.SH":"沪深300","510050.SH":"上证50","510500.SH":"中证500","512100.SH":"中证1000","159915.SZ":"创业板","512880.SH":"证券","512800.SH":"银行","512200.SH":"房地产","512690.SH":"酒","159928.SZ":"消费","512010.SH":"医药","512170.SH":"医疗","512760.SH":"芯片","512480.SH":"半导体","515700.SH":"新能源车","515030.SH":"新能源车2","515050.SH":"通信","159980.SZ":"有色","518880.SH":"黄金","513100.SH":"纳指","513500.SH":"标普500","513050.SH":"中概互联网","511010.SH":"国债","511220.SH":"城投债","511880.SH":"货币"}

# ETF → 行业映射(用于 ETF 选出的行业后,在 HS300 里选该行业股票)
ETF2IND = {
    "512010.SH":"医药生物","512170.SH":"医药生物","512690.SH":"食品饮料",
    "512760.SH":"电子","512480.SH":"电子","512880.SH":"非银金融","512800.SH":"银行",
    "512200.SH":"房地产","159928.SZ":"商贸零售","515700.SH":"汽车","515030.SH":"汽车",
    "515050.SH":"通信","159980.SZ":"有色金属",
}

# ── 1. 加载 ETF 数据 ──
cs = ",".join(repr(c) for c in CORE)
df = C.execute(f"""SELECT etf_code AS s, date AS d, close
    FROM read_parquet('data_cache/market_data/daily/etf_hist/**/*.parquet',union_by_name=True)
    WHERE etf_code IN ({cs}) AND date >= '{START}' AND date <= '{END}'""").fetchdf()
ec = df.drop_duplicates(["d","s"]).pivot(index="d",columns="s",values="close").sort_index().ffill()
ec.index = pd.to_datetime(ec.index)
print(f"ETF: {ec.shape} [{time.time()-t0:.0f}s]")

# ── 2. 加载 HS300 行业映射 ──
ind_df = pd.read_parquet("data_cache/temp/hs300_industry.parquet")
col = "industry_l1" if "industry_l1" in ind_df.columns else "industry"
ind_map = {k:v for k,v in zip(ind_df["symbol"], ind_df[col]) if pd.notna(v)}
print(f"HS300 行业: {len(ind_map)} stocks [{time.time()-t0:.1f}s]")

# ── 3. 加载 HS300 股票数据 ──
sym_str = ",".join(repr(s.upper()) for s in sorted(ind_map))
df = C.execute(f"""SELECT UPPER(symbol) AS symbol, date, close
    FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet',union_by_name=True)
    WHERE UPPER(symbol) IN ({sym_str}) AND date >= '{START}' AND date <= '{END}'""").fetchdf()
sc = df.drop_duplicates(["date","symbol"]).pivot(index="date",columns="symbol",values="close").sort_index().ffill()
sc.index = pd.to_datetime(sc.index)
print(f"Stock: {sc.shape} [{time.time()-t0:.1f}s]")

# 行业 → 股票池
ind2stocks = {}
for s, ind in ind_map.items():
    ind2stocks.setdefault(ind, []).append(s)
print(f"行业数: {len(ind2stocks)}")

# ── 4. 加载 HS300 指数(用于 RSRS 择时) ──
ix = C.execute(f"""SELECT index_code AS s, date AS d, high, low, close
    FROM read_parquet('data_cache/market_data/daily/index_daily/**/*.parquet',union_by_name=True)
    WHERE index_code='000300.SH' AND date >= '{START}' AND date <= '{END}'""").fetchdf()
idx = ix.set_index("d")[["high","low","close"]]
idx.index = pd.to_datetime(idx.index)
print(f"Index: {len(idx)} [{time.time()-t0:.1f}s]")

bn = ec["510300.SH"] / ec["510300.SH"].iloc[0]

# ── 5. 评分函数 ──
def rmom(arr):
    if len(arr) < 5: return np.nan
    y = np.log(arr)
    if np.any(~np.isfinite(y)): return np.nan
    x = np.arange(len(y))
    s, i = np.polyfit(x, y, 1)
    p = s*x + i
    r2 = 1 - np.sum((y-p)**2) / max(np.sum((y-np.mean(y))**2), 1e-10)
    return (np.exp(s*250)-1) * r2

def base_score(c, w=20):
    m = c.rolling(w).apply(rmom, raw=False).rank(axis=1, pct=True).fillna(0)
    v = np.log(c/c.shift(1)).rolling(20).std() * np.sqrt(252)
    v = v.rank(axis=1, pct=True).fillna(0)
    return 0.7*m + 0.3*v

def zz(s): return (s[-1]-np.mean(s))/max(np.std(s),1e-10)

def rsrs_sig(high, low, N=18, M=600, thr=0.7, dim=False):
    M_ = min(M, len(high)-N)
    if M_ < 10: return "KEEP"
    slopes = [np.polyfit(low[i:i+N], high[i:i+N], 1)[0] for i in range(M_)]
    s, i = np.polyfit(low[-N:], high[-N:], 1)
    r2 = 1 - np.sum((high[-N:]-(s*low[-N:]+i))**2) / max(np.sum((high[-N:]-np.mean(high[-N:]))**2), 1e-10)
    z = zz(np.array(slopes+[s])); v = z*r2
    return "SELL" if v < -thr else "BUY" if v > thr else "KEEP"

# ── 6. 预计算 ──
print("Computing scores...", end=" ", flush=True); t1=time.time()
es = base_score(ec)
ss = base_score(sc)
print(f"[{time.time()-t1:.1f}s]")

# 对齐 stock 到 ETF 日历
sc_a = sc.reindex(ec.index, method="ffill")
ss_a = ss.reindex(ec.index, method="ffill")
print(f"Aligned: {sc_a.shape}")

# ── 7. 回测引擎 ──
def metrics(nav, bn, lbl=""):
    r = nav.pct_change().dropna(); br = bn.pct_change().dropna()
    ci = r.index.intersection(br.index); r=r.loc[ci]
    a = nav.iloc[-1]/nav.iloc[0]-1; ar = (1+a)**(252/len(r))-1 if len(r)>0 else 0
    av = r.std()*np.sqrt(252) if len(r)>0 else 0; sp = ar/av if av>0 else 0
    cum = (1+r).cumprod(); dd = (cum-cum.cummax())/cum.cummax()
    mdd = dd.min() if len(dd)>0 else 0
    ca = ar/abs(mdd) if mdd<0 else 0
    ex = r-br.loc[ci]; ir = (ex.mean()*252)/(ex.std()*np.sqrt(252)) if ex.std()>0 else 0
    mn = (1+r).resample("ME").prod()-1
    return {"label":lbl,"ann_ret":ar,"sharpe":sp,"max_dd":mdd,"calmar":ca,"ir":ir,"monthly_win":float((mn>0).mean())}

def run_etf_only(use_rsrs=False, dim=False):
    """纯 ETF 轮动 (Baseline)"""
    dates = ec.index.tolist()
    nav = pd.Series(1.0, index=dates)
    rd = set(pd.date_range(dates[0], dates[-1], freq=FREQ).intersection(dates))
    pos = []
    for i, t in enumerate(dates):
        if i == 0: continue
        y = dates[i-1]
        if pos:
            dr = sum(w*(ec.loc[t,it]/ec.loc[y,it]-1) for it,w in pos)
            nav.iloc[i] = nav.iloc[i-1]*(1+dr)
        else: nav.iloc[i] = nav.iloc[i-1]
        if t in rd:
            if use_rsrs and y in idx.index:
                h=idx.loc[:y,"high"].values; l=idx.loc[:y,"low"].values
                if len(h) >= 618:
                    if rsrs_sig(h, l, dim=dim) == "SELL": pos=[]; continue
            picks = es.loc[y].dropna().sort_values(ascending=False).head(TOP_N_ETF).index.tolist()
            pos = [(e, 1.0/TOP_N_ETF) for e in picks] if picks else []
            nav.iloc[i] *= 1-(COMM*2+SLIP*2)
    return nav

def run_etf_alpha(use_rsrs=False, dim=False, use_deriv=False):
    """ETF → 行业 → HS300 选股"""
    dates = ec.index.tolist()
    nav = pd.Series(1.0, index=dates)
    rd = set(pd.date_range(dates[0], dates[-1], freq=FREQ).intersection(dates))
    pos = []; mhist = {}
    for i, t in enumerate(dates):
        if i == 0: continue
        y = dates[i-1]
        if pos:
            dr = 0.0
            for it, w in pos:
                if it in ec.columns:
                    vt = ec.loc[t,it]; vy = ec.loc[y,it]
                    if pd.notna(vt) and pd.notna(vy) and vy>0: dr += w*(vt/vy-1)
                else:
                    vt = sc_a.loc[t,it] if it in sc_a.columns else np.nan
                    vy = sc_a.loc[y,it] if it in sc_a.columns else np.nan
                    if pd.notna(vt) and pd.notna(vy) and vy>0: dr += w*(vt/vy-1)
            nav.iloc[i] = nav.iloc[i-1]*(1+dr)
        else: nav.iloc[i] = nav.iloc[i-1]
        if t in rd:
            # RSRS gate
            if use_rsrs and y in idx.index:
                h=idx.loc[:y,"high"].values; l=idx.loc[:y,"low"].values
                if len(h) >= 618:
                    if rsrs_sig(h, l, dim=dim) == "SELL": pos=[]; continue
            # Beta: 选 Top-3 ETF
            top_etfs = es.loc[y].dropna().sort_values(ascending=False).head(TOP_N_ETF).index.tolist()
            if not top_etfs: pos=[]; continue
            etf_w = 1.0 / len(top_etfs)
            # Bridge: ETF → 行业
            sector_w = {}
            for e in top_etfs:
                ind = ETF2IND.get(e)
                if ind and ind in ind2stocks:
                    sector_w[ind] = sector_w.get(ind, 0.0) + etf_w
            # 一阶导风控
            if use_deriv and top_etfs[0] in mhist and len(mhist[top_etfs[0]])>=2:
                if abs(mhist[top_etfs[0]][-1]-mhist[top_etfs[0]][-2]) > 19: pos=[]; continue
            # Alpha: 每个行业选 Top-5 股票
            new_pos = []
            for ind, sw in sector_w.items():
                cands = [s for s in ind2stocks[ind] if s in ss_a.columns]
                if not cands: continue
                ts = ss_a.loc[y, cands].dropna()
                if len(ts) == 0: continue
                top_stocks = ts.sort_values(ascending=False).head(TOP_N_STOCK).index.tolist()
                sw_each = sw / len(top_stocks)
                for s in top_stocks: new_pos.append((s, sw_each))
            # 兜底: 没选到股票, 用 ETF 本身
            if not new_pos: new_pos = [(e, etf_w) for e in top_etfs]
            pos = new_pos
            for e in top_etfs: mhist.setdefault(e, []).append(es.loc[y, e])
            nav.iloc[i] *= 1-(COMM*2+SLIP*2)
    return nav

# ── 8. 跑所有方案 ──
res = []
def go(lbl, nav):
    m = metrics(nav, bn, lbl)
    m["final_nav"] = float(nav.iloc[-1])
    res.append(m)
    print(f"  {lbl:35s}  Ann={m['ann_ret']:>7.1%}  Sharpe={m['sharpe']:>6.2f}  DD={m['max_dd']:>7.1%}  Calmar={m['calmar']:>6.2f}  IR={m['ir']:>5.2f}  nav={m['final_nav']:>6.2f}", flush=True)

print(f"\n{'='*100}")
print("Running all variants...")
print(f"{'='*100}")
go("A.纯ETF Baseline (动量+vol)", run_etf_only())
go("B.ETF + Alpha (HS300 选股)", run_etf_alpha())
go("C.ETF + Alpha + RSRS", run_etf_alpha(use_rsrs=True))
go("D.ETF + Alpha + 钝化RSRS", run_etf_alpha(use_rsrs=True, dim=True))
go("E.ETF + Alpha + RSRS + 一阶导", run_etf_alpha(use_rsrs=True, use_deriv=True))
go("F.纯ETF + RSRS (对比)", run_etf_only(use_rsrs=True))
go("G.纯ETF + 钝化RSRS (对比)", run_etf_only(use_rsrs=True, dim=True))

# ── 9. 输出 ──
res.sort(key=lambda x: -x["sharpe"])
print(f"\n{'='*100}")
print(f"{'Rk':>3s}  {'变体':35s} {'Sharpe':>7s} {'年化':>8s} {'回撤':>8s} {'Calmar':>7s} {'IR':>6s} {'月胜':>7s} {'终值':>7s}")
print(f"{'='*100}")
for i, r in enumerate(res, 1):
    print(f"{i:>3d}  {r['label']:35s} {r['sharpe']:>6.2f} {r['ann_ret']:>7.1%} {r['max_dd']:>7.1%} {r['calmar']:>6.2f} {r['ir']:>5.2f} {r['monthly_win']:>6.1%} {r['final_nav']:>6.2f}")
print(f"{'':>3s}  {'HS300基准':35s} {'':>24s} {(bn.iloc[-1]/bn.iloc[0])**(252/len(bn))-1:>7.1%}")
print(f"{'='*100}")

OUT.mkdir(parents=True, exist_ok=True)
pd.DataFrame(res).to_csv(OUT/"results.csv", index=False)
with open(OUT/"results.json","w") as f: json.dump(res, f, indent=2, default=str)
print(f"\nSaved to {OUT}  [{time.time()-t0:.0f}s]")