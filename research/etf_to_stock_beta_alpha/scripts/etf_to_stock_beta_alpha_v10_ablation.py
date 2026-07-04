"""v10: Beta factor ablation + best-Beta Alpha test.

Tests which ETF rotation factor(s) actually contribute to Alpha, then adds stock
selection on the best Beta foundation.

Key difference from v7/v8: uses V6's OLS-based risk_momentum (not simple ROC)
as the core momentum measure, and tests factor additions one-at-a-time to avoid
diluting the signal.

Beta factor configurations tested:
  1. mom_only:      risk_momentum(20d) only              — is momentum enough?
  2. mom+vol:       risk_momentum + low vol              — V6 baseline
  3. mom+vol+volr:  + volume ratio (20d)                 — capital flow signal
  4. mom+vol+pos:   + price position (52w % range)       — quality/trend proxy
  5. mom+vol+volr+pos:  all 4 factors equal-weight       — full multi-factor
  6. mom+momentum3: multi-window risk_momentum(10+20+60d)+vol  — multi-momentum

For the best Beta config, adds Alpha stock selection (with/without valuation).
"""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ── Parameters ──
START = "2020-06-01"
END = "2026-06-30"
COMM = 5e-4         # 5bps
SLIP = 1e-3         # 10bps
STAMP = 5e-4        # 5bps
BETA_TOP_N = 3
ALPHA_TOP_N = 5
BROAD_TOP_N = 20
CASH_ETF = "511880.SH"
CASH_THRESH = 0.3
OUT = Path("data_cache/temp/research/beta_alpha_v10_ablation")
OUT.mkdir(parents=True, exist_ok=True)
C = duckdb.connect()
t0 = time.time()

ETF_CODES = {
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
ETF2IND = {
    "512010.SH": "医药生物", "512170.SH": "医药生物",
    "512690.SH": "食品饮料", "512760.SH": "电子", "512480.SH": "电子",
    "512880.SH": "非银金融", "512800.SH": "银行", "512200.SH": "房地产",
    "159928.SZ": "商贸零售", "515700.SH": "汽车", "515030.SH": "汽车",
    "515050.SH": "通信", "159980.SZ": "有色金属",
}
BROAD_ETFS = {"510300.SH", "510050.SH", "510500.SH", "512100.SH", "159915.SZ", "588000.SH"}
FIXED_INCOME_ETFS = {"511010.SH", "511220.SH", "511880.SH"}

# Beta factor configurations: [mom_wt, vol_wt, volr_wt, pos_wt]
BETA_CONFIGS = [
    ("mom_only",       [1.0,  0,    0,    0]),
    ("mom+vol",        [0.7,  0.3,  0,    0]),       # V6 baseline
    ("mom+vol+volr",   [0.5,  0.25, 0.25, 0]),       # +volume
    ("mom+vol+pos",    [0.5,  0.25, 0,    0.25]),    # +position
    ("full_equal",     [0.25, 0.25, 0.25, 0.25]),    # all 4 equal
    ("mom+mom3+vol",   [0.5,  0.25, 0,    0]),       # multi-window variant
]
ALPHA_CONFIGS = [("alpha_noval", False), ("alpha_val", True)]

FOLDS = [
    ("2020-09-01","2021-02-28"), ("2021-03-01","2021-08-31"),
    ("2021-09-01","2022-02-28"), ("2022-03-01","2022-08-31"),
    ("2022-09-01","2023-02-28"), ("2023-03-01","2023-08-31"),
    ("2023-09-01","2024-02-29"), ("2024-03-01","2024-08-31"),
    ("2024-09-01","2025-02-28"), ("2025-03-01","2025-08-31"),
    ("2025-09-01","2026-02-28"), ("2026-03-01","2026-06-30"),
]


# ═══════════════════════════════════════════════════════════════════════════════
# Core Functions
# ═══════════════════════════════════════════════════════════════════════════════

def risk_momentum(arr):
    n = len(arr)
    if n < 5 or not np.all(np.isfinite(np.log(arr))):
        return np.nan
    logp = np.log(arr)
    x = np.arange(n, dtype=float)
    A = np.vstack([x, np.ones(n)]).T
    slope, _intercept = np.linalg.lstsq(A, logp, rcond=None)[0]
    pred = slope * x + _intercept
    ss_res = np.sum((logp - pred)**2)
    ss_tot = max(np.sum((logp - np.mean(logp))**2), 1e-10)
    r2 = 1.0 - ss_res / ss_tot
    return (np.exp(slope * 250) - 1.0) * max(r2, 0.0)


def compute_metrics(prices, bench=None):
    rets = prices.pct_change().dropna()
    if len(rets) < 5:
        return {"ann_ret": 0, "ann_vol": 0, "sharpe": 0, "max_dd": 0, "calmar": 0, "monthly_win": 0}
    ann_ret = (prices.iloc[-1]/prices.iloc[0])**(252.0/len(rets))-1.0
    ann_vol = rets.std()*np.sqrt(252.0)
    sharpe = ann_ret/ann_vol if ann_vol>0 else 0.0
    cum = (1.0+rets).cumprod()
    dd = (cum-cum.cummax())/cum.cummax()
    max_dd = dd.min()
    calmar = ann_ret/abs(max_dd) if max_dd<0 else 0.0
    monthly = rets.resample("ME").apply(lambda x: (1+x).prod()-1)
    r = {"ann_ret": round(ann_ret,6), "ann_vol": round(ann_vol,6), "sharpe": round(sharpe,6),
         "max_dd": round(max_dd,6), "calmar": round(calmar,6),
         "monthly_win": round(float((monthly>0).mean()),6)}
    if bench is not None:
        brets = bench.pct_change().dropna()
        common = rets.index.intersection(brets.index)
        excess = rets.loc[common]-brets.loc[common]
        ir_d = excess.std()*np.sqrt(250.0)
        r["ir"] = round((excess.mean()*250.0)/ir_d,6) if ir_d>0 and len(common)>5 else 0.0
        r["bench_ann"] = round((bench.iloc[-1]/bench.iloc[0])**(252.0/len(brets))-1.0,6)
    return r


def compute_volatility(df, w):
    return np.log(df/df.shift(1)).rolling(w).std()*np.sqrt(250)


def compute_price_position(df, w=252):
    lo, hi = df.rolling(w).min(), df.rolling(w).max()
    return (df-lo)/(hi-lo).replace(0, np.nan)


def compute_beta_scores(mom_r, vol_r, volr, pos, weights):
    score = weights[0]*mom_r
    if weights[1] > 0: score += weights[1]*vol_r
    if weights[2] > 0: score += weights[2]*volr
    if weights[3] > 0: score += weights[3]*pos
    return score


def run_pure_beta(ec, es, top_n=BETA_TOP_N):
    dates = ec.index.tolist()
    nav = pd.Series(1.0, index=dates, dtype=float)
    rebal = set(pd.date_range(dates[0], dates[-1], freq="ME").intersection(dates))
    cost_pct = COMM*2 + SLIP*2 + STAMP
    positions = []
    for i, today in enumerate(dates):
        if i == 0: continue
        yesterday = dates[i-1]
        if positions:
            dret = 0.0
            for item, wgt in positions:
                if today in ec.index and yesterday in ec.index:
                    py, pt = ec.loc[yesterday, item], ec.loc[today, item]
                    if pd.notna(py) and pd.notna(pt) and py > 0:
                        dret += wgt*(pt/py-1.0)
            nav.iloc[i] = nav.iloc[i-1]*(1.0+dret)
        if today in rebal:
            scr = es.loc[yesterday] if yesterday in es.index else es.loc[today]
            valid = scr.dropna()
            if len(valid)==0 or valid.iloc[0] < CASH_THRESH:
                positions = []
                continue
            best = valid.sort_values(ascending=False).head(top_n)
            positions = [(c, 1.0/len(best)) for c in best.index]
            nav.iloc[i] *= (1.0-cost_pct)
    return nav


def run_beta_alpha(ec, es, sc, ind2stocks, stk_mom, stk_vol, stk_volr, stk_qual, stk_val=None, use_val=False):
    dates = ec.index.tolist()
    nav = pd.Series(1.0, index=dates, dtype=float)
    rebal = set(pd.date_range(dates[0], dates[-1], freq="ME").intersection(dates))
    cost_pct = COMM*2 + SLIP*2 + STAMP
    cash_nav_s = cash_nav.reindex(dates, method="ffill")
    positions = []
    for i, today in enumerate(dates):
        if i == 0: continue
        yesterday = dates[i-1]
        if positions:
            dret = 0.0
            for item, wgt in positions:
                if item in ec.columns and today in ec.index and yesterday in ec.index:
                    py, pt = ec.loc[yesterday, item], ec.loc[today, item]
                    if pd.notna(py) and pd.notna(pt) and py>0: dret += wgt*(pt/py-1.0)
                elif item in sc.columns:
                    p_t, p_y = np.nan, np.nan
                    if today in sc.index: p_t = sc.loc[today, item]
                    if yesterday in sc.index: p_y = sc.loc[yesterday, item]
                    if pd.notna(p_y) and pd.notna(p_t) and p_y>0: dret += wgt*(p_t/p_y-1.0)
                elif item == CASH_ETF:
                    py, pt = cash_nav_s.loc[yesterday], cash_nav_s.loc[today]
                    if pd.notna(py) and pd.notna(pt) and py>0: dret += wgt*(pt/py-1.0)
            nav.iloc[i] = nav.iloc[i-1]*(1.0+dret)
        if today in rebal:
            scr = es.loc[yesterday] if yesterday in es.index else es.loc[today]
            valid = scr.dropna()
            if len(valid)==0 or valid.iloc[0] < CASH_THRESH:
                positions = [(CASH_ETF, 1.0)]
                nav.iloc[i] *= (1.0-cost_pct)
                continue
            top_etfs = valid.sort_values(ascending=False).head(BETA_TOP_N).index.tolist()
            sector_w = {}
            for etf in top_etfs:
                if etf in ETF2IND:
                    ind = ETF2IND[etf]
                    sector_w[ind] = sector_w.get(ind, 0.0) + 1.0/BETA_TOP_N
            new_positions = []
            for ind_name, sw in sector_w.items():
                stocks = ind2stocks.get(ind_name, [])
                if len(stocks) < 3:
                    for e,i in ETF2IND.items():
                        if i==ind_name: new_positions.append((e, sw)); break
                    continue
                if use_val and stk_val is not None:
                    sscore = (stk_mom+stk_vol+stk_volr+stk_qual+stk_val)/5
                else:
                    sscore = (stk_mom+stk_vol+stk_volr+stk_qual)/4
                avail = [s for s in stocks if s in sscore.columns]
                if not avail:
                    for e,i in ETF2IND.items():
                        if i==ind_name: new_positions.append((e, sw/len([ee for ee,ii in ETF2IND.items() if ii==ind_name]))); break
                    continue
                ts = sscore.loc[yesterday] if yesterday in sscore.index else sscore.iloc[-1]
                ranked = ts[avail].dropna().sort_values(ascending=False)
                picks = ranked.head(ALPHA_TOP_N).index.tolist() if len(ranked)>=ALPHA_TOP_N else ranked.index.tolist()
                if not picks:
                    for e,i in ETF2IND.items():
                        if i==ind_name: new_positions.append((e, sw)); break
                    continue
                pw = sw/len(picks)
                for s in picks: new_positions.append((s, pw))
            broad = [e for e in top_etfs if e in BROAD_ETFS]
            if broad:
                broad_w = len(broad)/BETA_TOP_N
                snap_dates = sorted(hs300_by_date.keys())
                closest = None
                for sd in snap_dates:
                    if sd <= str(today)[:10]: closest = sd
                pit_set = hs300_by_date.get(closest, set())
                avail = [s for s in pit_set if s in sc.columns]
                if len(avail) >= BROAD_TOP_N:
                    if use_val and stk_val is not None:
                        sscore = (stk_mom+stk_vol+stk_volr+stk_qual+stk_val)/5
                    else:
                        sscore = (stk_mom+stk_vol+stk_volr+stk_qual)/4
                    ts = sscore.loc[yesterday] if yesterday in sscore.index else sscore.iloc[-1]
                    ranked = ts[avail].dropna().sort_values(ascending=False)
                    picks = ranked.head(BROAD_TOP_N).index.tolist() if len(ranked)>=BROAD_TOP_N else ranked.index.tolist()
                    pw = broad_w/len(picks) if picks else 0
                    for s in picks: new_positions.append((s, pw))
                else:
                    for e in broad: new_positions.append((e, broad_w/len(broad)))
            if not new_positions:
                positions = [(CASH_ETF, 1.0)]
            else:
                positions = new_positions
            nav.iloc[i] *= (1.0-cost_pct)
    return nav


# ═══════════════════════════════════════════════════════════════════════════════
# Data Loading
# ═══════════════════════════════════════════════════════════════════════════════

print("="*60); print("V10: Beta Factor Ablation + Alpha Test"); print("="*60)

codes = list(ETF_CODES.keys())
clist = ", ".join(repr(c) for c in codes)
etf_df = C.execute(f"""
    SELECT etf_code, date::DATE AS date, close, volume
    FROM read_parquet('data_cache/market_data/daily/etf_hist/**/*.parquet', union_by_name=True)
    WHERE etf_code IN ({clist}) AND date>='{START}' AND date<='{END}'
""").fetchdf()
etf_close = etf_df.pivot(index="date", columns="etf_code", values="close").sort_index().astype(float)
etf_volume = etf_df.pivot(index="date", columns="etf_code", values="volume").sort_index().astype(float).fillna(0)
print(f"  ETF: {etf_close.shape} [{time.time()-t0:.0f}s]")

h300_snaps = C.execute("""
    SELECT DISTINCT date::DATE AS date
    FROM read_parquet('data_cache/market_data/snapshot/index_components/**/*.parquet', union_by_name=True)
    WHERE index_code='000300.SH' AND date>='2020-01-01' AND date<='2026-07-03' ORDER BY date
""").fetchdf()
hs300_by_date = {}
all_hs300 = set()
for sd in h300_snaps["date"]:
    ds = str(sd)[:10]
    syms = C.execute(f"""
        SELECT DISTINCT UPPER(symbol) AS symbol
        FROM read_parquet('data_cache/market_data/snapshot/index_components/**/*.parquet', union_by_name=True)
        WHERE index_code='000300.SH' AND date='{ds}'
    """).fetchdf()["symbol"].tolist()
    hs300_by_date[ds] = set(syms)
    all_hs300.update(syms)
all_hs300 = sorted(all_hs300)
print(f"  HS300 PIT: {len(hs300_by_date)} snapshots [{time.time()-t0:.0f}s]")

sc_list = []
for i in range(0, len(all_hs300), 200):
    chunk = all_hs300[i:i+200]
    cs = ", ".join(repr(s) for s in chunk)
    sc_list.append(C.execute(f"""
        SELECT UPPER(symbol) AS symbol, date::DATE AS date, close
        FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet', union_by_name=True)
        WHERE UPPER(symbol) IN ({cs}) AND date>='{START}' AND date<='{END}'
    """).fetchdf())
stock_close = pd.concat(sc_list).drop_duplicates(["date","symbol"]).pivot(
    index="date", columns="symbol", values="close").sort_index().astype(float)
good_s = [s for s in stock_close.columns if len(stock_close[s].dropna())>=250]
stock_close = stock_close[good_s]
print(f"  Stocks: {stock_close.shape} [{time.time()-t0:.0f}s]")

sv_list = []
for i in range(0, len(stock_close.columns), 200):
    chunk = list(stock_close.columns)[i:i+200]
    cs = ", ".join(repr(s) for s in chunk)
    sv_list.append(C.execute(f"""
        SELECT UPPER(symbol) AS symbol, date::DATE AS date, volume
        FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet', union_by_name=True)
        WHERE UPPER(symbol) IN ({cs}) AND date>='{START}' AND date<='{END}'
    """).fetchdf())
stock_volume = pd.concat(sv_list).drop_duplicates(["date","symbol"]).pivot(
    index="date", columns="symbol", values="volume").sort_index().astype(float).fillna(0)
stock_volume = stock_volume.reindex(columns=stock_close.columns).fillna(0)

val_list = []
for i in range(0, len(stock_close.columns), 200):
    chunk = list(stock_close.columns)[i:i+200]
    cs = ", ".join(repr(s) for s in chunk)
    val_list.append(C.execute(f"""
        SELECT UPPER(symbol) AS symbol, date::DATE AS date,
               pb_ratio, pe_ratio, market_cap, dv_ttm
        FROM read_parquet('data_cache/market_data/daily/stock_valuation/**/*.parquet', union_by_name=True)
        WHERE UPPER(symbol) IN ({cs}) AND date>='{START}' AND date<='{END}'
    """).fetchdf())
val_df = pd.concat(val_list).drop_duplicates(["date","symbol"])
val_panels = {}
for col in ['pb_ratio','pe_ratio','market_cap','dv_ttm']:
    p = val_df.pivot(index="date", columns="symbol", values=col).sort_index().astype(float)
    p = p.reindex(stock_close.index, method="ffill").reindex(columns=stock_close.columns)
    val_panels[col] = p
print(f"  Valuation: {val_panels['pb_ratio'].shape} [{time.time()-t0:.0f}s]")

bench = C.execute(f"""
    SELECT date::DATE AS date, close
    FROM read_parquet('data_cache/market_data/daily/etf_hist/**/*.parquet', union_by_name=True)
    WHERE etf_code='510300.SH' AND date>='{START}' AND date<='2026-07-02'
""").fetchdf()
bench_nav = bench.drop_duplicates("date").set_index("date")["close"].sort_index()
bench_nav /= bench_nav.iloc[0]

cash = C.execute(f"""
    SELECT date::DATE AS date, close
    FROM read_parquet('data_cache/market_data/daily/etf_hist/**/*.parquet', union_by_name=True)
    WHERE etf_code='{CASH_ETF}' AND date>='{START}' AND date<='{END}'
""").fetchdf()
cash_nav = cash.drop_duplicates("date").set_index("date")["close"].sort_index()
cash_nav /= cash_nav.iloc[0]
print(f"  Data loaded: {time.time()-t0:.0f}s", flush=True)


# ═══════════════════════════════════════════════════════════════════════════════
# Factor Panels
# ═══════════════════════════════════════════════════════════════════════════════

print("  Computing factors...", flush=True)
# ETF factors
etf_mom = etf_close.rolling(20).apply(risk_momentum, raw=False).rank(axis=1, pct=True)
etf_vol = compute_volatility(etf_close, 20).rank(axis=1, pct=True, ascending=False)
etf_volr = (etf_volume/etf_volume.rolling(20).mean()).rank(axis=1, pct=True)
etf_pos = compute_price_position(etf_close, 252).rank(axis=1, pct=True)

# Multi-window momentum for config 6
etf_mom10 = etf_close.rolling(10).apply(risk_momentum, raw=False).rank(axis=1, pct=True)
etf_mom20 = etf_mom.copy()
etf_mom60 = etf_close.rolling(60).apply(risk_momentum, raw=False).rank(axis=1, pct=True)
etf_mom3 = ((etf_mom10+etf_mom20+etf_mom60)/3).rank(axis=1, pct=True)

# Stock factors
stk_mom = stock_close.rolling(20).apply(risk_momentum, raw=False).rank(axis=1, pct=True).fillna(0.5)
stk_vol = compute_volatility(stock_close, 20).rank(axis=1, pct=True, ascending=False).fillna(0.5)
stk_volr = (stock_volume/stock_volume.rolling(20).mean()).rank(axis=1, pct=True).fillna(0.5)
stk_pos = compute_price_position(stock_close, 252).rank(axis=1, pct=True).fillna(0.5)
stk_qual = (stock_close/stock_close.rolling(200).mean()).rank(axis=1, pct=True).fillna(0.5)

# Valuation composite
pb_r = val_panels['pb_ratio'].ffill().rank(axis=1, pct=True, ascending=False).fillna(0.5)
mc_r = val_panels['market_cap'].ffill().rank(axis=1, pct=True, ascending=False).fillna(0.5)
dv_r = val_panels['dv_ttm'].ffill().rank(axis=1, pct=True).fillna(0.5)
pe_med = val_panels['pe_ratio'].ffill().median(axis=1)
pe_dev = (val_panels['pe_ratio'].ffill()-pe_med.values[:,None]).abs()
pe_r = pe_dev.rank(axis=1, pct=True, ascending=False).fillna(0.5)
stk_val = ((pb_r+mc_r+dv_r+pe_r)/4).reindex(columns=stock_close.columns)
print(f"  Factors done: {time.time()-t0:.0f}s", flush=True)


# ═══════════════════════════════════════════════════════════════════════════════
# Industry mapping
# ═══════════════════════════════════════════════════════════════════════════════

ind_df = pd.read_parquet("research/etf_to_stock_beta_alpha/data/hs300_industry.parquet")
ind2stocks = {}
for _, row in ind_df.iterrows():
    sym = str(row.get("symbol","")).upper().strip()
    ind = str(row.get("industry",""))
    if sym and ind: ind2stocks.setdefault(ind, []).append(sym)
for ind in list(ind2stocks.keys()):
    ind2stocks[ind] = [s for s in ind2stocks[ind] if s in stock_close.columns]


# ═══════════════════════════════════════════════════════════════════════════════
# Phase 1: Beta Ablation
# ═══════════════════════════════════════════════════════════════════════════════

print("\n"+"="*60); print("Phase 1: Beta Ablation"); print("="*60, flush=True)

beta_results = {}
for cfg_name, weights in BETA_CONFIGS:
    scores = compute_beta_scores(etf_mom, etf_vol, etf_volr, etf_pos, weights)
    if cfg_name == "mom+mom3+vol":
        scores = 0.5*etf_mom3 + 0.25*etf_vol

    oos_rets = []
    fold_data = []
    for fi, (fs, fe) in enumerate(FOLDS):
        ec_fold = etf_close.loc[fs:fe].copy()
        es_fold = scores.loc[fs:fe].copy()
        if len(ec_fold) < 20: continue
        nav = run_pure_beta(ec_fold, es_fold)
        if len(nav) <= 1: continue
        m = compute_metrics(nav, bench_nav.loc[fs:fe])
        fold_data.append({"fold": fi+1, "period": f"{fs}->{fe}",
                          "ann_ret": m["ann_ret"], "sharpe": m["sharpe"],
                          "max_dd": m["max_dd"], "ir": m.get("ir",0)})
        dr = nav.pct_change().dropna()
        oos_rets.append(pd.DataFrame({"date": dr.index, "ret": dr.values}))
    if oos_rets:
        cb = pd.concat(oos_rets).sort_values("date")
        oos_nav = (1+cb["ret"]).cumprod(); oos_nav.index = cb["date"]
        agg = compute_metrics(oos_nav, bench_nav.loc[cb["date"].min():cb["date"].max()])
        beta_results[cfg_name] = {"agg": agg, "folds": fold_data}
        print(f"  {cfg_name:<20} Sharpe={agg['sharpe']:.2f} AnnRet={agg['ann_ret']:.2%} "
              f"MaxDD={agg['max_dd']:.2%}", flush=True)

best_beta = max(beta_results, key=lambda k: beta_results[k]["agg"]["sharpe"])
print(f"  Best Beta: {best_beta} (Sharpe={beta_results[best_beta]['agg']['sharpe']:.2f})", flush=True)


# ═══════════════════════════════════════════════════════════════════════════════
# Phase 2: Best Beta + Alpha
# ═══════════════════════════════════════════════════════════════════════════════

print("\n"+"="*60); print("Phase 2: Best Beta + Alpha"); print("="*60, flush=True)

best_w = [w for n,w in BETA_CONFIGS if n==best_beta][0]
beta_scores = compute_beta_scores(etf_mom, etf_vol, etf_volr, etf_pos, best_w)
if best_beta == "mom+mom3+vol":
    beta_scores = 0.5*etf_mom3 + 0.25*etf_vol

alpha_results = {}
for alpha_name, use_val in ALPHA_CONFIGS:
    oos_rets = []
    fold_data = []
    for fi, (fs, fe) in enumerate(FOLDS):
        ec_fold = etf_close.loc[fs:fe].copy()
        es_fold = beta_scores.loc[fs:fe].copy()
        sc_fold = stock_close.loc[fs:fe].copy()
        if len(ec_fold) < 20: continue
        nav = run_beta_alpha(ec_fold, es_fold, sc_fold, ind2stocks,
                             stk_mom, stk_vol, stk_volr, stk_qual,
                             stk_val=stk_val, use_val=use_val)
        if len(nav) <= 1: continue
        m = compute_metrics(nav, bench_nav.loc[fs:fe])
        fold_data.append({"fold": fi+1, "period": f"{fs}->{fe}",
                          "ann_ret": m["ann_ret"], "sharpe": m["sharpe"],
                          "max_dd": m["max_dd"], "ir": m.get("ir",0)})
        dr = nav.pct_change().dropna()
        oos_rets.append(pd.DataFrame({"date": dr.index, "ret": dr.values}))
    if oos_rets:
        cb = pd.concat(oos_rets).sort_values("date")
        oos_nav = (1+cb["ret"]).cumprod(); oos_nav.index = cb["date"]
        agg = compute_metrics(oos_nav, bench_nav.loc[cb["date"].min():cb["date"].max()])
        alpha_results[alpha_name] = {"agg": agg, "folds": fold_data}
        print(f"  {alpha_name:<20} Sharpe={agg['sharpe']:.2f} AnnRet={agg['ann_ret']:.2%} "
              f"MaxDD={agg['max_dd']:.2%}", flush=True)


# ═══════════════════════════════════════════════════════════════════════════════
# Summary
# ═══════════════════════════════════════════════════════════════════════════════

print("\n"+"="*60); print("SUMMARY"); print("="*60, flush=True)
bm_m = compute_metrics(bench_nav)

print(f"\n{'Config':<25} {'AnnRet':>8} {'Sharpe':>7} {'MaxDD':>8} {'Calmar':>7} {'IR':>7}")
print(f"{'-'*62}")
for cfg in sorted(beta_results):
    a = beta_results[cfg]["agg"]
    print(f"Beta: {cfg:<18} {a['ann_ret']:>7.2%} {a['sharpe']:>7.2f} {a['max_dd']:>7.2%} "
          f"{a['calmar']:>7.2f} {a.get('ir',0):>7.2f}")
for cfg in sorted(alpha_results):
    a = alpha_results[cfg]["agg"]
    print(f"Alpha: {cfg:<18} {a['ann_ret']:>7.2%} {a['sharpe']:>7.2f} {a['max_dd']:>7.2%} "
          f"{a['calmar']:>7.2f} {a.get('ir',0):>7.2f}")

# Also run pure Beta with best config for comparison
print(f"\n  Best Beta config vs Alpha:")
print(f"  {' ':<18} {'AnnRet':>8} {'Sharpe':>7} {'MaxDD':>8}")
ba = beta_results[best_beta]["agg"]
print(f"  {best_beta+' (Beta only)':<18} {ba['ann_ret']:>7.2%} {ba['sharpe']:>7.2f} {ba['max_dd']:>7.2%}")
for cfg in sorted(alpha_results):
    a = alpha_results[cfg]["agg"]
    print(f"  {cfg+' (Beta+Alpha)':<18} {a['ann_ret']:>7.2%} {a['sharpe']:>7.2f} {a['max_dd']:>7.2%}")
print(f"  {'HS300':<18} {bm_m['ann_ret']:>7.2%} {bm_m['sharpe']:>7.2f} {bm_m['max_dd']:>7.2%}")

# Save
result = {
    "beta": {k: {"oos_aggregated": v["agg"], "folds": v["folds"]} for k,v in beta_results.items()},
    "alpha": {k: {"oos_aggregated": v["agg"], "folds": v["folds"]} for k,v in alpha_results.items()},
    "best_beta": best_beta,
    "benchmark": {"ann_ret": bm_m["ann_ret"], "sharpe": bm_m["sharpe"], "max_dd": bm_m["max_dd"]},
}
with open(OUT / "result.json", "w") as f:
    json.dump(result, f, indent=2, ensure_ascii=False)
print(f"\n  Time: {time.time()-t0:.0f}s")
print(f"  Results: {OUT}/result.json")
