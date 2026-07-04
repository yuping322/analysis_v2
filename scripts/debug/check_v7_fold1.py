"""Debug V7 Beta+Alpha Fold 1: trace every rebalance decision."""
from __future__ import annotations
import time, warnings, sys
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.etf_to_stock_beta_alpha.scripts.etf_to_stock_beta_alpha_v7_multifactor import (
    ETF_CODES, ETF2IND, BROAD_ETFS, FIXED_INCOME_ETFS, CASH_ETF,
    compute_multifactor_beta_scores, compute_multifactor_alpha_scores,
    run_beta_alpha, run_pure_beta, compute_metrics,
    START, END, BETA_TOP_N, ALPHA_TOP_N, BROAD_TOP_N,
)

C = duckdb.connect()
t0 = time.time()
codes_str = ", ".join(repr(c) for c in ETF_CODES)

# Load data (same as v7)
print("Loading data...", flush=True)
df = C.execute(f"""
    SELECT etf_code AS symbol, date::DATE AS date, close
    FROM read_parquet('data_cache/market_data/daily/etf_hist/**/*.parquet', union_by_name=True)
    WHERE etf_code IN ({codes_str}) AND date >= '{START}' AND date <= '{END}'
""").fetchdf()
etf_close = df.drop_duplicates(["date","symbol"]).pivot(index="date", columns="symbol", values="close").sort_index().astype(float)

dfv = C.execute(f"""
    SELECT etf_code AS symbol, date::DATE AS date, volume
    FROM read_parquet('data_cache/market_data/daily/etf_hist/**/*.parquet', union_by_name=True)
    WHERE etf_code IN ({codes_str}) AND date >= '{START}' AND date <= '{END}'
""").fetchdf()
etf_volume = dfv.drop_duplicates(["date","symbol"]).pivot(index="date", columns="symbol", values="volume").sort_index().astype(float).fillna(0)

hs300_snaps = C.execute("""
    SELECT DISTINCT date::DATE AS date
    FROM read_parquet('data_cache/market_data/snapshot/index_components/**/*.parquet', union_by_name=True)
    WHERE index_code = '000300.SH' AND date >= '2020-01-01' AND date <= '2026-07-03'
    ORDER BY date
""").fetchdf()
all_hs300_syms: set[str] = set()
hs300_by_date = {}
for snap_date in hs300_snaps["date"]:
    ds = str(snap_date)[:10]
    syms = C.execute(f"""SELECT DISTINCT UPPER(symbol) AS symbol FROM read_parquet('data_cache/market_data/snapshot/index_components/**/*.parquet', union_by_name=True) WHERE index_code = '000300.SH' AND date = '{ds}'""").fetchdf()["symbol"].tolist()
    hs300_by_date[ds] = set(syms)
    all_hs300_syms.update(syms)
all_hs300_syms = sorted(all_hs300_syms)
print(f"  HS300: {len(hs300_by_date)} snapshots, {len(all_hs300_syms)} unique stocks [{time.time()-t0:.0f}s]", flush=True)

inds = C.execute("""SELECT UPPER(symbol) AS symbol, industry_l1 FROM read_parquet('data_cache/market_data/meta/industry/**/*.parquet', union_by_name=True)""").fetchdf()
ind_map = {}
for _, r in inds.iterrows():
    s = str(r["symbol"]).upper()
    if s in all_hs300_syms:
        ind_map[s] = str(r["industry_l1"])
ind2stocks = {}
for s, ind in ind_map.items():
    ind2stocks.setdefault(ind, []).append(s)

stock_list = []
for i in range(0, len(all_hs300_syms), 200):
    chunk = all_hs300_syms[i:i+200]
    cs = ", ".join(repr(s) for s in chunk)
    stock_list.append(C.execute(f"""SELECT UPPER(symbol) AS symbol, date::DATE AS date, close FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet', union_by_name=True) WHERE UPPER(symbol) IN ({cs}) AND date >= '{START}' AND date <= '{END}'""").fetchdf())
stock_close = pd.concat(stock_list).drop_duplicates(["date","symbol"]).pivot(index="date", columns="symbol", values="close").sort_index().astype(float)
good = []
for s in stock_close.columns:
    if len(stock_close[s].dropna()) >= 250:
        good.append(s)
stock_close = stock_close[good]
print(f"  Stocks: {len(good)} [{time.time()-t0:.0f}s]", flush=True)

stock_vol_list = []
for i in range(0, len(stock_close.columns), 200):
    chunk = list(stock_close.columns)[i:i+200]
    cs = ", ".join(repr(s) for s in chunk)
    stock_vol_list.append(C.execute(f"""SELECT UPPER(symbol) AS symbol, date::DATE AS date, volume FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet', union_by_name=True) WHERE UPPER(symbol) IN ({cs}) AND date >= '{START}' AND date <= '{END}'""").fetchdf())
sv = pd.concat(stock_vol_list).drop_duplicates(["date","symbol"]).pivot(index="date", columns="symbol", values="volume").sort_index().astype(float).fillna(0)
# Reindex stock data to align with ETF dates
stock_close = stock_close.reindex(etf_close.index, method="ffill")

# Compute scores
print("Computing scores...", flush=True)
etf_scores = compute_multifactor_beta_scores(etf_close, etf_volume)
stock_scores = compute_multifactor_alpha_scores(stock_close)
stock_scores = stock_scores.reindex(etf_close.index, method="ffill")

# Fold 1: 2023-01-01 → 2023-06-30
fs, fe = "2023-01-01", "2023-06-30"
print(f"\nFold 1 ({fs} → {fe}): Tracing Beta+Alpha...", flush=True)

ec = etf_close.loc[fs:fe]
es = etf_scores.loc[fs:fe]
sc = stock_close.loc[fs:fe]
ss = stock_scores.loc[fs:fe]

bench = etf_close["510300.SH"].loc[fs:fe]
bench_ret = (bench.iloc[-1] / bench.iloc[0]) ** (252 / max(len(bench.pct_change().dropna()), 1)) - 1

# Manual rebalance trace
dates = ec.index.tolist()
rebal_dates = set(pd.date_range(dates[0], dates[-1], freq="ME").intersection(dates))
nav = pd.Series(1.0, index=dates, dtype=float)
rebal_log = []

positions = []
for i, today in enumerate(dates):
    if i == 0:
        continue
    yesterday = dates[i-1]
    
    # Returns from existing positions
    if positions:
        dret = 0.0
        items_str = []
        for item, weight in positions:
            items_str.append(f"{item}={weight:.2%}")
            if item in etf_close.columns:
                p_t = ec.loc[today, item] if today in ec.index else np.nan
                p_y = ec.loc[yesterday, item] if yesterday in ec.index else np.nan
            else:
                p_t = sc.loc[today, item] if today in sc.index else np.nan
                p_y = sc.loc[yesterday, item] if yesterday in sc.index else np.nan
            if pd.notna(p_t) and pd.notna(p_y) and p_y > 0:
                dret += weight * (p_t / p_y - 1.0)
        nav.iloc[i] = nav.iloc[i-1] * (1 + dret)
    else:
        nav.iloc[i] = nav.iloc[i-1]
    
    if today not in rebal_dates:
        continue
    
    # Rebalance
    scores_t = es.loc[yesterday]
    valid = scores_t.dropna()
    if len(valid) == 0:
        positions = [(CASH_ETF, 1.0)]
        continue
    
    top_etfs = valid.sort_values(ascending=False).head(3)
    etf_scores_detail = ", ".join(f"{c}={s:.3f}" for c, s in top_etfs.items())
    
    selected_stocks = []
    for etf_code in top_etfs.index:
        if etf_code in BROAD_ETFS:
            if yesterday in ss.index:
                all_scores_t = ss.loc[yesterday].dropna().sort_values(ascending=False)
                for sym in all_scores_t.index:
                    if sym not in selected_stocks and sym in sc.columns:
                        selected_stocks.append(sym)
                        if len(selected_stocks) >= BROAD_TOP_N:
                            break
        elif etf_code in ETF2IND:
            industry = ETF2IND[etf_code]
            istocks = ind2stocks.get(industry, [])
            if yesterday in ss.index:
                ind_scores = ss.loc[yesterday, [s for s in istocks if s in ss.columns]].dropna()
            else:
                ind_scores = ss.loc[today, [s for s in istocks if s in ss.columns]].dropna()
            top_ind = ind_scores.sort_values(ascending=False).head(ALPHA_TOP_N).index.tolist()
            for sym in top_ind:
                if sym not in selected_stocks and sym in sc.columns:
                    selected_stocks.append(sym)
        elif etf_code in FIXED_INCOME_ETFS:
            continue
        else:
            if etf_code not in selected_stocks:
                selected_stocks.append(etf_code)
    
    if not selected_stocks:
        if yesterday in ss.index:
            for sym in ss.loc[yesterday].dropna().sort_values(ascending=False).index[:BROAD_TOP_N]:
                if sym in sc.columns:
                    selected_stocks.append(sym)
        if not selected_stocks:
            positions = [(CASH_ETF, 1.0)]
            rebal_log.append((today, f"NO_STOCKS → CASH"))
            continue
    
    stock_count = len([s for s in selected_stocks if s in sc.columns])
    etf_count = len([s for s in selected_stocks if s in etf_close.columns])
    total = max(stock_count + etf_count, 1)
    
    stock_weight = stock_count / total if stock_count > 0 else 0
    etf_weight = etf_count / total if etf_count > 0 else 0
    
    positions = []
    for sym in selected_stocks:
        if sym in sc.columns:
            positions.append((sym, 1.0 / total))
        elif sym in etf_close.columns:
            positions.append((sym, 1.0 / total))
    
    rebal_log.append({
        "date": today,
        "top_etfs": etf_scores_detail,
        "selected_stocks": selected_stocks,
        "stock_count": stock_count,
        "etf_count": etf_count,
        "positions": [(p[0], round(p[1], 4)) for p in positions],
    })
    
    # Apply cost
    cost_per_trade_stock = 0.0005 * 2 + 0.001 * 2 + 0.0005  # comm+slip+stamp
    cost_per_trade_etf = 0.0005 * 2 + 0.001 * 2
    avg_cost = (stock_count * cost_per_trade_stock + etf_count * cost_per_trade_etf) / total
    nav.iloc[i] *= (1 - min(avg_cost, 0.02))

# Print rebalance trace
print(f"\n=== Rebalance Trace ({len(rebal_log)} events) ===")
for r in rebal_log:
    print(f"\nRebalance: {r['date'].strftime('%Y-%m-%d')}")
    print(f"  Top ETFs: {r['top_etfs']}")
    print(f"  Selected ({r['stock_count']} stocks + {r['etf_count']} ETFs): {r['selected_stocks'][:15]}{'...' if len(r['selected_stocks']) > 15 else ''}")

print(f"\n=== Fold 1 Performance ===")
ann_ret = (nav.iloc[-1] / nav.iloc[0]) ** (252 / max(len(nav.pct_change().dropna()), 1)) - 1
print(f"  NAV: {nav.iloc[0]:.4f} → {nav.iloc[-1]:.4f} (+{(nav.iloc[-1]/nav.iloc[0]-1)*100:.2f}%)")
print(f"  AnnRet: {ann_ret*100:.2f}%")
print(f"  Benchmark (HS300): {bench_ret*100:.2f}%")
print(f"  Total rebalances: {len(rebal_log)}")
print(f"  Days: {len(dates)}")

# Check if any stock has insane returns
all_stocks_used = set()
for r in rebal_log:
    for sym in r["selected_stocks"]:
        if sym in sc.columns:
            all_stocks_used.add(sym)
print(f"\n  Unique stocks used: {len(all_stocks_used)}")

# Check which stocks had the highest returns in this period
if all_stocks_used:
    fold_start = sc.index[0]
    fold_end = sc.index[-1]
    stock_rets = []
    for s in all_stocks_used:
        if s in sc.columns:
            s_close = sc[s].dropna()
            if len(s_close) > 1:
                ret = s_close.iloc[-1] / s_close.iloc[0] - 1
                stock_rets.append((s, ret))
    stock_rets.sort(key=lambda x: -x[1])
    print(f"\n  Top 10 stocks by return:")
    for s, r in stock_rets[:10]:
        print(f"    {s}: {r*100:.1f}%")
    print(f"  Bottom 10 stocks:")
    for s, r in stock_rets[-10:]:
        print(f"    {s}: {r*100:.1f}%")

print(f"\nTotal time: {time.time()-t0:.0f}s")
