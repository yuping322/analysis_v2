"""Standalone debug: trace Fold 1 Beta+Alpha rebalance decisions.

Does NOT import from the V7 script (to avoid triggering its full pipeline).
Instead reads data directly and replicates the logic.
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

t0 = time.time()
C = duckdb.connect()

# ── Parameters (same as V7) ──
START, END = "2020-06-01", "2026-06-30"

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

ETF2IND: dict[str, str] = {
    "512010.SH": "医药生物", "512170.SH": "医药生物",
    "512690.SH": "食品饮料", "512760.SH": "电子", "512480.SH": "电子",
    "512880.SH": "非银金融", "512800.SH": "银行", "512200.SH": "房地产",
    "159928.SZ": "商贸零售", "515700.SH": "汽车", "515030.SH": "汽车",
    "515050.SH": "通信", "159980.SZ": "有色金属",
}
BROAD_ETFS = {"510300.SH", "510050.SH", "510500.SH", "512100.SH", "159915.SZ", "588000.SH"}
FIXED_INCOME_ETFS = {"511010.SH", "511220.SH", "511880.SH"}
CASH_ETF = "511880.SH"
ALPHA_TOP_N = 5
BROAD_TOP_N = 20
COMM = 0.0005
SLIP = 0.001
STAMP_DUTY = 0.0005

codes_str = ", ".join(repr(c) for c in ETF_CODES)

# ── Load ETF data ──
print("Loading ETF data...", flush=True)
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

# ── Load HS300 constituents ──
hs300_snaps = C.execute("""
    SELECT DISTINCT date::DATE AS date
    FROM read_parquet('data_cache/market_data/snapshot/index_components/**/*.parquet', union_by_name=True)
    WHERE index_code = '000300.SH' AND date >= '2020-01-01' AND date <= '2026-07-03'
    ORDER BY date
""").fetchdf()
hs300_by_date: dict[str, set[str]] = {}
all_hs300_syms: set[str] = set()
for snap_date in hs300_snaps["date"]:
    ds = str(snap_date)[:10]
    syms = C.execute(f"""SELECT DISTINCT UPPER(symbol) AS symbol FROM read_parquet('data_cache/market_data/snapshot/index_components/**/*.parquet', union_by_name=True) WHERE index_code = '000300.SH' AND date = '{ds}'""").fetchdf()["symbol"].tolist()
    hs300_by_date[ds] = set(syms)
    all_hs300_syms.update(syms)
all_hs300_syms = sorted(all_hs300_syms)
print(f"  HS300: {len(hs300_by_date)} snapshots, {len(all_hs300_syms)} unique stocks [{time.time()-t0:.0f}s]", flush=True)

# ── Industry ──
inds = C.execute("""SELECT UPPER(symbol) AS symbol, industry_l1 FROM read_parquet('data_cache/market_data/meta/industry/**/*.parquet', union_by_name=True)""").fetchdf()
ind_map: dict[str, str] = {}
for _, row in inds.iterrows():
    sym = str(row["symbol"]).upper()
    if sym in all_hs300_syms:
        ind_map[sym] = str(row["industry_l1"])
ind2stocks: dict[str, list[str]] = {}
for sym, ind in ind_map.items():
    ind2stocks.setdefault(ind, []).append(sym)

# ── Load stock data ──
stock_list = []
for i in range(0, len(all_hs300_syms), 200):
    chunk = all_hs300_syms[i:i+200]
    cs = ", ".join(repr(s) for s in chunk)
    stock_list.append(C.execute(f"""SELECT UPPER(symbol) AS symbol, date::DATE AS date, close FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet', union_by_name=True) WHERE UPPER(symbol) IN ({cs}) AND date >= '{START}' AND date <= '{END}'""").fetchdf())
stock_close = pd.concat(stock_list).drop_duplicates(["date","symbol"]).pivot(index="date", columns="symbol", values="close").sort_index().astype(float)
good = [s for s in stock_close.columns if len(stock_close[s].dropna()) >= 250]
stock_close = stock_close[good]
print(f"  Stocks: {len(good)} [{time.time()-t0:.0f}s]", flush=True)

# ── Multi-factor scoring (replicated inlined, non-import) ──
def roc_momentum(df, w): return df.pct_change(w)
def vol_score(df, w):
    log_ret = np.log(df / df.shift(1))
    return log_ret.rolling(w).std() * np.sqrt(250)
def volume_ratio(vol, w): return vol / vol.rolling(w).mean()
def trend_r2(df, w):
    def _r2(arr):
        if len(arr) < 5: return np.nan
        logp = np.log(arr)
        if not np.all(np.isfinite(logp)): return np.nan
        x = np.arange(len(arr), dtype=float)
        A = np.vstack([x, np.ones(len(arr))]).T
        slope, intercept = np.linalg.lstsq(A, logp, rcond=None)[0]
        pred = slope * x + intercept
        ss_res = np.sum((logp - pred)**2)
        ss_tot = max(np.sum((logp - np.mean(logp))**2), 1e-10)
        return 1.0 - ss_res / ss_tot
    return df.rolling(w).apply(_r2, raw=False)
def price_position(df, w=252):
    lo = df.rolling(w).min(); hi = df.rolling(w).max()
    return (df - lo) / (hi - lo).replace(0, np.nan)

print("Computing Beta scores (ETF)...", flush=True)
mom_10 = roc_momentum(etf_close, 10).rank(axis=1, pct=True).fillna(0.5)
mom_20 = roc_momentum(etf_close, 20).rank(axis=1, pct=True).fillna(0.5)
mom_60 = roc_momentum(etf_close, 60).rank(axis=1, pct=True).fillna(0.5)
mom_score = (mom_10 + mom_20 + mom_60) / 3

v20 = vol_score(etf_close, 20).rank(axis=1, pct=True, ascending=False).fillna(0.5)
v60 = vol_score(etf_close, 60).rank(axis=1, pct=True, ascending=False).fillna(0.5)
vscr = (v20 + v60) / 2

vr = volume_ratio(etf_volume, 20).rank(axis=1, pct=True).fillna(0.5)

r2 = trend_r2(etf_close, 20).rank(axis=1, pct=True).fillna(0.5)

etf_scores = 0.30*mom_score + 0.25*vscr + 0.20*vr + 0.25*r2
print(f"  Done [{time.time()-t0:.0f}s]", flush=True)

print("Computing Alpha scores (stock)...", flush=True)
sm = roc_momentum(stock_close, 5).rank(axis=1, pct=True).fillna(0.5)
sm_10 = roc_momentum(stock_close, 10).rank(axis=1, pct=True).fillna(0.5)
sm_20 = roc_momentum(stock_close, 20).rank(axis=1, pct=True).fillna(0.5)
sm_60 = roc_momentum(stock_close, 60).rank(axis=1, pct=True).fillna(0.5)
s_mom = (sm + sm_10 + sm_20 + sm_60) / 4

sv20 = vol_score(stock_close, 20).rank(axis=1, pct=True, ascending=False).fillna(0.5)
sv60 = vol_score(stock_close, 60).rank(axis=1, pct=True, ascending=False).fillna(0.5)
s_vol = (sv20 + sv60) / 2

# Volume data for stocks
stock_vol_list = []
for i in range(0, len(stock_close.columns), 200):
    chunk = list(stock_close.columns)[i:i+200]
    cs = ", ".join(repr(s) for s in chunk)
    stock_vol_list.append(C.execute(f"""SELECT UPPER(symbol) AS symbol, date::DATE AS date, volume FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet', union_by_name=True) WHERE UPPER(symbol) IN ({cs}) AND date >= '{START}' AND date <= '{END}'""").fetchdf())
sv_df = pd.concat(stock_vol_list).drop_duplicates(["date","symbol"]).pivot(index="date", columns="symbol", values="volume").sort_index().astype(float).fillna(0)
sv_df = sv_df.reindex(columns=stock_close.columns).fillna(0)

svr = volume_ratio(sv_df, 20).rank(axis=1, pct=True).fillna(0.5)
spos = price_position(stock_close, 252).rank(axis=1, pct=True).fillna(0.5)
sma200 = stock_close.rolling(200).mean()
squal = (stock_close / sma200).fillna(1.0).rank(axis=1, pct=True).fillna(0.5)

stock_scores = 0.30*s_mom + 0.20*s_vol + 0.20*svr + 0.15*spos + 0.15*squal
stock_scores = stock_scores.reindex(etf_close.index, method="ffill")
print(f"  Done [{time.time()-t0:.0f}s]", flush=True)

# ── Fold 1: 2023-01-01 → 2023-06-30 ──
fs, fe = "2023-01-01", "2023-06-30"
ec = etf_close.loc[fs:fe]
es = etf_scores.loc[fs:fe]
sc = stock_close.loc[fs:fe]
ss = stock_scores.loc[fs:fe]

# PIT memberships: for Fold 1 use the HS300 snapshot closest to Feb 2023
# (HS300 adjusted in Jun 2023, so most of Fold 1 uses pre-June snapshot)
pit_date = "2023-06-09"  # snapshot before mid-2023 adjustment
if pit_date in hs300_by_date:
    pit_members = hs300_by_date[pit_date]
    for s in sc.columns:
        if s not in pit_members:
            sc[s] = np.nan
            ss[s] = np.nan
    print(f"  PIT filter ({pit_date}): {len([s for s in sc.columns if s not in pit_members])} non-member stocks zeroed out", flush=True)
else:
    print(f"  No PIT snapshot for {pit_date}, skipping filter", flush=True)

bench = ec["510300.SH"]
dates = ec.index.tolist()
rebal_dates = set(pd.date_range(dates[0], dates[-1], freq="ME").intersection(dates))

# ── Trace rebalance ──
print(f"\n{'='*80}")
print(f"FOLD 1 TRACE ({fs} → {fe}): Beta+Alpha")
print(f"{'='*80}")

rebal_log = []
nav = pd.Series(1.0, index=dates, dtype=float)
positions: list[tuple[str, float]] = []
cost_per_stock = COMM * 2 + SLIP * 2 + STAMP_DUTY
cost_per_etf = COMM * 2 + SLIP * 2

for i, today in enumerate(dates):
    if i == 0:
        continue
    yesterday = dates[i - 1]

    # Daily return
    if positions:
        dret = 0.0
        for item, weight in positions:
            if item in ec.columns and today in ec.index and yesterday in ec.index:
                p_t, p_y = ec.loc[today, item], ec.loc[yesterday, item]
                if pd.notna(p_t) and pd.notna(p_y) and p_y > 0:
                    dret += weight * (p_t / p_y - 1.0)
            elif item in sc.columns:
                p_t = sc.loc[today, item] if today in sc.index else np.nan
                p_y = sc.loc[yesterday, item] if yesterday in sc.index else np.nan
                if pd.notna(p_t) and pd.notna(p_y) and p_y > 0:
                    dret += weight * (p_t / p_y - 1.0)
        nav.iloc[i] = nav.iloc[i - 1] * (1.0 + dret)
    else:
        nav.iloc[i] = nav.iloc[i - 1]

    if today not in rebal_dates:
        continue

    # Rebalance
    scores_t = es.loc[yesterday] if yesterday in es.index else es.loc[today]
    valid = scores_t.dropna()

    top_etfs = valid.sort_values(ascending=False).head(3)
    etf_details = [(c, round(s, 4)) for c, s in top_etfs.items()]

    selected_stocks: list[str] = []
    for etf_code in top_etfs.index:
        if etf_code in BROAD_ETFS:
            all_s = ss.loc[yesterday].dropna().sort_values(ascending=False) if yesterday in ss.index else ss.loc[today].dropna().sort_values(ascending=False)
            for sym in all_s.index:
                if sym not in selected_stocks and sym in sc.columns:
                    selected_stocks.append(sym)
                    if len(selected_stocks) >= BROAD_TOP_N:
                        break
        elif etf_code in ETF2IND:
            industry = ETF2IND[etf_code]
            istocks = ind2stocks.get(industry, [])
            cand = [s for s in istocks if s in ss.columns]
            ind_scores = ss.loc[yesterday, cand].dropna() if yesterday in ss.index else ss.loc[today, cand].dropna()
            top_ind = ind_scores.sort_values(ascending=False).head(ALPHA_TOP_N).index.tolist()
            for sym in top_ind:
                if sym not in selected_stocks and sym in sc.columns:
                    selected_stocks.append(sym)
        elif etf_code in FIXED_INCOME_ETFS:
            continue
        else:
            if etf_code not in selected_stocks:
                selected_stocks.append(etf_code)

    stock_count = len([s for s in selected_stocks if s in sc.columns])
    etf_count = len([s for s in selected_stocks if s in ec.columns])
    total_items = max(stock_count + etf_count, 1)

    positions = []
    for sym in selected_stocks:
        if sym in sc.columns:
            positions.append((sym, 1.0 / total_items))
        elif sym in ec.columns:
            positions.append((sym, 1.0 / total_items))

    cost = cost_per_stock * (stock_count / total_items) + cost_per_etf * (etf_count / total_items)
    avg_cost = cost / total_items
    nav.iloc[i] *= (1.0 - min(avg_cost, 0.02))

    # Log the top stock names for each selected ETF
    stock_names: list[str] = []
    for s in selected_stocks:
        if s in sc.columns:
            stock_names.append(s)

    rebal_log.append({
        "date": today,
        "top_etfs": [(c, round(float(valid[c]), 4)) for c in top_etfs.index],
        "etf_details": etf_details,
        "n_stocks": stock_count,
        "n_etfs": etf_count,
        "stocks": stock_names,
        "avg_cost_bps": round(avg_cost * 10000, 1),
    })

# Print trace
for r in rebal_log:
    print(f"\n📅 Rebalance: {r['date'].strftime('%Y-%m-%d')}")
    print(f"   Top ETFs: {r['etf_details']}")
    print(f"   Stocks({r['n_stocks']}) + ETFs({r['n_etfs']}) = {r['n_stocks'] + r['n_etfs']} positions")
    print(f"   Avg cost: {r['avg_cost_bps']} bps")
    if r['n_stocks'] <= 15:
        print(f"   Stock list: {r['stocks']}")
    else:
        print(f"   Stock list (showing 15/{r['n_stocks']}): {r['stocks'][:15]} ...")

# Performance
total_ret = nav.iloc[-1] / nav.iloc[0] - 1
ann_ret = (nav.iloc[-1] / nav.iloc[0]) ** (252.0 / max(len(nav.pct_change().dropna()), 1)) - 1.0
bench_ret = bench.iloc[-1] / bench.iloc[0] - 1
bench_ann = (bench.iloc[-1] / bench.iloc[0]) ** (252.0 / max(len(bench.pct_change().dropna()), 1)) - 1.0

print(f"\n{'='*80}")
print(f"PERFORMANCE: Fold 1 ({fs} → {fe})")
print(f"{'='*80}")
print(f"  Strategy:     NAV {nav.iloc[0]:.4f} → {nav.iloc[-1]:.4f}  Total={total_ret*100:.2f}%  Ann={ann_ret*100:.2f}%")
print(f"  HS300 (bench): {bench.iloc[0]:.2f} → {bench.iloc[-1]:.2f}  Total={bench_ret*100:.2f}%  Ann={bench_ann*100:.2f}%")

# Top stocks held throughout
all_held = set()
for r in rebal_log:
    for s in r['stocks']:
        all_held.add(s)
print(f"\n  Unique stocks held across all rebalances: {len(all_held)}")

if all_held:
    # Check returns of held stocks
    fold_start = ec.index[0]
    fold_end = ec.index[-1]
    stock_rets = []
    for s in all_held:
        if s in sc.columns:
            s_close = sc[s].dropna()
            if len(s_close) > 1:
                ret = s_close.iloc[-1] / s_close.iloc[0] - 1
                stock_rets.append((s, ret))
    stock_rets.sort(key=lambda x: -x[1])
    print(f"\n  Top 10 held stocks by return:")
    for s, r in stock_rets[:10]:
        print(f"    +{s}: {r*100:.1f}%")
    print(f"  Bottom 10 held stocks:")
    for s, r in stock_rets[-10:]:
        print(f"    {s}: {r*100:.1f}%")

print(f"\nTotal time: {time.time()-t0:.0f}s")
