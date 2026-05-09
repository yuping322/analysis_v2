"""Minimum verify: compute key factors for 1 date (2026-04-09), check against commercial CSV."""
import sys, glob, time
from pathlib import Path
import numpy as np
import pandas as pd

DATE = "2026-04-09"
DATE_F = DATE.replace("-", "")
OUR = Path("data_cache/factors/2026")
COMM = f"data_cache/ml_data/factors/2026/factors_{DATE_F}.csv"
OHLCV = "data_cache/market_data/daily/stock_daily"
VAL = "data_cache/market_data/daily/stock_valuation"

# ── Load commercial data ──
comm = pd.read_csv(COMM)
comm["symbol"] = comm["instrument"].str.replace(".XSHE",".SZ").str.replace(".XSHG",".SH")
comm_idx = comm.set_index("symbol")

# ── Load OHLCV qfq & hfq & valuation ──
load_start = (pd.Timestamp(DATE) - pd.Timedelta(days=600)).strftime("%Y-%m-%d")
parts = sorted(glob.glob(f"{OHLCV}/date=*"))
daily_qfq, daily_hfq = [], []
for p in parts:
    pq = f"{p}/data.parquet"
    if not Path(pq).exists():
        continue
    dt = p.split("date=")[1]
    if load_start <= dt <= DATE:
        seg = pd.read_parquet(pq)
        for adjust, lst in [("qfq", daily_qfq), ("hfq", daily_hfq)]:
            sub = seg[seg["adjust"] == adjust] if "adjust" in seg.columns else seg
            # Keep only symbols present in commercial CSV
            sub = sub[sub["symbol"].isin(comm_idx.index)]
            if not sub.empty:
                lst.append(sub)

def concat_daily(lst):
    df = pd.concat(lst, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    return df.drop_duplicates(subset=["symbol","date"], keep="last").sort_values(["symbol","date"]).reset_index(drop=True)

qfq = concat_daily(daily_qfq)
hfq = concat_daily(daily_hfq)
print(f"QFQ: {len(qfq)} rows, {qfq.symbol.nunique()} symbols")
print(f"HFQ: {len(hfq)} rows, {hfq.symbol.nunique()} symbols")

# ── Load market_cap from valuation ──
val_parts = sorted(glob.glob(f"{VAL}/date=*"))
vals = []
for p in val_parts:
    pq = f"{p}/data.parquet"
    if not Path(pq).exists():
        # try part files
        parts = sorted(glob.glob(f"{p}/part_*.parquet"))
        if parts:
            seg = pd.concat([pd.read_parquet(fp) for fp in parts], ignore_index=True)
        else:
            continue
    else:
        seg = pd.read_parquet(pq)
    dt = p.split("date=")[1]
    if load_start <= dt <= DATE:
        seg = seg[seg["symbol"].isin(comm_idx.index)]
        if not seg.empty:
            seg["date"] = pd.to_datetime(seg["date"]).dt.strftime("%Y-%m-%d")
            vals.append(seg)
val = pd.concat(vals, ignore_index=True) if vals else pd.DataFrame()
if not val.empty:
    val = val.drop_duplicates(subset=["symbol","date"], keep="last")
    print(f"Valuation: {len(val)} rows, mc_nn={val.market_cap.notna().sum()}")
else:
    print("Valuation: EMPTY (no overlap with commercial symbols)")

# ── Compute factors ──
sym = qfq["symbol"].unique()
g_c = qfq["close"].groupby(qfq["symbol"])
g_v = (qfq["volume"] * 100).groupby(qfq["symbol"])  # 手→股
g_tr = (qfq["turnover_rate"] if "turnover_rate" in qfq.columns and qfq["turnover_rate"].notna().any()
        else qfq["volume"]).groupby(qfq["symbol"])

target = qfq["date"] == DATE
res = pd.DataFrame({"date": DATE, "symbol": qfq.loc[target, "symbol"].values})

# 1. EMAC5-120
for w in [5, 10, 12, 20, 26, 60, 120]:
    ema = g_c.transform(lambda x, ww=w: x.ewm(span=ww, adjust=False).mean())
    res[f"EMAC{w}"] = (ema[target].values / qfq.loc[target, "close"].values)

# 2. VEMA5 (try multiple formulas to match commercial)
g_v_lot = qfq["volume"].groupby(qfq["symbol"])
for w in [5]:
    # VEMA5 as SMA (ts_mean in commercial_bridge)
    res["VEMA5"] = g_v.transform(lambda x, ww=w: x.rolling(ww, min_periods=1).mean())[target].values
    # VEMA5 in 手 (lots, not shares * 100)
    res["VEMA5_手"] = g_v_lot.transform(lambda x, ww=w: x.rolling(ww, min_periods=1).mean())[target].values

# 3. boll_up/down ratio
sma20 = g_c.transform(lambda x: x.rolling(20, min_periods=1).mean())
std20 = g_c.transform(lambda x: x.rolling(20, min_periods=2).std())
res["boll_up"] = ((sma20 + 2 * std20) / qfq["close"])[target].values
res["boll_down"] = ((sma20 - 2 * std20) / qfq["close"])[target].values

# 4. ATR on HFQ and QFQ
if len(hfq) > 0:
    g_chf = hfq["close"].groupby(hfq["symbol"])
    prev_c_hfq = g_chf.transform(lambda x: x.shift(1))
    tr_hfq = pd.concat([
        (hfq["high"] - hfq["low"]).abs(),
        (hfq["high"] - prev_c_hfq).abs(),
        (hfq["low"] - prev_c_hfq).abs()
    ], axis=1).max(axis=1)
    atr6_h = tr_hfq.groupby(hfq["symbol"]).transform(lambda x: x.ewm(alpha=1/6, adjust=False, min_periods=6).mean())
    atr14_h = tr_hfq.groupby(hfq["symbol"]).transform(lambda x: x.ewm(alpha=1/14, adjust=False, min_periods=14).mean())
    hfq_target = hfq["date"] == DATE
    res["ATR6"] = atr6_h[hfq_target].values
    res["ATR14"] = atr14_h[hfq_target].values
else:
    print("  Skipping ATR_HFQ: no hfq data")

# 4b. ATR on QFQ (for comparison)
prev_c_qfq = g_c.transform(lambda x: x.shift(1))
tr_qfq = pd.concat([
    (qfq["high"] - qfq["low"]).abs(),
    (qfq["high"] - prev_c_qfq).abs(),
    (qfq["low"] - prev_c_qfq).abs()
], axis=1).max(axis=1)
atr6_q = tr_qfq.groupby(qfq["symbol"]).transform(lambda x: x.ewm(alpha=1/6, adjust=False, min_periods=6).mean())
atr14_q = tr_qfq.groupby(qfq["symbol"]).transform(lambda x: x.ewm(alpha=1/14, adjust=False, min_periods=14).mean())
res["ATR6_qfq"] = atr6_q[target].values
res["ATR14_qfq"] = atr14_q[target].values

# 5. VOL5, DAVOL5 (turnover_rate)
if "turnover_rate" in qfq.columns and qfq["turnover_rate"].notna().any():
    vol5 = qfq["turnover_rate"].groupby(qfq["symbol"]).transform(lambda x: x.rolling(5, min_periods=1).mean())
    res["VOL5"] = vol5[target].values

# 6. DAVOL5
vol120 = qfq["turnover_rate"].groupby(qfq["symbol"]).transform(lambda x: x.rolling(120, min_periods=1).mean()).replace(0, np.nan)
davol5 = qfq["turnover_rate"].groupby(qfq["symbol"]).transform(lambda x: x.rolling(5, min_periods=1).mean())
res["DAVOL5"] = (davol5 / vol120)[target].values

# 7. VROC6
vroc = qfq["turnover_rate"].groupby(qfq["symbol"]).transform(lambda x: x.rolling(6, min_periods=1).mean())
res["VROC6"] = vroc[target].values

# 8. bear/bull power
ema13 = g_c.transform(lambda x: x.ewm(span=13, adjust=False).mean())
res["bear_power"] = ((qfq["low"] - ema13) / qfq["close"])[target].values
res["bull_power"] = ((qfq["high"] - ema13) / qfq["close"])[target].values

# 9. size z-score
if not val.empty:
    val_date = val[val["date"] == DATE]
    if not val_date.empty and "market_cap" in val_date.columns:
        mc = val_date.set_index("symbol")["market_cap"].dropna()
        if len(mc) >= 5:
            ln_mc = np.log(mc)
            mu, sigma = ln_mc.mean(), ln_mc.std()
            if sigma > 0:
                z = (np.log(mc) - mu) / sigma
                res_size = pd.DataFrame({"symbol": mc.index, "size": z.values, "cube": z.values**3, "nonl": z.values**3 - 0.5*z.values})
                for sym in res["symbol"]:
                    if sym in res_size["symbol"].values:
                        row = res_size[res_size["symbol"] == sym].iloc[0]
                        res.loc[res["symbol"] == sym, "size"] = row["size"]
                        res.loc[res["symbol"] == sym, "cube_of_size"] = row["cube"]
                        res.loc[res["symbol"] == sym, "non_linear_size"] = row["nonl"]

# ── Compare ──
print(f"\n{'='*70}")
print(f"  MINIMAL VERIFICATION — {DATE}")
print(f"{'='*70}")
print(f"{'Factor':<25s} {'Our':>12s} {'Comm':>12s} {'Match%':>7s} {'RelDiff':>7s}")
print(f"{'-'*63}")

for col in sorted(res.columns):
    if col in ("date", "symbol"):
        continue
    if col not in comm_idx.columns:
        continue
    
    r_vals = res.set_index("symbol")[col]
    c_vals = comm_idx[col]
    
    common = r_vals.index.intersection(c_vals.index)
    if len(common) < 5:
        continue
    
    o = r_vals[common].values.astype(float)
    c = c_vals[common].values.astype(float)
    valid = ~(np.isnan(o) | np.isnan(c))
    n = valid.sum()
    if n < 5:
        continue
    
    o_v, c_v = o[valid], c[valid]
    denom = np.maximum(np.abs(c_v), np.abs(o_v)).clip(min=1e-12)
    rel = np.abs(o_v - c_v) / denom
    match_1pct = (rel <= 0.01).mean()
    
    print(f"{col:<25s} {o_v.mean():>12.4f} {c_v.mean():>12.4f} {match_1pct:>6.1%} {rel.mean():>6.4f}")

print(f"\nDone!")
