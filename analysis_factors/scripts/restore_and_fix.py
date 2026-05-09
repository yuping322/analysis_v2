"""Quick restore parquet from internal names, then apply targeted Phase 1-2 fixes."""
import sys, glob, time
from pathlib import Path
import numpy as np
import pandas as pd

OUR_DIR = Path("data_cache/factors/2026")
TARGET_DATES = sorted([
    d.name for d in OUR_DIR.iterdir()
    if d.is_dir() and d.name.startswith("2026-04")
    and (OUR_DIR / d.name / "factors.parquet").exists()
])

print(f"Processing {len(TARGET_DATES)} dates: {TARGET_DATES[0]} ~ {TARGET_DATES[-1]}")

# ─── Load OHLCV once ──────────────────────────────────────
comm_sample = pd.read_csv(sorted(glob.glob("data_cache/ml_data/factors/2026/factors_*.csv"))[0])
syms = sorted(set(comm_sample['instrument'].str.replace('.XSHE','.SZ').str.replace('.XSHG','.SH')))

base = "data_cache/market_data/daily/stock_daily"
start = (pd.Timestamp(TARGET_DATES[0]) - pd.Timedelta(days=600)).strftime("%Y-%m-%d")
end = TARGET_DATES[-1]

all_parts = sorted(glob.glob(f"{base}/date=*"))
t0 = time.time()
frames = []
for p in all_parts:
    parquet_file = f"{p}/data.parquet"
    if not Path(parquet_file).exists():
        continue
    dt = p.split("date=")[1]
    if start <= dt <= end:
        seg = pd.read_parquet(parquet_file)
        seg = seg[seg["adjust"] == "qfq"] if "adjust" in seg.columns else seg
        seg = seg[seg["symbol"].isin(syms)]
        if not seg.empty:
            frames.append(seg)

daily = pd.concat(frames, ignore_index=True)
daily["date"] = pd.to_datetime(daily["date"]).dt.strftime("%Y-%m-%d")
daily = daily.drop_duplicates(subset=["symbol", "date"], keep="last")
daily = daily.sort_values(["symbol", "date"]).reset_index(drop=True)
for col in ["open", "high", "low", "close", "volume", "amount", "turnover_rate"]:
    if col not in daily.columns:
        daily[col] = np.nan
print(f"OHLCV (qfq): {len(daily)} rows [{time.time()-t0:.1f}s]")

# ── Load HFQ data for ATR (Category B fix: commercial uses hfq prices) ──
frames_hfq = []
for p in all_parts:
    parquet_file = f"{p}/data.parquet"
    if not Path(parquet_file).exists():
        continue
    dt = p.split("date=")[1]
    if start <= dt <= end:
        seg = pd.read_parquet(parquet_file)
        seg = seg[seg["adjust"] == "hfq"] if "adjust" in seg.columns else seg.iloc[0:0]
        seg = seg[seg["symbol"].isin(syms)]
        if not seg.empty:
            frames_hfq.append(seg)
daily_hfq = pd.concat(frames_hfq, ignore_index=True) if frames_hfq else daily.iloc[0:0]
if not daily_hfq.empty:
    daily_hfq["date"] = pd.to_datetime(daily_hfq["date"]).dt.strftime("%Y-%m-%d")
    daily_hfq = daily_hfq.drop_duplicates(subset=["symbol", "date"], keep="last")
    daily_hfq = daily_hfq.sort_values(["symbol", "date"]).reset_index(drop=True)
    print(f"OHLCV (hfq): {len(daily_hfq)} rows [{time.time()-t0:.1f}s]")
    # Pre-compute ATR on HFQ data
    def _atr_hfq(g):
        h, l, c = g["high"], g["low"], g["close"]
        pc = c.shift(1)
        tr = pd.concat([(h-l).abs(), (h-pc).abs(), (l-pc).abs()], axis=1).max(axis=1)
        a6 = tr.ewm(alpha=1/6, adjust=False, min_periods=6).mean()
        a14 = tr.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
        return pd.DataFrame({"a6": a6, "a14": a14}, index=g.index)
    atr_hfq = daily_hfq.groupby("symbol", group_keys=False).apply(_atr_hfq, include_groups=False)
    daily_hfq["_atr6"] = atr_hfq["a6"].values
    daily_hfq["_atr14"] = atr_hfq["a14"].values
    _atr_lookup = daily_hfq.set_index(["symbol", "date"])[["_atr6", "_atr14"]]
else:
    _atr_lookup = None
    print("OHLCV (hfq): EMPTY")

daily["volume_shares"] = daily["volume"] * 100
g_close = daily["close"].groupby(daily["symbol"])
g_vol_s = daily["volume_shares"].groupby(daily["symbol"])
g_high = daily["high"].groupby(daily["symbol"])
g_low = daily["low"].groupby(daily["symbol"])
g_open = daily["open"].groupby(daily["symbol"])
g_amt = daily["amount"].groupby(daily["symbol"])

t1 = time.time()
C = {}

# ── Turnover proxy for share_turnover computation ──
daily["_tr"] = daily["turnover_rate"] if "turnover_rate" in daily.columns else np.nan
if "turnover" in daily.columns:
    tm = daily["_tr"].isna() & daily["turnover"].notna()
    daily.loc[tm, "_tr"] = daily.loc[tm, "turnover"] * 100
g_tr = daily["_tr"].groupby(daily["symbol"])

# VEMA/VOSC (volume in 股)
for w in [5, 10, 12, 26]:
    C[f"VEMA{w}"] = g_vol_s.transform(lambda x, ww=w: x.ewm(span=ww, adjust=False).mean()).values
v12 = g_vol_s.transform(lambda x: x.ewm(span=12, adjust=False).mean())
v26 = g_vol_s.transform(lambda x: x.ewm(span=26, adjust=False).mean()).replace(0, np.nan)
C["VOSC"] = ((v12 - v26) / v26 * 100).values
print(f"  VEMA/VOSC [{time.time()-t1:.1f}s]"); t1 = time.time()

# VDIFF/VDEA/VMACD (volume in 股)
ve12 = g_vol_s.transform(lambda x: x.ewm(span=12, adjust=False).mean())
ve26 = g_vol_s.transform(lambda x: x.ewm(span=26, adjust=False).mean())
vdiff = ve12 - ve26
vdea = vdiff.groupby(daily["symbol"]).transform(lambda x: x.ewm(span=9, adjust=False).mean())
C["VDIFF"] = vdiff.values
C["VDEA"] = vdea.values
C["VMACD"] = (vdiff - vdea).values
print(f"  VDIFF/VDEA/VMACD [{time.time()-t1:.1f}s]"); t1 = time.time()

# EMAC (ratio: EMA/close)
for w in [5, 10, 12, 20, 26, 60, 120]:
    ema = g_close.transform(lambda x, ww=w: x.ewm(span=ww, adjust=False).mean())
    C[f"EMAC{w}"] = (ema / daily["close"]).values
C["EMA5"] = C["EMAC5"]  # EMA5 commercial = EMAC5
print(f"  EMAC [{time.time()-t1:.1f}s]"); t1 = time.time()

# Bear/Bull Power
ema13 = g_close.transform(lambda x: x.ewm(span=13, adjust=False).mean())
C["bear_power"] = ((daily["low"] - ema13) / daily["close"]).values
C["bull_power"] = ((daily["high"] - ema13) / daily["close"]).values
print(f"  Bear/Bull [{time.time()-t1:.1f}s]"); t1 = time.time()

# ATR (EMA-based raw, qfq prices - Category B needs proper none-data for full fix)
def _atr_raw(g):
    h, l, c = g["high"], g["low"], g["close"]
    pc = c.shift(1)
    tr = pd.concat([(h-l).abs(), (h-pc).abs(), (l-pc).abs()], axis=1).max(axis=1)
    a6 = tr.ewm(alpha=1/6, adjust=False, min_periods=6).mean()
    a14 = tr.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    return pd.DataFrame({"a6": a6, "a14": a14}, index=g.index)
print(f"  ATR (HFQ handled in per-date loop) [{time.time()-t1:.1f}s]"); t1 = time.time()

# WVAD/MAWVAD (volume in 股)
def _wvad(g):
    cr = (g["close"] - g["open"]) / (g["high"] - g["low"]).replace(0, np.nan)
    wvad = (cr * g["volume_shares"]).rolling(6, min_periods=1).sum()
    return pd.DataFrame({"wvad": wvad, "mawvad": wvad.rolling(6, min_periods=1).mean()}, index=g.index)
wv = daily.groupby("symbol", group_keys=False).apply(_wvad, include_groups=False)
C["WVAD"] = wv["wvad"].values
C["MAWVAD"] = wv["mawvad"].values
print(f"  WVAD [{time.time()-t1:.1f}s]"); t1 = time.time()

# Single day VPT (volume in 股)
pc = g_close.transform(lambda x: x.pct_change().fillna(0))
vpt = pc * daily["volume_shares"]
C["single_day_VPT"] = vpt.values
C["single_day_VPT_6"] = vpt.groupby(daily["symbol"]).transform(lambda x: x.rolling(6, min_periods=1).mean()).values
C["single_day_VPT_12"] = vpt.groupby(daily["symbol"]).transform(lambda x: x.rolling(12, min_periods=1).mean()).values
print(f"  VPT [{time.time()-t1:.1f}s]"); t1 = time.time()

# Volume1M (commercial: rolling mean of volume over 21 days)
C["Volume1M"] = g_vol_s.transform(lambda x: x.rolling(21, min_periods=1).mean()).values
print(f"  Volume1M [{time.time()-t1:.1f}s]"); t1 = time.time()

# VSTD (volume in 股)
for w in [10, 20]:
    C[f"VSTD{w}"] = g_vol_s.transform(lambda x, ww=w: x.rolling(ww, min_periods=2).std()).values
print(f"  VSTD [{time.time()-t1:.1f}s]"); t1 = time.time()

# Statistics (Sharpe, Variance, Skewness, Kurtosis)
ret = g_close.transform(lambda x: x.pct_change())
rf = 0.03 / 252
for w in [20, 60, 120]:
    rw = ret.groupby(daily["symbol"])
    C[f"Variance{w}"] = rw.transform(lambda x, ww=w: x.rolling(ww, min_periods=ww).var() * 252).values
    C[f"Skewness{w}"] = rw.transform(lambda x, ww=w: x.rolling(ww, min_periods=ww).skew()).values
    C[f"Kurtosis{w}"] = rw.transform(lambda x, ww=w: x.rolling(ww, min_periods=ww).kurt()).values
    mn = rw.transform(lambda x, ww=w: x.rolling(ww, min_periods=ww).mean())
    sd = rw.transform(lambda x, ww=w: x.rolling(ww, min_periods=ww).std()).replace(0, np.nan)
    C[f"sharpe_ratio_{w}"] = ((mn - rf) / sd * np.sqrt(252)).values
print(f"  Statistics [{time.time()-t1:.1f}s]"); t1 = time.time()

# Bollinger (ratio to close, matching commercial) / BBIC (bandwidth ratio)
sma20 = g_close.transform(lambda x: x.rolling(20, min_periods=1).mean())
std20 = g_close.transform(lambda x: x.rolling(20, min_periods=2).std())
# Commercial bollinger bands are ratio to close: (sma ± 2*std) / close
C["boll_up"] = ((sma20 + 2 * std20) / daily["close"]).values
C["boll_down"] = ((sma20 - 2 * std20) / daily["close"]).values
# BBIC = 4 * sma(std20, 20) / sma(sma20, 20)  (smoothed bandwidth ratio)
sma_std20 = std20.groupby(daily["symbol"]).transform(lambda x: x.rolling(20, min_periods=20).mean())
sma_sma20 = sma20.groupby(daily["symbol"]).transform(lambda x: x.rolling(20, min_periods=20).mean()).replace(0, np.nan)
C["BBIC"] = (4 * sma_std20 / sma_sma20).values
print(f"  Bollinger [{time.time()-t1:.1f}s]"); t1 = time.time()

# Cumulative Range
prev_c = g_close.transform(lambda x: x.shift(1)).replace(0, np.nan)
dr = (daily["high"] - daily["low"]) / prev_c
C["cumulative_range"] = dr.groupby(daily["symbol"]).transform(lambda x: x.rolling(20, min_periods=1).mean()).values

# Historical Sigma
def _hist_sig(x):
    return x.pct_change().rolling(126, min_periods=2).std() * np.sqrt(252)
C["historical_sigma"] = g_close.transform(_hist_sig).values

# 52-week close rank (commercial: close / min(close,252) * 100)
c_min = g_close.transform(lambda x: x.rolling(252, min_periods=1).min()).replace(0, np.nan)
C["fifty_two_week_close_rank"] = (daily["close"] / c_min * 100).values

# Momentum
s126 = g_close.transform(lambda x: x.shift(126))
C["momentum"] = ((daily["close"] - s126) / s126).values

# MACDC (EMA-based MACD histogram / close)
ema12s = g_close.transform(lambda x: x.ewm(span=12, adjust=False).mean())
ema26s = g_close.transform(lambda x: x.ewm(span=26, adjust=False).mean())
dif = ema12s - ema26s
dea = dif.groupby(daily["symbol"]).transform(lambda x: x.ewm(span=9, adjust=False).mean())
C["MACDC"] = ((dif - dea) * 2 / daily["close"].replace(0, np.nan)).values

# Money Flow 20
C["money_flow_20"] = g_amt.transform(lambda x: x.rolling(20, min_periods=1).sum()).values

# Share turnover (from turnover proxy, matching commercial standard)
C["share_turnover_monthly"] = g_tr.transform(lambda x: x.rolling(21, min_periods=1).mean()).values
C["average_share_turnover_annual"] = g_tr.transform(lambda x: x.rolling(252, min_periods=1).mean()).values
C["turnover_volatility"] = g_tr.transform(lambda x: x.rolling(20, min_periods=2).std()).values

# Volume1M (commercial: rolling mean of volume over 21 days, NOT sum)
C["Volume1M"] = g_vol_s.transform(lambda x: x.rolling(21, min_periods=1).mean()).values

# OHLCV raw (volume in 股)
for col in ["close", "open", "high", "low"]:
    C[col] = daily[col].values
C["volume"] = daily["volume_shares"].values
C["amount"] = daily["amount"].values

print(f"\nPre-computation done! {len(C)} columns [{time.time()-t0:.1f}s]")

# ─── Restore + Overwrite per date ─────────────────────────
RESTORE_MAP = {
    "vol_5": "VOL5", "vol_10": "VOL10", "vol_20": "VOL20",
    "vol_60": "VOL60", "vol_120": "VOL120", "vol_240": "VOL240",
    "davol_5": "DAVOL5", "davol_10": "DAVOL10", "davol_20": "DAVOL20",
    "vroc_6": "VROC6", "vroc_12": "VROC12",
    "bias_5": "BIAS5", "bias_10": "BIAS10", "bias_20": "BIAS20", "bias_60": "BIAS60",
    "roc_6": "ROC6", "roc_12": "ROC12", "roc_20": "ROC20", "roc_60": "ROC60", "roc_120": "ROC120",
    "vol_ratio": "vol_ratio", "amount_ratio": "amount_ratio",
}

for date_str in TARGET_DATES:
    t2 = time.time()
    parquet_path = OUR_DIR / date_str / "factors.parquet"
    df = pd.read_parquet(parquet_path)
    our_cols = set(df.columns) - {"date", "symbol"}
    
    target_mask = daily["date"] == date_str
    res = pd.DataFrame({"date": date_str, "symbol": daily.loc[target_mask, "symbol"].values})
    for col_name, col_vals in C.items():
        res[col_name] = col_vals[target_mask.values]
    
    # Cross-sectional factors (computed per-date)
    ret_21 = g_close.transform(lambda x: x / x.shift(21) - 1)[target_mask.values]
    res["Rank1M"] = (1 - ret_21.rank(pct=True)).values
    
    # ATR from HFQ data (mapped by symbol+date)
    if _atr_lookup is not None:
        atr_date = _atr_lookup[_atr_lookup.index.get_level_values("date") == date_str]
        if not atr_date.empty:
            atr6_map = atr_date["_atr6"].droplevel("date").to_dict()
            atr14_map = atr_date["_atr14"].droplevel("date").to_dict()
            res["ATR6"] = res["symbol"].map(atr6_map)
            res["ATR14"] = res["symbol"].map(atr14_map)
    
    # Step 1: Restore overwritten columns from internal names
    restored = 0
    for internal, camel in RESTORE_MAP.items():
        if internal in df.columns and camel in df.columns:
            vals = df[internal]
            df[camel] = vals.where(vals.notna(), df[camel])
            restored += 1
    
    # Step 2: Overwrite target factors with newly computed values
    overwritten = 0
    added = 0
    for col in sorted(res.columns):
        if col in ("date", "symbol"):
            continue
        merge_map = res.set_index("symbol")[col].to_dict()
        new_vals = df["symbol"].map(merge_map)
        if col in df.columns:
            df[col] = new_vals.where(new_vals.notna(), df[col])
            overwritten += 1
        else:
            df[col] = new_vals
            added += 1
    
    df.to_parquet(parquet_path, index=False)
    
    # Report
    final_cols = set(df.columns) - {"date", "symbol"}
    try:
        comm = pd.read_csv(f"data_cache/ml_data/factors/2026/factors_{date_str.replace('-','')}.csv")
        comm_cols = set(comm.columns) - {"instrument","trade_date","symbol","is_suspended","is_st","risk_flag","future_return_1d","label"}
        matched = len(comm_cols & final_cols)
        missing = len(comm_cols - final_cols)
        nan_count = sum(1 for c in (comm_cols & final_cols) if df[c].isna().all())
    except FileNotFoundError:
        matched, missing, nan_count = 0, 0, 0
    print(f"  {date_str}: restored={restored}, overwrite={overwritten}, +new={added}, matched={matched}, missing={missing}, NaN={nan_count} [{time.time()-t2:.1f}s]")

print(f"\nDone! Total: {time.time()-t0:.1f}s")
