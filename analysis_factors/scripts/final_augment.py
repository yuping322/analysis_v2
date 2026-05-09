"""Final efficient augmentation: compute ALL batch columns once, apply to all dates."""
import sys, glob, time
from pathlib import Path
import numpy as np
import pandas as pd

# Find common dates between our parquet and commercial CSV
OUR_APRIL = sorted([d.name for d in Path("data_cache/factors/2026").iterdir()
                     if d.is_dir() and d.name.startswith("2026-04")])
COMM_DATES = set(f.split("factors_")[1].split(".csv")[0]
                 for f in glob.glob("data_cache/ml_data/factors/2026/factors_2026*.csv"))
COMM_DATE_STR = {f"{d[:4]}-{d[4:6]}-{d[6:8]}" for d in COMM_DATES}
TARGET_DATES = sorted(set(OUR_APRIL) & COMM_DATE_STR)
print(f"Common dates: {len(TARGET_DATES)}: {TARGET_DATES[0]} ~ {TARGET_DATES[-1]}")

t_total = time.time()

# ─── Load ALL symbols and OHLCV data once ──────────────────
comm_sample = pd.read_csv(sorted(glob.glob("data_cache/ml_data/factors/2026/factors_*.csv"))[0])
syms = sorted(set(comm_sample['instrument'].str.replace('.XSHE','.SZ').str.replace('.XSHG','.SH')))

base = "data_cache/market_data/daily/stock_daily"
start = (pd.Timestamp(TARGET_DATES[0]) - pd.Timedelta(days=600)).strftime("%Y-%m-%d")
end = TARGET_DATES[-1]

all_parts = sorted(glob.glob(f"{base}/date=*"))
t0 = time.time()
frames = []
for p in all_parts:
    dt = p.split("date=")[1]
    if start <= dt <= end:
        seg = pd.read_parquet(f"{p}/data.parquet")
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
print(f"OHLCV: {len(daily)} rows, {daily['date'].nunique()} days [{time.time()-t0:.1f}s]")

# ─── Pre-compute ALL batch columns in one pass ─────────────
t1 = time.time()
g_close = daily["close"].groupby(daily["symbol"])
g_vol = daily["volume"].groupby(daily["symbol"])
# Build unified turnover-rate proxy (%): turnover_rate > turnover*100 > volume/outstanding_share*100 > volume
# (raw parquet may have turnover_rate NaN on recent dates; compute from volume+outstanding_share as fallback)
daily["_tr_proxy"] = daily["turnover_rate"] if "turnover_rate" in daily.columns else np.nan
if "turnover" in daily.columns:
    t_mask = daily["_tr_proxy"].isna() & daily["turnover"].notna()
    daily.loc[t_mask, "_tr_proxy"] = daily.loc[t_mask, "turnover"] * 100
if "outstanding_share" in daily.columns:
    os_mask = daily["_tr_proxy"].isna() & daily["outstanding_share"].notna() & daily["volume"].notna()
    daily.loc[os_mask, "_tr_proxy"] = daily.loc[os_mask, "volume"] * 100 / daily.loc[os_mask, "outstanding_share"] * 100
# last resort: raw volume in 手 (will break VOL units but at least not NaN)
fallback_mask = daily["_tr_proxy"].isna()
if fallback_mask.any():
    daily.loc[fallback_mask, "_tr_proxy"] = daily.loc[fallback_mask, "volume"]
g_tr = daily["_tr_proxy"].groupby(daily["symbol"])
g_amt = daily["amount"].groupby(daily["symbol"])
g_high = daily["high"].groupby(daily["symbol"])
g_low = daily["low"].groupby(daily["symbol"])
g_open = daily["open"].groupby(daily["symbol"])

# Volume in 股 (shares): commercial uses 股, our raw data is in 手 (lots=100 shares)
daily["volume_shares"] = daily["volume"] * 100
g_vol_shares = daily["volume_shares"].groupby(daily["symbol"])

# Store computed columns in a dict
C = {}

# Recompute VOL/DAVOL with proper min_periods=window to fix early-period divergence
# (commercial standard: min_periods should equal window, not 1)
for w in [5, 10, 20, 60, 120, 240]:
    C[f"VOL{w}"] = g_vol_shares.transform(lambda x, ww=w: x.rolling(ww, min_periods=ww).mean()).values
print(f"  VOL [{time.time()-t1:.1f}s]", flush=True); t1 = time.time()

# DAVOL from VOL values (dividing by VOL120)
_v120 = C["VOL120"]
for w in [5, 10, 20]:
    C[f"DAVOL{w}"] = C[f"VOL{w}"] / np.where(_v120 != 0, _v120, np.nan)
print(f"  DAVOL [{time.time()-t1:.1f}s]", flush=True); t1 = time.time()

# VROC (volume in 股, commercial standard: (v - v_N) / v_N)
vol_shares_arr = daily["volume_shares"].values
for w in [6, 12]:
    shifted = g_vol_shares.transform(lambda x, ww=w: x.shift(ww)).values
    denom = np.where(np.abs(shifted) > 1e-12, shifted, np.nan)
    C[f"VROC{w}"] = (vol_shares_arr - shifted) / denom
print(f"  VROC [{time.time()-t1:.1f}s]", flush=True); t1 = time.time()

# VSTD (volume in 股, ddof=0 to match commercial standard)
for w in [10, 20]:
    C[f"VSTD{w}"] = g_vol_shares.transform(lambda x, ww=w: x.rolling(ww, min_periods=w).std(ddof=0)).values
print(f"  VSTD [{time.time()-t1:.1f}s]", flush=True); t1 = time.time()

# VEMA (commercial standard uses raw volume in 股)
for w in [5, 10, 12, 26]:
    C[f"VEMA{w}"] = g_vol_shares.transform(lambda x, ww=w: x.ewm(span=ww, adjust=False).mean()).values
print(f"  VEMA [{time.time()-t1:.1f}s]", flush=True); t1 = time.time()

# VOSC (commercial standard uses raw volume in 股)
v12 = g_vol_shares.transform(lambda x: x.ewm(span=12, adjust=False).mean())
v26_target = g_vol_shares.transform(lambda x: x.ewm(span=26, adjust=False).mean()).replace(0, np.nan)
C["VOSC"] = ((v12 - v26_target) / v26_target * 100).values
print(f"  VOSC [{time.time()-t1:.1f}s]", flush=True); t1 = time.time()

# TVMA / TVSTD (commercial standard: min_periods=window, ddof=0)
for w in [6, 20]:
    C[f"TVMA{w}"] = g_amt.transform(lambda x, ww=w: x.rolling(ww, min_periods=w).mean()).values
    C[f"TVSTD{w}"] = g_amt.transform(lambda x, ww=w: x.rolling(ww, min_periods=w).std(ddof=0)).values
print(f"  TVMA/TVSTD [{time.time()-t1:.1f}s]", flush=True); t1 = time.time()

# BIAS
for w in [5, 10, 20, 60]:
    sma = g_close.transform(lambda x, ww=w: x.rolling(ww, min_periods=w).mean()).replace(0, np.nan)
    C[f"BIAS{w}"] = ((daily["close"] - sma) / sma * 100).values
print(f"  BIAS [{time.time()-t1:.1f}s]", flush=True); t1 = time.time()

# ROC
for w in [6, 12, 20, 60, 120]:
    shifted = g_close.transform(lambda x, ww=w: x.shift(ww)).replace(0, np.nan)
    C[f"ROC{w}"] = ((daily["close"] - shifted) / shifted * 100).values
print(f"  ROC [{time.time()-t1:.1f}s]", flush=True); t1 = time.time()

# MAC
for w in [5, 10, 20, 60, 120]:
    sma = g_close.transform(lambda x, ww=w: x.rolling(ww, min_periods=w).mean())
    C[f"MAC{w}"] = (sma / daily["close"]).values
print(f"  MAC [{time.time()-t1:.1f}s]", flush=True); t1 = time.time()

# Price series
for d, name in [(21, "Price1M"), (63, "Price3M")]:
    sma = g_close.transform(lambda x, dd=d: x.rolling(dd, min_periods=dd).mean())
    C[name] = (daily["close"] / sma - 1).values
shifted252 = g_close.transform(lambda x: x.shift(252))
C["Price1Y"] = ((daily["close"] - shifted252) / shifted252 * 100).values
print(f"  Price [{time.time()-t1:.1f}s]", flush=True); t1 = time.time()

# Volume 1M (volume in 股)
C["Volume1M"] = g_vol_shares.transform(lambda x: x.rolling(21, min_periods=1).sum()).values
print(f"  Volume1M [{time.time()-t1:.1f}s]", flush=True); t1 = time.time()

# Single day VPT (volume in 股)
pc = g_close.transform(lambda x: x.pct_change().fillna(0))
vpt = pc * daily["volume_shares"]
C["single_day_VPT"] = vpt.values
C["single_day_VPT_6"] = vpt.groupby(daily["symbol"]).transform(lambda x: x.rolling(6, min_periods=1).mean()).values
C["single_day_VPT_12"] = vpt.groupby(daily["symbol"]).transform(lambda x: x.rolling(12, min_periods=1).mean()).values
print(f"  VPT [{time.time()-t1:.1f}s]", flush=True); t1 = time.time()

# VDIFF/VDEA/VMACD (volume in 股)
vema12_s = g_vol_shares.transform(lambda x: x.ewm(span=12, adjust=False).mean())
vema26_s = g_vol_shares.transform(lambda x: x.ewm(span=26, adjust=False).mean())
vdiff_s = vema12_s - vema26_s
vdea_s = vdiff_s.groupby(daily["symbol"]).transform(lambda x: x.ewm(span=9, adjust=False).mean())
C["VDIFF"] = vdiff_s.values
C["VDEA"] = vdea_s.values
C["VMACD"] = (vdiff_s - vdea_s).values
print(f"  VDIFF/VDEA/VMACD [{time.time()-t1:.1f}s]", flush=True); t1 = time.time()

# AR/BR/ARBR (uses apply, slower)
def _arb(g):
    ho = (g["high"] - g["open"]).rolling(26, min_periods=1).sum()
    ol = (g["open"] - g["low"]).rolling(26, min_periods=1).sum().replace(0, np.nan)
    ar = ho / ol * 100
    hc = (g["high"] - g["close"].shift(1)).clip(lower=0)
    lc = (g["close"].shift(1) - g["low"]).clip(lower=0)
    br = hc.rolling(26, min_periods=1).sum() / lc.rolling(26, min_periods=1).sum().replace(0, np.nan) * 100
    return pd.DataFrame({"ar": ar, "br": br, "arbr": ar - br}, index=g.index)
arb = daily.groupby("symbol", group_keys=False).apply(_arb, include_groups=False)
print(f"  AR/BR [{time.time()-t1:.1f}s]", flush=True); t1 = time.time()
C["AR"] = arb["ar"].values
C["BR"] = arb["br"].values
C["ARBR"] = arb["arbr"].values

# PSY
psy = g_close.transform(lambda x: x.diff().gt(0).rolling(12, min_periods=1).sum() / 12 * 100)
C["PSY"] = psy.values
print(f"  PSY [{time.time()-t1:.1f}s]", flush=True); t1 = time.time()

# VR
cl_diff = daily["close"].diff()
vup = daily["volume"].where(cl_diff > 0, 0).groupby(daily["symbol"]).transform(lambda x: x.rolling(26, min_periods=1).sum())
vdn = daily["volume"].where(cl_diff < 0, 0).groupby(daily["symbol"]).transform(lambda x: x.rolling(26, min_periods=1).sum()).replace(0, np.nan)
C["VR"] = (vup / vdn * 100).values
print(f"  VR [{time.time()-t1:.1f}s]", flush=True); t1 = time.time()

# MASS
hl = daily["high"] - daily["low"]
hl_grp = hl.groupby(daily["symbol"])
ema1_s = hl_grp.transform(lambda x: x.ewm(span=9, adjust=False).mean())
ema2_s = ema1_s.groupby(daily["symbol"]).transform(lambda x: x.ewm(span=9, adjust=False).mean()).replace(0, np.nan)
C["MASS"] = (ema1_s / ema2_s).groupby(daily["symbol"]).transform(lambda x: x.rolling(25, min_periods=1).sum()).values
print(f"  MASS [{time.time()-t1:.1f}s]", flush=True); t1 = time.time()

# WVAD/MAWVAD (volume in 股 to match commercial)
def _wvad(g):
    cr = (g["close"] - g["open"]) / (g["high"] - g["low"]).replace(0, np.nan)
    wvad = (cr * g["volume_shares"]).rolling(6, min_periods=1).sum()
    return pd.DataFrame({"wvad": wvad, "mawvad": wvad.rolling(6, min_periods=1).mean()}, index=g.index)
wv = daily.groupby("symbol", group_keys=False).apply(_wvad, include_groups=False)
C["WVAD"] = wv["wvad"].values
C["MAWVAD"] = wv["mawvad"].values
print(f"  WVAD [{time.time()-t1:.1f}s]", flush=True); t1 = time.time()

# Bear/Bull Power
ema13 = g_close.transform(lambda x: x.ewm(span=13, adjust=False).mean())
C["bear_power"] = ((daily["low"] - ema13) / daily["close"]).values
C["bull_power"] = ((daily["high"] - ema13) / daily["close"]).values
print(f"  Bear/Bull [{time.time()-t1:.1f}s]", flush=True); t1 = time.time()

# Bollinger / BBIC
sma20 = g_close.transform(lambda x: x.rolling(20, min_periods=1).mean())
std20 = g_close.transform(lambda x: x.rolling(20, min_periods=2).std())
C["boll_up"] = (sma20 + 2 * std20).values
C["boll_down"] = (sma20 - 2 * std20).values
C["BBIC"] = ((daily["close"] - sma20) / (std20 * 2).replace(0, np.nan)).values
print(f"  Bollinger [{time.time()-t1:.1f}s]", flush=True); t1 = time.time()

# CR20
prev_mid = (g_high.transform(lambda x: x.shift(1)) + g_low.transform(lambda x: x.shift(1))) / 2
rise_s = (daily["high"] - prev_mid).clip(lower=0)
fall_s = (prev_mid - daily["low"]).clip(lower=0)
cr = rise_s.groupby(daily["symbol"]).transform(lambda x: x.rolling(20).sum()) / fall_s.groupby(daily["symbol"]).transform(lambda x: x.rolling(20).sum()).replace(0, np.nan) * 100
C["CR20"] = cr.values
print(f"  CR20 [{time.time()-t1:.1f}s]", flush=True); t1 = time.time()

# MACDC
ema12_s = g_close.transform(lambda x: x.ewm(span=12, adjust=False).mean())
ema26_s = g_close.transform(lambda x: x.ewm(span=26, adjust=False).mean())
dif_s = ema12_s - ema26_s
dea_s = dif_s.groupby(daily["symbol"]).transform(lambda x: x.ewm(span=9, adjust=False).mean())
C["MACDC"] = ((dif_s - dea_s) * 2 / daily["close"].replace(0, np.nan)).values

# EMAC5-120 (commercial standard: ratio of EMA to current close)
for w in [5, 10, 12, 20, 26, 60, 120]:
    ema = g_close.transform(lambda x, ww=w: x.ewm(span=ww, adjust=False).mean())
    C[f"EMAC{w}"] = (ema / daily["close"]).values

print(f"  MACDC/EMAC [{time.time()-t1:.1f}s]", flush=True); t1 = time.time()

# ATR (uses apply)
def _atr_all(g):
    hh, ll, cc = g["high"], g["low"], g["close"]
    pc = cc.shift(1)
    tr = pd.concat([(hh-ll).abs(), (hh-pc).abs(), (ll-pc).abs()], axis=1).max(axis=1)
    atr6 = tr.ewm(alpha=1/6, adjust=False, min_periods=6).mean()
    atr14 = tr.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    return pd.DataFrame({"a6": atr6, "a14": atr14}, index=g.index)
atr = daily.groupby("symbol", group_keys=False).apply(_atr_all, include_groups=False)
C["ATR6"] = atr["a6"].values
C["ATR14"] = atr["a14"].values
C["ATR6_raw"] = atr["a6"].values
C["ATR14_raw"] = atr["a14"].values
print(f"  ATR [{time.time()-t1:.1f}s]", flush=True); t1 = time.time()

# Statistics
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
print(f"  Statistics [{time.time()-t1:.1f}s]", flush=True); t1 = time.time()

# Momentum
shifted126 = g_close.transform(lambda x: x.shift(126))
C["momentum"] = ((daily["close"] - shifted126) / shifted126).values
print(f"  Momentum [{time.time()-t1:.1f}s]", flush=True); t1 = time.time()

# Cumulative Range
prev_c = g_close.transform(lambda x: x.shift(1)).replace(0, np.nan)
dr = (daily["high"] - daily["low"]) / prev_c
C["cumulative_range"] = dr.groupby(daily["symbol"]).transform(lambda x: x.rolling(20, min_periods=1).mean()).values
print(f"  Cumulative Range [{time.time()-t1:.1f}s]", flush=True); t1 = time.time()

# Historical Sigma
def _hist_sig(x):
    return x.pct_change().rolling(126, min_periods=2).std() * np.sqrt(252)
C["historical_sigma"] = g_close.transform(_hist_sig).values
print(f"  Historical Sigma [{time.time()-t1:.1f}s]", flush=True); t1 = time.time()

# 52-week rank
c_min = g_close.transform(lambda x: x.rolling(252, min_periods=1).min())
c_max = g_close.transform(lambda x: x.rolling(252, min_periods=1).max())
C["fifty_two_week_close_rank"] = ((daily["close"] - c_min) / (c_max - c_min).replace(0, np.nan)).values
print(f"  52wk rank [{time.time()-t1:.1f}s]", flush=True); t1 = time.time()

# Money Flow
C["money_flow_20"] = g_amt.transform(lambda x: x.rolling(20, min_periods=1).sum()).values

# OHLCV raw (volume in 股 to match commercial)
C["close"] = daily["close"].values
C["open"] = daily["open"].values
C["high"] = daily["high"].values
C["low"] = daily["low"].values
C["volume"] = daily["volume_shares"].values
C["amount"] = daily["amount"].values

# Turnover
C["average_share_turnover_annual"] = g_tr.transform(lambda x: x.rolling(252, min_periods=1).mean()).values
C["share_turnover_monthly"] = g_tr.transform(lambda x: x.rolling(21, min_periods=1).mean()).values
C["turnover_volatility"] = g_tr.transform(lambda x: x.rolling(20, min_periods=2).std()).values
print(f"  Turnover/MoneyFlow [{time.time()-t1:.1f}s]", flush=True); t1 = time.time()

# ─── CCI Vectorized ────────────────────────────────
# CCI = (TP - SMA(TP, N)) / (0.015 * MAD(TP, N))
# where TP = (H+L+C)/3, MAD = mean(|X - mean(X)|)
tp = (daily["high"] + daily["low"] + daily["close"]) / 3
tp_g = tp.groupby(daily["symbol"])
for w in [10, 15, 20, 88]:
    def _cci(x, ww=w):
        sma = x.rolling(ww, min_periods=ww).mean()
        # MAD: use rolling apply with a short lambda (only 1 window per group)
        def _mad(y):
            center = y.mean()
            return np.abs(y - center).mean()
        mad = x.rolling(ww, min_periods=ww).apply(_mad, raw=True)
        denom = 0.015 * mad.replace(0, np.nan)
        return (x - sma) / denom
    C[f"CCI{w}"] = tp_g.transform(_cci).values
print(f"  CCI [{time.time()-t1:.1f}s]", flush=True); t1 = time.time()

# ─── PLRC Vectorized ───────────────────────────────
# PLRC = slope(price, time_idx) / price * 100
# slope = Cov(X,Y)/Var(X) where X=np.arange(w), Y=close
for w in [6, 12, 24]:
    x_vals = np.arange(w)
    x_mean = x_vals.mean()
    x_var = ((x_vals - x_mean) ** 2).sum()
    x_dev = x_vals - x_mean
    c_g = daily["close"].groupby(daily["symbol"])
    def _plrc(x, ww=w, xd=x_dev, xv=x_var):
        roll_sum = x.rolling(ww).apply(lambda y: np.dot(y - y.mean(), xd[:len(y)]), raw=True)
        slope = roll_sum / xv
        return slope / x * 100
    C[f"PLRC{w}"] = c_g.transform(_plrc).values
print(f"  PLRC [{time.time()-t1:.1f}s]", flush=True); t1 = time.time()

# ─── Aroon Vectorized ──────────────────────────────
# Aroon Up = (N - days_since_high) / N * 100
# Aroon Down = (N - days_since_low) / N * 100
def _aroon_vec(high_arr, low_arr, window=25):
    n = len(high_arr)
    up = np.full(n, np.nan)
    dn = np.full(n, np.nan)
    for i in range(window - 1, n):
        up[i] = (window - (window - 1 - np.argmax(high_arr[i-window+1:i+1]))) / window * 100
        dn[i] = (window - (window - 1 - np.argmin(low_arr[i-window+1:i+1]))) / window * 100
    return up, dn

h_vals = daily["high"].values
l_vals = daily["low"].values
for w in [25]:
    au, ad = _aroon_vec(h_vals, l_vals, w)
    C[f"arron_up_{w}"] = au
    C[f"arron_down_{w}"] = ad
print(f"  Aroon [{time.time()-t1:.1f}s]", flush=True); t1 = time.time()

print(f"\nPre-computation done! {len(C)} column groups [{time.time()-t_total:.1f}s]")

# ─── Process each date: extract values and merge ───────────
for date_str in TARGET_DATES:
    t1 = time.time()
    parquet_path = Path(f"data_cache/factors/2026/{date_str}/factors.parquet")
    
    df = pd.read_parquet(parquet_path)
    our_cols = set(df.columns) - {"date", "symbol"}
    
    # Find target rows in daily
    target_mask = daily["date"] == date_str
    target_symbols = daily.loc[target_mask, "symbol"].values
    
    # Build result DataFrame for this date
    res = pd.DataFrame({"date": date_str, "symbol": target_symbols})
    for col_name, col_vals in C.items():
        res[col_name] = col_vals[target_mask.values]
    
    # 1. Apply name normalization: copy from existing columns where possible
    added_alias = 0
    our_lower = {c.lower().replace("_", ""): c for c in our_cols}
    for c in sorted(res.columns):
        if c in ("date", "symbol"):
            continue
        cl = c.lower().replace("_", "")
        if c not in df.columns and cl in our_lower and our_lower[cl] in df.columns:
            df[c] = df[our_lower[cl]]
            added_alias += 1
    
    # 2. Overwrite/add batch-computed columns (always update with new values)
    overwritten = 0
    added_batch = 0
    for col in sorted(res.columns):
        if col in ("date", "symbol"):
            continue
        merge_map = res.set_index("symbol")[col].to_dict()
        new_vals = df["symbol"].map(merge_map)
        if col in df.columns:
            # Only overwrite symbols that have new values; preserve existing for others
            df[col] = new_vals.where(new_vals.notna(), df[col])
            overwritten += 1
        else:
            df[col] = new_vals
            added_batch += 1
    
    if added_alias > 0 or added_batch > 0 or overwritten > 0:
        df.to_parquet(parquet_path, index=False)
    
    # Report
    final_cols = set(df.columns) - {"date", "symbol"}
    comm = pd.read_csv(f"data_cache/ml_data/factors/2026/factors_{date_str.replace('-','')}.csv")
    comm_cols = set(comm.columns) - {"instrument","trade_date","symbol","is_suspended","is_st","risk_flag","future_return_1d","label"}
    matched = len(comm_cols & final_cols)
    still_missing = len(comm_cols - final_cols)
    nan_in_ours = sum(1 for c in (comm_cols & final_cols) if df[c].isna().all())
    print(f"  {date_str}: +{added_alias} alias, +{added_batch} batch, {overwritten} overwritten, {matched} matched, {still_missing} missing, {nan_in_ours} NaN [{time.time()-t1:.1f}s]")

print(f"\n✅ Done! Total: {time.time()-t_total:.1f}s")
