"""Efficient batch augmentation of factor parquet files for April 2026.

Approach:
1. Load ALL OHLCV data once (takes ~13s)
2. Per date, compute missing batch columns using groupby/transform
3. Merge into parquet

Usage:
    python3 analysis_factors/scripts/efficient_augment.py
"""
import sys, glob, logging, time
from pathlib import Path
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger('augment')
logger.setLevel(logging.INFO)

# ─── Config ─────────────────────────────────────────────────
TARGET_DATES = sorted([
    d.name for d in Path("data_cache/factors/2026").iterdir()
    if d.is_dir() and d.name.startswith("2026-04")
])

print(f"Processing {len(TARGET_DATES)} dates: {TARGET_DATES[0]} ~ {TARGET_DATES[-1]}")

# ─── Load all OHLCV data once ──────────────────────────────
t_total = time.time()

comm_sample = pd.read_csv(sorted(glob.glob("data_cache/ml_data/factors/2026/factors_*.csv"))[0])
all_syms = set(comm_sample['instrument'].str.replace('.XSHE','.SZ').str.replace('.XSHG','.SH'))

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
        if not seg.empty:
            frames.append(seg)

daily_all = pd.concat(frames, ignore_index=True)
daily_all["date"] = pd.to_datetime(daily_all["date"]).dt.strftime("%Y-%m-%d")
daily_all = daily_all.drop_duplicates(subset=["symbol", "date"], keep="last")
daily_all = daily_all.sort_values(["symbol", "date"]).reset_index(drop=True)
for col in ["open", "high", "low", "close", "volume", "amount", "turnover_rate"]:
    if col not in daily_all.columns:
        daily_all[col] = np.nan
print(f"OHLCV: {len(daily_all)} rows, {daily_all['date'].nunique()} days [{time.time()-t0:.1f}s]")

# Pre-create groupby objects (shared across dates once)
grp_close = daily_all["close"].groupby(daily_all["symbol"])
grp_vol = daily_all["volume"].groupby(daily_all["symbol"])
grp_tr = daily_all["turnover_rate"].groupby(daily_all["symbol"]) if "turnover_rate" in daily_all.columns else grp_vol
grp_amt = daily_all["amount"].groupby(daily_all["symbol"])
grp_high = daily_all["high"].groupby(daily_all["symbol"])
grp_low = daily_all["low"].groupby(daily_all["symbol"])
grp_open = daily_all["open"].groupby(daily_all["symbol"])

# ─── Helper to compute all batch columns for one date ──────
BATCH_COLUMNS = [
    "BIAS5","BIAS10","BIAS20","BIAS60",
    "ROC6","ROC12","ROC20","ROC60","ROC120",
    "MAC5","MAC10","MAC20","MAC60","MAC120",
    "VOL5","VOL10","VOL20","VOL60","VOL120","VOL240",
    "DAVOL5","DAVOL10","DAVOL20",
    "VROC6","VROC12",
    "VSTD10","VSTD20",
    "VEMA5","VEMA10","VEMA12","VEMA26",
    "VOSC",
    "TVMA6","TVMA20","TVSTD6","TVSTD20",
    "Price1M","Price3M","Price1Y",
    "Variance20","Variance60","Variance120",
    "Skewness20","Skewness60","Skewness120",
    "Kurtosis20","Kurtosis60","Kurtosis120",
    "sharpe_ratio_20","sharpe_ratio_60","sharpe_ratio_120",
    "PSY","MASS","VR",
    "CR20","BBIC","MACDC",
    "WVAD","MAWVAD",
    "VDIFF","VDEA","VMACD",
    "AR","BR","ARBR",
    "bear_power","bull_power",
    "boll_up","boll_down",
    "Volume1M",
    "single_day_VPT","single_day_VPT_6","single_day_VPT_12",
    "arron_up_25","arron_down_25",
    "ATR6","ATR14","ATR6_raw","ATR14_raw",
    "cumulative_range","historical_sigma","momentum",
    "fifty_two_week_close_rank","money_flow_20",
    "close","open","high","low","volume","amount",
    "EMAC120",
    "average_share_turnover_annual","share_turnover_monthly","turnover_volatility",
    "CCI10","CCI15","CCI20","CCI88",
    "PLRC6","PLRC12","PLRC24",
]

def compute_batch_for_date(daily, date_str):
    """Compute all batch commercial columns for a single date."""
    target_mask = daily["date"] == date_str
    target_idx = daily.index[target_mask]
    n = len(target_idx)
    result = {}
    
    close = daily["close"]
    high = daily["high"]
    low = daily["low"]
    open_p = daily["open"]
    volume = daily["volume"]
    amount = daily["amount"]
    tr = daily["turnover_rate"] if "turnover_rate" in daily.columns else volume
    c = daily["close"]
    
    # VOL
    for w in [5, 10, 20, 60, 120, 240]:
        s = grp_tr.transform(lambda x, ww=w: x.rolling(ww, min_periods=1).mean())
        result[f"VOL{w}"] = s.values
    
    # DAVOL
    vol120 = grp_tr.transform(lambda x: x.rolling(120, min_periods=1).mean()).replace(0, np.nan)
    for w in [5, 10, 20]:
        vw = grp_tr.transform(lambda x, ww=w: x.rolling(ww, min_periods=1).mean())
        result[f"DAVOL{w}"] = (vw / vol120).values
    
    # VROC
    for w in [6, 12]:
        shifted = grp_tr.transform(lambda x, ww=w: x.shift(ww)).replace(0, np.nan)
        result[f"VROC{w}"] = ((tr - shifted) / shifted * 100).values
    
    # VSTD
    for w in [10, 20]:
        s = grp_vol.transform(lambda x, ww=w: x.rolling(ww, min_periods=2).std())
        result[f"VSTD{w}"] = s.values
    
    # VEMA
    for w in [5, 10, 12, 26]:
        s = grp_tr.transform(lambda x, ww=w: x.ewm(span=ww, adjust=False).mean())
        result[f"VEMA{w}"] = s.values
    
    # VOSC
    v12 = grp_tr.transform(lambda x: x.ewm(span=12, adjust=False).mean())
    v26 = grp_tr.transform(lambda x: x.ewm(span=26, adjust=False).mean()).replace(0, np.nan)
    result["VOSC"] = ((v12 - v26) / v26 * 100).values
    
    # TVMA/TVSTD
    for w in [6, 20]:
        result[f"TVMA{w}"] = grp_amt.transform(lambda x, ww=w: x.rolling(ww, min_periods=1).mean()).values
        result[f"TVSTD{w}"] = grp_amt.transform(lambda x, ww=w: x.rolling(ww, min_periods=2).std()).values
    
    # BIAS
    for w in [5, 10, 20, 60]:
        sma = grp_close.transform(lambda x, ww=w: x.rolling(ww, min_periods=w).mean()).replace(0, np.nan)
        result[f"BIAS{w}"] = ((close - sma) / sma * 100).values
    
    # ROC
    for w in [6, 12, 20, 60, 120]:
        shifted = grp_close.transform(lambda x, ww=w: x.shift(ww)).replace(0, np.nan)
        result[f"ROC{w}"] = ((close - shifted) / shifted * 100).values
    
    # MAC
    for w in [5, 10, 20, 60, 120]:
        sma = grp_close.transform(lambda x, ww=w: x.rolling(ww, min_periods=w).mean())
        result[f"MAC{w}"] = (sma / close).values
    
    # Price series
    for d, name in [(21, "Price1M"), (63, "Price3M")]:
        sma = grp_close.transform(lambda x, dd=d: x.rolling(dd, min_periods=dd).mean())
        result[name] = (close / sma - 1).values
    shifted252 = grp_close.transform(lambda x: x.shift(252))
    result["Price1Y"] = ((close - shifted252) / shifted252 * 100).values
    
    # Volume 1M
    result["Volume1M"] = grp_vol.transform(lambda x: x.rolling(21, min_periods=1).sum()).values
    
    # Single day VPT
    pc = grp_close.transform(lambda x: x.pct_change().fillna(0))
    vpt = pc * volume
    result["single_day_VPT"] = vpt.values
    result["single_day_VPT_6"] = vpt.groupby(daily["symbol"]).transform(lambda x: x.rolling(6, min_periods=1).mean()).values
    result["single_day_VPT_12"] = vpt.groupby(daily["symbol"]).transform(lambda x: x.rolling(12, min_periods=1).mean()).values
    
    # VDIFF/VDEA/VMACD
    vema12_s = grp_tr.transform(lambda x: x.ewm(span=12, adjust=False).mean())
    vema26_s = grp_tr.transform(lambda x: x.ewm(span=26, adjust=False).mean())
    vdiff_s = vema12_s - vema26_s
    vdea_s = vdiff_s.groupby(daily["symbol"]).transform(lambda x: x.ewm(span=9, adjust=False).mean())
    result["VDIFF"] = vdiff_s.values
    result["VDEA"] = vdea_s.values
    result["VMACD"] = (vdiff_s - vdea_s).values
    
    # AR/BR/ARBR
    def _arb(g):
        ho = (g["high"] - g["open"]).rolling(26, min_periods=1).sum()
        ol = (g["open"] - g["low"]).rolling(26, min_periods=1).sum().replace(0, np.nan)
        ar = ho / ol * 100
        hc = (g["high"] - g["close"].shift(1)).clip(lower=0)
        lc = (g["close"].shift(1) - g["low"]).clip(lower=0)
        br = hc.rolling(26, min_periods=1).sum() / lc.rolling(26, min_periods=1).sum().replace(0, np.nan) * 100
        return pd.DataFrame({"ar": ar, "br": br, "arbr": ar - br}, index=g.index)
    arb = daily.groupby("symbol", group_keys=False).apply(_arb, include_groups=False)
    result["AR"] = arb["ar"].values
    result["BR"] = arb["br"].values
    result["ARBR"] = arb["arbr"].values
    
    # PSY
    psy = grp_close.transform(lambda x: x.diff().gt(0).rolling(12, min_periods=1).sum() / 12 * 100)
    result["PSY"] = psy.values
    
    # VR
    vup = volume.where(close.diff() > 0, 0).groupby(daily["symbol"]).transform(lambda x: x.rolling(26, min_periods=1).sum())
    vdn = volume.where(close.diff() < 0, 0).groupby(daily["symbol"]).transform(lambda x: x.rolling(26, min_periods=1).sum()).replace(0, np.nan)
    result["VR"] = (vup / vdn * 100).values
    
    # MASS
    hl = high - low
    hl_grp = hl.groupby(daily["symbol"])
    ema1_s = hl_grp.transform(lambda x: x.ewm(span=9, adjust=False).mean())
    ema2_s = ema1_s.groupby(daily["symbol"]).transform(lambda x: x.ewm(span=9, adjust=False).mean()).replace(0, np.nan)
    result["MASS"] = (ema1_s / ema2_s).groupby(daily["symbol"]).transform(lambda x: x.rolling(25, min_periods=1).sum()).values
    
    # WVAD/MAWVAD
    def _wvad(g):
        cr = (g["close"] - g["open"]) / (g["high"] - g["low"]).replace(0, np.nan)
        wvad = (cr * g["volume"]).rolling(6, min_periods=1).sum()
        return pd.DataFrame({"wvad": wvad, "mawvad": wvad.rolling(6, min_periods=1).mean()}, index=g.index)
    wv = daily.groupby("symbol", group_keys=False).apply(_wvad, include_groups=False)
    result["WVAD"] = wv["wvad"].values
    result["MAWVAD"] = wv["mawvad"].values
    
    # Bear/Bull Power
    ema13 = grp_close.transform(lambda x: x.ewm(span=13, adjust=False).mean())
    result["bear_power"] = ((low - ema13) / close).values
    result["bull_power"] = ((high - ema13) / close).values
    
    # Bollinger
    sma20 = grp_close.transform(lambda x: x.rolling(20, min_periods=1).mean())
    std20 = grp_close.transform(lambda x: x.rolling(20, min_periods=2).std())
    result["boll_up"] = (sma20 + 2 * std20).values
    result["boll_down"] = (sma20 - 2 * std20).values
    result["BBIC"] = ((close - sma20) / (std20 * 2).replace(0, np.nan)).values
    
    # CR20
    prev_mid = (grp_high.transform(lambda x: x.shift(1)) + grp_low.transform(lambda x: x.shift(1))) / 2
    rise_s = (high - prev_mid).clip(lower=0)
    fall_s = (prev_mid - low).clip(lower=0)
    cr = rise_s.groupby(daily["symbol"]).transform(lambda x: x.rolling(20).sum()) / fall_s.groupby(daily["symbol"]).transform(lambda x: x.rolling(20).sum()).replace(0, np.nan) * 100
    result["CR20"] = cr.values
    
    # MACDC
    ema12_s = grp_close.transform(lambda x: x.ewm(span=12, adjust=False).mean())
    ema26_s = grp_close.transform(lambda x: x.ewm(span=26, adjust=False).mean())
    dif_s = ema12_s - ema26_s
    dea_s = dif_s.groupby(daily["symbol"]).transform(lambda x: x.ewm(span=9, adjust=False).mean())
    result["MACDC"] = ((dif_s - dea_s) * 2 / close.replace(0, np.nan)).values
    
    # EMAC120
    ema120 = grp_close.transform(lambda x: x.ewm(span=120, adjust=False).mean())
    result["EMAC120"] = (ema120 / close).values
    
    # ATR / ATR_raw
    def _atr_all(g):
        hh, ll, cc = g["high"], g["low"], g["close"]
        pc = cc.shift(1)
        tr = pd.concat([(hh-ll).abs(), (hh-pc).abs(), (ll-pc).abs()], axis=1).max(axis=1)
        atr6 = tr.ewm(alpha=1/6, adjust=False, min_periods=6).mean()
        atr14 = tr.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
        return pd.DataFrame({"atr6": atr6, "atr14": atr14}, index=g.index)
    atr = daily.groupby("symbol", group_keys=False).apply(_atr_all, include_groups=False)
    result["ATR6"] = atr["atr6"].values
    result["ATR14"] = atr["atr14"].values
    result["ATR6_raw"] = atr["atr6"].values
    result["ATR14_raw"] = atr["atr14"].values
    
    # Statistics
    ret = grp_close.transform(lambda x: x.pct_change())
    rf = 0.03 / 252
    for w in [20, 60, 120]:
        rw = ret.groupby(daily["symbol"])
        result[f"Variance{w}"] = rw.transform(lambda x, ww=w: x.rolling(ww, min_periods=ww).var() * 252).values
        result[f"Skewness{w}"] = rw.transform(lambda x, ww=w: x.rolling(ww, min_periods=ww).skew()).values
        result[f"Kurtosis{w}"] = rw.transform(lambda x, ww=w: x.rolling(ww, min_periods=ww).kurt()).values
        mn = rw.transform(lambda x, ww=w: x.rolling(ww, min_periods=ww).mean())
        sd = rw.transform(lambda x, ww=w: x.rolling(ww, min_periods=ww).std()).replace(0, np.nan)
        result[f"sharpe_ratio_{w}"] = ((mn - rf) / sd * np.sqrt(252)).values
    
    # Momentum
    shifted126 = grp_close.transform(lambda x: x.shift(126))
    result["momentum"] = ((close - shifted126) / shifted126).values
    
    # Cumulative Range
    prev_c = grp_close.transform(lambda x: x.shift(1)).replace(0, np.nan)
    dr = (high - low) / prev_c
    result["cumulative_range"] = dr.groupby(daily["symbol"]).transform(lambda x: x.rolling(20, min_periods=1).mean()).values
    
    # Historical Sigma
    def _hist_sig(x):
        return x.pct_change().rolling(126, min_periods=2).std() * np.sqrt(252)
    result["historical_sigma"] = grp_close.transform(_hist_sig).values
    
    # 52-week rank
    c_min = grp_close.transform(lambda x: x.rolling(252, min_periods=1).min())
    c_max = grp_close.transform(lambda x: x.rolling(252, min_periods=1).max())
    result["fifty_two_week_close_rank"] = ((close - c_min) / (c_max - c_min).replace(0, np.nan)).values
    
    # Money Flow
    result["money_flow_20"] = grp_amt.transform(lambda x: x.rolling(20, min_periods=1).sum()).values
    
    # OHLCV raw
    for col in ["close", "open", "high", "low", "volume", "amount"]:
        result[col] = daily[col].values
    
    # Turnover
    result["average_share_turnover_annual"] = grp_tr.transform(lambda x: x.rolling(252, min_periods=1).mean()).values
    result["share_turnover_monthly"] = grp_tr.transform(lambda x: x.rolling(21, min_periods=1).mean()).values
    result["turnover_volatility"] = grp_tr.transform(lambda x: x.rolling(20, min_periods=2).std()).values
    
    # CCI
    tp = (high + low + close) / 3
    tp_grp = tp.groupby(daily["symbol"])
    for w in [10, 15, 20, 88]:
        sma_tp = tp_grp.transform(lambda x, ww=w: x.rolling(ww, min_periods=ww).mean())
        mad_tp = tp_grp.transform(lambda x, ww=w: x.rolling(ww, min_periods=ww).apply(lambda y: np.abs(y - y.mean()).mean(), raw=False)).replace(0, np.nan)
        result[f"CCI{w}"] = ((tp - sma_tp) / (0.015 * mad_tp)).values
    
    # PLRC
    for w in [6, 12, 24]:
        def _plrc(col, ww=w):
            def _apply(x):
                xc = x.dropna()
                if len(xc) < ww: return np.nan
                try:
                    slope = np.polyfit(np.arange(ww), xc.iloc[:ww], 1)[0]
                    return slope / xc.iloc[-1] * 100 if xc.iloc[-1] != 0 else np.nan
                except:
                    return np.nan
            return col.rolling(ww, min_periods=ww).apply(_apply, raw=False)
        result[f"PLRC{w}"] = grp_close.transform(_plrc).values
    
    # Aroon
    def _aroon(g, ww=25):
        hh = g["high"].rolling(ww, min_periods=ww).apply(lambda x: ww - 1 - x.values.argmax() if len(x) == ww else np.nan, raw=False)
        ll = g["low"].rolling(ww, min_periods=ww).apply(lambda x: ww - 1 - x.values.argmin() if len(x) == ww else np.nan, raw=False)
        return pd.DataFrame({"up": (ww - hh) / ww * 100, "down": (ww - ll) / ww * 100}, index=g.index)
    aroon = daily.groupby("symbol", group_keys=False).apply(lambda g: _aroon(g, 25), include_groups=False)
    result["arron_up_25"] = aroon["up"].values
    result["arron_down_25"] = aroon["down"].values
    
    # Build output for target date only
    out = pd.DataFrame({"date": date_str, "symbol": daily.loc[target_idx, "symbol"].values})
    for col_name, col_vals in result.items():
        out[col_name] = col_vals[target_idx]
    
    return out

# ─── Process each date ──────────────────────────────────────
for date_str in TARGET_DATES:
    t1 = time.time()
    parquet_path = Path(f"data_cache/factors/2026/{date_str}/factors.parquet")
    comm_path = Path(f"data_cache/ml_data/factors/2026/factors_{date_str.replace('-','')}.csv")
    
    if not parquet_path.exists() or not comm_path.exists():
        logger.warning(f"Skipping {date_str}: missing parquet or commercial CSV")
        continue
    
    # Load current parquet
    df = pd.read_parquet(parquet_path)
    our_cols = set(df.columns) - {"date", "symbol"}
    
    # Find missing commercial columns
    comm = pd.read_csv(comm_path)
    comm["symbol"] = comm["instrument"].str.replace(".XSHE",".SZ").str.replace(".XSHG","SH")
    comm_cols = set(comm.columns) - {"instrument","trade_date","symbol","is_suspended","is_st","risk_flag","future_return_1d","label"}
    
    missing = comm_cols - our_cols
    if not missing:
        print(f"  {date_str}: nothing missing, skipping")
        continue
    
    # Apply simple name normalization aliases first
    our_lower = {c.lower(): c for c in our_cols}
    alias_added = 0
    for c in list(missing):
        cl = c.lower()
        found = False
        if cl in our_lower:
            df[c] = df[our_lower[cl]]
            alias_added += 1
            found = True
        else:
            for ok, ov in our_lower.items():
                if ok.replace("_","") == cl.replace("_",""):
                    df[c] = df[ov]
                    alias_added += 1
                    found = True
                    break
        if found:
            missing.remove(c)
    
    if alias_added:
        df.to_parquet(parquet_path, index=False)
        our_cols = set(df.columns) - {"date", "symbol"}
    
    # Batch-computable still missing
    batch_needed = [c for c in missing if c in BATCH_COLUMNS]
    if not batch_needed:
        print(f"  {date_str}: +{alias_added} alias, {len(missing)} still missing (financial)")
        continue
    
    # Filter daily data up to this date
    daily = daily_all[daily_all["date"] <= date_str].copy()
    
    # Compute batch columns
    batch_df = compute_batch_for_date(daily, date_str)
    
    # Merge into parquet
    batch_added = 0
    for col in batch_df.columns:
        if col not in ("date", "symbol") and col in missing:
            if col not in df.columns:
                merge_map = batch_df.set_index("symbol")[col].to_dict()
                df[col] = df["symbol"].map(merge_map)
                batch_added += 1
    
    if batch_added > 0:
        df.to_parquet(parquet_path, index=False)
    
    # Report
    our_final = set(df.columns) - {"date", "symbol"}
    still_missing = len(comm_cols - our_final)
    print(f"  {date_str}: +{alias_added} alias, +{batch_added} batch, {still_missing} still missing [{time.time()-t1:.1f}s]")

print(f"\n✅ Done! Total time: {time.time()-t_total:.1f}s")
