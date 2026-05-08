"""Quick augmentation: add missing commercial columns to factor parquet files.

Strategy: 
1. First apply name normalization (29 columns)
2. For truly missing batch-computable columns, compute per-symbol from OHLCV history
3. Avoid full groupby by computing per-symbol in a loop

Usage:
    python3 analysis_factors/scripts/quick_augment.py [date]
"""
import sys, glob, logging, time
from pathlib import Path
import numpy as np
import pandas as pd

_proj = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_proj))

DATE = sys.argv[1] if len(sys.argv) > 1 else "2026-04-29"
print(f"Processing {DATE}...")
t0 = time.time()

# ─── 1. Load data ───────────────────────────────────────────
parquet_path = Path(f"data_cache/factors/2026/{DATE}/factors.parquet")
comm_path = Path(f"data_cache/ml_data/factors/2026/factors_{DATE.replace('-','')}.csv")

df = pd.read_parquet(parquet_path)
our_cols = set(df.columns) - {"date", "symbol"}

comm = pd.read_csv(comm_path)
comm["symbol"] = comm["instrument"].str.replace(".XSHE",".SZ").str.replace(".XSHG",".SH")
comm_cols = set(comm.columns) - {"instrument","trade_date","symbol","is_suspended","is_st","risk_flag","future_return_1d","label"}
missing = comm_cols - our_cols

print(f"  Our columns: {len(our_cols)}, Missing: {len(missing)}")

# ─── 2. Name normalization aliases ───────────────────────────
our_lower = {c.lower(): c for c in our_cols}
alias_added = 0
for c in sorted(missing):
    cl = c.lower()
    if cl in our_lower:
        df[c] = df[our_lower[cl]]
        alias_added += 1
    else:
        cl_ns = cl.replace('_', '')
        for ok, ov in our_lower.items():
            if ok.replace('_', '') == cl_ns:
                df[c] = df[ov]
                alias_added += 1
                break

if alias_added:
    print(f"  Name normalization: +{alias_added} columns")

# ─── 3. Batch-computable from OHLCV ──────────────────────────
# Re-check missing after alias
our_cols_after = set(df.columns) - {"date", "symbol"}
still_missing = comm_cols - our_cols_after

# Load OHLCV history for symbols that have data
syms = df["symbol"].unique().tolist()
base = "data_cache/market_data/daily/stock_daily"
start = (pd.Timestamp(DATE) - pd.Timedelta(days=600)).strftime("%Y-%m-%d")

all_parts = sorted(glob.glob(f"{base}/date=*"))
frames = []
for p in all_parts:
    dt = p.split("date=")[1]
    if start <= dt <= DATE:
        seg = pd.read_parquet(f"{p}/data.parquet")
        seg = seg[seg["adjust"] == "qfq"] if "adjust" in seg.columns else seg
        if not seg.empty:
            frames.append(seg)

daily = pd.concat(frames, ignore_index=True)
daily["date"] = pd.to_datetime(daily["date"]).dt.strftime("%Y-%m-%d")
daily = daily.drop_duplicates(subset=["symbol", "date"], keep="last")
daily = daily.sort_values(["symbol", "date"]).reset_index(drop=True)
for col in ["date", "symbol", "open", "high", "low", "close", "volume", "amount", "turnover_rate"]:
    if col not in daily.columns:
        daily[col] = np.nan

# Per-symbol computation is faster than groupby for selected columns
target_symbols = daily[daily["date"] == DATE]["symbol"].unique()
print(f"  OHLCV history: {len(daily)} rows, {len(target_symbols)} target symbols")

# Compute missing columns per symbol
batch_cols_to_compute = {
    "BIAS5", "BIAS10", "BIAS20", "BIAS60",
    "ROC6", "ROC12", "ROC20", "ROC60", "ROC120",
    "MAC5", "MAC10", "MAC20", "MAC60", "MAC120",
    "VOL5", "VOL10", "VOL20", "VOL60", "VOL120", "VOL240",
    "DAVOL5", "DAVOL10", "DAVOL20",
    "VROC6", "VROC12",
    "VSTD10", "VSTD20",
    "VEMA5", "VEMA10", "VEMA12", "VEMA26",
    "VOSC",
    "TVMA6", "TVMA20",
    "TVSTD6", "TVSTD20",
    "Price1M", "Price3M", "Price1Y",
    "Variance20", "Variance60", "Variance120",
    "Skewness20", "Skewness60", "Skewness120",
    "Kurtosis20", "Kurtosis60", "Kurtosis120",
    "sharpe_ratio_20", "sharpe_ratio_60", "sharpe_ratio_120",
    "PSY", "MASS", "VR",
    "CR20", "BBIC", "MACDC", "EMAC120",
    "WVAD", "MAWVAD",
    "VDIFF", "VDEA", "VMACD",
    "AR", "BR", "ARBR",
    "bear_power", "bull_power",
    "boll_up", "boll_down",
    "PLRC6", "PLRC12", "PLRC24",
    "Volume1M",
    "single_day_VPT", "single_day_VPT_6", "single_day_VPT_12",
    "arron_up_25", "arron_down_25",
    "ATR6", "ATR14", "ATR6_raw", "ATR14_raw",
    "cumulative_range", "historical_sigma", "momentum",
    "fifty_two_week_close_rank", "money_flow_20",
    "close", "open", "high", "low", "volume", "amount",
    "Rank1M",
    "average_share_turnover_annual", "share_turnover_monthly",
    "turnover_volatility",
    "CCI10", "CCI15", "CCI20", "CCI88",
    "sharpe_ratio_20", "sharpe_ratio_60", "sharpe_ratio_120",
}

actually_compute = [c for c in still_missing if c in batch_cols_to_compute]
print(f"  Batch-computable still missing: {len(actually_compute)}")
if not actually_compute:
    print(f"  Remaining: {len(still_missing)} (financial/predicted/other)")
    df.to_parquet(parquet_path, index=False)
    print(f"  Done! {time.time()-t0:.1f}s")
    sys.exit(0)

# Compute per symbol
result_rows = []
for sym in target_symbols:
    sym_data = daily[daily["symbol"] == sym].copy()
    if len(sym_data) < 60:
        continue
    sym_data = sym_data.set_index("date")
    row = {"symbol": sym}
    
    # Close series
    c = sym_data["close"].astype(float)
    h = sym_data["high"].astype(float)
    l = sym_data["low"].astype(float)
    o = sym_data["open"].astype(float)
    v = sym_data["volume"].astype(float)
    amt = sym_data["amount"].astype(float)
    tr = sym_data["turnover_rate"].astype(float) if "turnover_rate" in sym_data.columns else v
    
    latest = sym_data.iloc[-1]
    
    # BIAS
    for w in [5, 10, 20, 60]:
        sma = c.rolling(w, min_periods=w).mean()
        row[f"BIAS{w}"] = (c.iloc[-1] - sma.iloc[-1]) / sma.iloc[-1] * 100 if not np.isnan(sma.iloc[-1]) and sma.iloc[-1] != 0 else np.nan
    
    # ROC
    for w in [6, 12, 20, 60, 120]:
        shifted = c.shift(w)
        row[f"ROC{w}"] = (c.iloc[-1] - shifted.iloc[-1]) / shifted.iloc[-1] * 100 if not np.isnan(shifted.iloc[-1]) and shifted.iloc[-1] != 0 else np.nan
    
    # MAC
    for w in [5, 10, 20, 60, 120]:
        sma = c.rolling(w, min_periods=w).mean()
        row[f"MAC{w}"] = sma.iloc[-1] / c.iloc[-1] if not np.isnan(sma.iloc[-1]) and c.iloc[-1] != 0 else np.nan
    
    # VOL
    for w in [5, 10, 20, 60, 120, 240]:
        ma = tr.rolling(w, min_periods=1).mean()
        row[f"VOL{w}"] = ma.iloc[-1]
    
    # DAVOL
    vol120 = tr.rolling(120, min_periods=1).mean()
    for w in [5, 10, 20]:
        vw = tr.rolling(w, min_periods=1).mean()
        row[f"DAVOL{w}"] = vw.iloc[-1] / vol120.iloc[-1] if vol120.iloc[-1] != 0 else np.nan
    
    # VROC
    for w in [6, 12]:
        shifted = tr.shift(w)
        row[f"VROC{w}"] = (tr.iloc[-1] - shifted.iloc[-1]) / shifted.iloc[-1] * 100 if not np.isnan(shifted.iloc[-1]) and shifted.iloc[-1] != 0 else np.nan
    
    # VSTD
    for w in [10, 20]:
        row[f"VSTD{w}"] = v.rolling(w, min_periods=2).std().iloc[-1]
    
    # VEMA
    for w in [5, 10, 12, 26]:
        row[f"VEMA{w}"] = tr.ewm(span=w, adjust=False).mean().iloc[-1]
    
    # VOSC
    v12 = tr.ewm(span=12, adjust=False).mean()
    v26 = tr.ewm(span=26, adjust=False).mean()
    row["VOSC"] = (v12.iloc[-1] - v26.iloc[-1]) / v26.iloc[-1] * 100 if v26.iloc[-1] != 0 else np.nan
    
    # TVMA / TVSTD
    for w in [6, 20]:
        row[f"TVMA{w}"] = amt.rolling(w, min_periods=1).mean().iloc[-1]
        row[f"TVSTD{w}"] = amt.rolling(w, min_periods=2).std().iloc[-1]
    
    # Price series
    for d, name in [(21, "Price1M"), (63, "Price3M")]:
        sma = c.rolling(d, min_periods=d).mean()
        row[name] = c.iloc[-1] / sma.iloc[-1] - 1 if not np.isnan(sma.iloc[-1]) else np.nan
    c252 = c.shift(252)
    row["Price1Y"] = (c.iloc[-1] - c252.iloc[-1]) / c252.iloc[-1] * 100 if not np.isnan(c252.iloc[-1]) and c252.iloc[-1] != 0 else np.nan
    
    # Rank1M
    ret_21 = c / c.shift(21) - 1
    row["Rank1M"] = 1 - ret_21.iloc[-1] if not np.isnan(ret_21.iloc[-1]) else np.nan  # simplified: cross-sectional would need all symbols
    
    # Variance, Skewness, Kurtosis, Sharpe
    ret = c.pct_change()
    rf = 0.03 / 252
    for w in [20, 60, 120]:
        rw = ret.iloc[-min(w, len(ret)):]
        if len(rw) >= w:
            row[f"Variance{w}"] = rw.var() * 252
            row[f"Skewness{w}"] = rw.skew()
            row[f"Kurtosis{w}"] = rw.kurtosis()
            row[f"sharpe_ratio_{w}"] = (rw.mean() - rf) / rw.std() * np.sqrt(252) if rw.std() != 0 else np.nan
    
    # Momentum
    c126 = c.shift(126)
    row["momentum"] = (c.iloc[-1] - c126.iloc[-1]) / c126.iloc[-1] if not np.isnan(c126.iloc[-1]) and c126.iloc[-1] != 0 else np.nan
    
    # Cumulative Range
    prev_c = c.shift(1)
    dr = (h - l) / prev_c
    row["cumulative_range"] = dr.rolling(20, min_periods=1).mean().iloc[-1]
    
    # Historical Sigma
    row["historical_sigma"] = ret.rolling(126, min_periods=2).std().iloc[-1] * np.sqrt(252)
    
    # 52-week rank
    c_min = c.rolling(252, min_periods=1).min()
    c_max = c.rolling(252, min_periods=1).max()
    row["fifty_two_week_close_rank"] = (c.iloc[-1] - c_min.iloc[-1]) / (c_max.iloc[-1] - c_min.iloc[-1]) if (c_max.iloc[-1] - c_min.iloc[-1]) != 0 else np.nan
    
    # Money Flow
    row["money_flow_20"] = amt.rolling(20, min_periods=1).sum().iloc[-1]
    
    # OHLCV raw
    row["close"] = latest["close"]
    row["open"] = latest["open"]
    row["high"] = latest["high"]
    row["low"] = latest["low"]
    row["volume"] = latest["volume"]
    row["amount"] = latest["amount"]
    
    # Volume 1M
    row["Volume1M"] = v.rolling(21, min_periods=1).sum().iloc[-1]
    
    # Single day VPT
    pc = c.pct_change()
    vpt = pc * v
    row["single_day_VPT"] = vpt.iloc[-1]
    row["single_day_VPT_6"] = vpt.rolling(6, min_periods=1).mean().iloc[-1]
    row["single_day_VPT_12"] = vpt.rolling(12, min_periods=1).mean().iloc[-1]
    
    # VDIFF/VDEA/VMACD
    vema12_s = tr.ewm(span=12, adjust=False).mean()
    vema26_s = tr.ewm(span=26, adjust=False).mean()
    vdiff_s = vema12_s - vema26_s
    vdea_s = vdiff_s.ewm(span=9, adjust=False).mean()
    row["VDIFF"] = vdiff_s.iloc[-1]
    row["VDEA"] = vdea_s.iloc[-1]
    row["VMACD"] = vdiff_s.iloc[-1] - vdea_s.iloc[-1]
    
    # AR/BR/ARBR
    ho = (h - o).rolling(26, min_periods=1).sum()
    ol = (o - l).rolling(26, min_periods=1).sum()
    row["AR"] = ho.iloc[-1] / ol.iloc[-1] * 100 if ol.iloc[-1] != 0 else np.nan
    hc_s = (h - c.shift(1)).clip(lower=0)
    lc_s = (c.shift(1) - l).clip(lower=0)
    br_num = hc_s.rolling(26, min_periods=1).sum()
    br_den = lc_s.rolling(26, min_periods=1).sum()
    br_val = br_num.iloc[-1] / br_den.iloc[-1] * 100 if br_den.iloc[-1] != 0 else np.nan
    row["BR"] = br_val
    row["ARBR"] = row["AR"] - br_val if not np.isnan(row.get("AR", np.nan)) and not np.isnan(br_val) else np.nan
    
    # PSY
    up_count = c.diff().gt(0).rolling(12, min_periods=1).sum()
    row["PSY"] = up_count.iloc[-1] / 12 * 100
    
    # VR
    vup = v.where(c.diff() > 0, 0).rolling(26, min_periods=1).sum()
    vdn = v.where(c.diff() < 0, 0).rolling(26, min_periods=1).sum()
    row["VR"] = vup.iloc[-1] / vdn.iloc[-1] * 100 if vdn.iloc[-1] != 0 else np.nan
    
    # MASS
    hl = h - l
    ema1_s = hl.ewm(span=9, adjust=False).mean()
    ema2_s = ema1_s.ewm(span=9, adjust=False).mean()
    row["MASS"] = (ema1_s / ema2_s).rolling(25, min_periods=1).sum().iloc[-1]
    
    # WVAD / MAWVAD
    cr_s = (c - o) / (h - l).replace(0, np.nan)
    wvad_s = (cr_s * v).rolling(6, min_periods=1).sum()
    row["WVAD"] = wvad_s.iloc[-1]
    row["MAWVAD"] = wvad_s.rolling(6, min_periods=1).mean().iloc[-1]
    
    # Bear/Bull Power
    ema13_s = c.ewm(span=13, adjust=False).mean()
    row["bear_power"] = (l.iloc[-1] - ema13_s.iloc[-1]) / c.iloc[-1] if c.iloc[-1] != 0 else np.nan
    row["bull_power"] = (h.iloc[-1] - ema13_s.iloc[-1]) / c.iloc[-1] if c.iloc[-1] != 0 else np.nan
    
    # Bollinger
    sma20_s = c.rolling(20, min_periods=1).mean()
    std20_s = c.rolling(20, min_periods=2).std()
    row["boll_up"] = sma20_s.iloc[-1] + 2 * std20_s.iloc[-1]
    row["boll_down"] = sma20_s.iloc[-1] - 2 * std20_s.iloc[-1]
    row["BBIC"] = (c.iloc[-1] - sma20_s.iloc[-1]) / (std20_s.iloc[-1] * 2) if std20_s.iloc[-1] != 0 else np.nan
    
    # CR20
    prev_mid_s = (h.shift(1) + l.shift(1)) / 2
    rise_s = (h - prev_mid_s).clip(lower=0)
    fall_s = (prev_mid_s - l).clip(lower=0)
    row["CR20"] = rise_s.rolling(20).sum().iloc[-1] / fall_s.rolling(20).sum().iloc[-1] * 100 if fall_s.rolling(20).sum().iloc[-1] != 0 else np.nan
    
    # MACDC
    ema12_s = c.ewm(span=12, adjust=False).mean()
    ema26_s = c.ewm(span=26, adjust=False).mean()
    dif_s = ema12_s - ema26_s
    dea_s = dif_s.ewm(span=9, adjust=False).mean()
    row["MACDC"] = (dif_s.iloc[-1] - dea_s.iloc[-1]) * 2 / c.iloc[-1] if c.iloc[-1] != 0 else np.nan
    
    # EMAC120
    ema120_s = c.ewm(span=120, adjust=False).mean()
    row["EMAC120"] = ema120_s.iloc[-1] / c.iloc[-1] if c.iloc[-1] != 0 else np.nan
    
    # ATR / ATR_raw (EMA-based)
    def _atr_ema(c, h, l, window):
        prev_c = c.shift(1)
        tr = pd.concat([(h-l).abs(), (h-prev_c).abs(), (l-prev_c).abs()], axis=1).max(axis=1)
        return tr.ewm(alpha=1/window, adjust=False, min_periods=window).mean()
    for w, name in [(6, "ATR6"), (14, "ATR14"), (6, "ATR6_raw"), (14, "ATR14_raw")]:
        atr_s = _atr_ema(c, h, l, w)
        row[name] = atr_s.iloc[-1]
    
    # PLRC
    for w in [6, 12, 24]:
        c_vals = c.iloc[-min(w, len(c)):]
        if len(c_vals) >= w:
            try:
                x = np.arange(w)
                y = c_vals.values[:w]
                slope = np.polyfit(x, y, 1)[0]
                row[f"PLRC{w}"] = slope / y[-1] * 100 if y[-1] != 0 else np.nan
            except Exception:
                row[f"PLRC{w}"] = np.nan
        else:
            row[f"PLRC{w}"] = np.nan
    
    # Aroon
    for w, name in [(25, "arron_up_25")]:
        if len(c) >= w:
            hh_idx = h.iloc[-w:].values.argmax()
            row[name] = (w - 1 - hh_idx) / w * 100
    for w, name in [(25, "arron_down_25")]:
        if len(c) >= w:
            ll_idx = l.iloc[-w:].values.argmin()
            row[name] = (w - 1 - ll_idx) / w * 100
    
    # CCI
    for w in [10, 15, 20, 88]:
        tp_s = (h + l + c) / 3
        sma_tp = tp_s.rolling(w, min_periods=w).mean()
        mad_tp = tp_s.rolling(w, min_periods=w).apply(lambda x: np.abs(x - x.mean()).mean(), raw=False)
        row[f"CCI{w}"] = (tp_s.iloc[-1] - sma_tp.iloc[-1]) / (0.015 * mad_tp.iloc[-1]) if mad_tp.iloc[-1] != 0 else np.nan
    
    # Turnover
    row["average_share_turnover_annual"] = tr.rolling(252, min_periods=1).mean().iloc[-1]
    row["share_turnover_monthly"] = tr.rolling(21, min_periods=1).mean().iloc[-1]
    row["turnover_volatility"] = tr.rolling(20, min_periods=2).std().iloc[-1]
    
    result_rows.append(row)

# Build result DataFrame
result_df = pd.DataFrame(result_rows)
print(f"  Computed {len(result_df)} symbols x {len(result_df.columns)-1} factors")

# Merge into parquet
added = 0
for col in result_df.columns:
    if col != "symbol" and col in still_missing:
        merge_map = result_df.set_index("symbol")[col].to_dict()
        before_nan = df[col].isna().all() if col in df.columns else True
        df[col] = df["symbol"].map(merge_map)
        after_nan = df[col].isna().all() if col in df.columns else True
        if before_nan and not after_nan:
            added += 1

# Save
df.to_parquet(parquet_path, index=False)
print(f"  Added {added} new columns with data")

# Final check
our_final = set(df.columns) - {"date", "symbol"}
matched = len(comm_cols & our_final)
final_missing = len(comm_cols - our_final)
nan_in_ours = sum(1 for c in (comm_cols & our_final) if df[c].isna().all())
print(f"  Final: {matched} matched, {final_missing} missing, {nan_in_ours} NaN in our")
if final_missing <= 50:
    for c in sorted(comm_cols - our_final):
        print(f"    {c}")
print(f"  Time: {time.time()-t0:.1f}s")
