#!/usr/bin/env python3
"""
Investigate EXACT formulas for remaining factors with correlation differences.
Tests for 002001.SZ on 2026-01-05.
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

# ── Load commercial data ──
comm = pd.read_csv("data_cache/ml_data/factors/2026/factors_20260105.csv")
comm = comm[comm["instrument"] == "002001.XSHE"].iloc[0]
print("=== Commercial values for 002001.SZ on 2026-01-05 ===")
print(f"  OHLCV: O={comm['open']:.2f} H={comm['high']:.2f} L={comm['low']:.2f} C={comm['close']:.2f} V={comm['volume']:.0f}")

# ── Load raw stock_daily data for 002001.SZ ──
def load_raw(symbol, end_date_str="2026-01-05", n_dates=756):
    import glob, os
    date_dirs = sorted(glob.glob("data_cache/market_data/daily/stock_daily/date=*"))
    date_dirs = [d for d in date_dirs if d.split("=")[1] <= end_date_str]
    date_dirs = date_dirs[-n_dates:]
    frames = []
    for ddir in date_dirs:
        for pf in sorted(glob.glob(f"{ddir}/*.parquet")):
            df = pd.read_parquet(pf)
            df = df[df["symbol"] == symbol]
            if not df.empty:
                frames.append(df)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(subset=["symbol", "date"])
    df = df.sort_values("date").reset_index(drop=True)
    df["date"] = pd.to_datetime(df["date"])
    # Remove NaT dates
    df = df.dropna(subset=["date"])
    return df

raw = load_raw("002001.SZ")
print(f"\nLoaded {len(raw)} rows for 002001.SZ, {raw['date'].min().date()} to {raw['date'].max().date()}")

close_s = raw["close"].copy()
high_s = raw["high"].copy()
low_s = raw["low"].copy()
open_s = raw["open"].copy()
volume_s = raw["volume"].copy()

idx_last = len(close_s) - 1
print(f"Last row: date={raw['date'].iloc[-1]} O={open_s.iloc[-1]:.4f} H={high_s.iloc[-1]:.4f} L={low_s.iloc[-1]:.4f} C={close_s.iloc[-1]:.4f}")

# Verify our OHLCV matches commercial
assert abs(close_s.iloc[-1] - comm["close"]) < 0.01, f"Close mismatch: {close_s.iloc[-1]} vs {comm['close']}"
assert abs(high_s.iloc[-1] - comm["high"]) < 0.01
assert abs(low_s.iloc[-1] - comm["low"]) < 0.01

print("\nOHLCV matches commercial data ✓")

# =====================================================================
# 1. ATR14
# =====================================================================
print("\n" + "="*80)
print("1. ATR14 Investigation (comm=20.36)")
print("="*80)

tr1 = high_s - low_s
tr2 = (high_s - close_s.shift(1)).abs()
tr3 = (low_s - close_s.shift(1)).abs()
tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

# A: SMA
atr_sma = tr.rolling(14).mean()
print(f"  SMA(TR,14):                              {atr_sma.iloc[-1]:.6f}")

# B: Wilder EMA (alpha=1/14)
atr_wilder = tr.ewm(alpha=1/14, adjust=False).mean()
print(f"  Wilder EMA(TR,14):                       {atr_wilder.iloc[-1]:.6f}")

# Try on raw (unadjusted) prices? Need to load with adjust="none"
# Instead let's check if it's ATR in percentage:
print(f"  ATR_SMA / close * 100:                   {atr_sma.iloc[-1]/close_s.iloc[-1]*100:.6f}")
print(f"  ATR_Wilder / close * 100:                {atr_wilder.iloc[-1]/close_s.iloc[-1]*100:.6f}")

# Ratio analysis: comm=20.36, our ATR SMA=~0.91
# Ratio ~22x for this stock, but was reported as ~3.89x overall
# Check: what would match commercial's ATR14?
# If ATR normalized by close * 100 => 5.01, still not 20.36
# Maybe commercial uses ATR normalized to cents? (25.12 * some multiplier?)

# Actually look at this: commercial close=25.12, ATR14=20.36
# This is ~81% of price - that's way too high for daily ATR
# This might be ATR14 computed on the raw (unadjusted) price series
# where 002001.SZ might have been around 400-500

# Let me check: what price would make ATR14=20.36 with our SMA_TR=0.91?
# If proportional to price: 25.12 * (20.36/0.91) = ~561
# So raw price might be ~561 

# Check if commercial ATR14 might be computed differently
# If we compute ATR as percentage of close:
atr_pct = atr_sma / close_s * 100
print(f"  ATR_SMA_pct:                              {atr_pct.iloc[-1]:.6f}")

# What if they compute on close changes (not TR)?
tr_simple = (high_s - low_s)  # just HL range
atr_hl14 = tr_simple.rolling(14).mean()
print(f"  SMA(HL_range,14):                        {atr_hl14.iloc[-1]:.6f}")

# ratio: 20.36/5.01 = 4.06, ~4
# What if ATR14 is (high-low range) * (100 / close) rolling 14?
hl_pct = (high_s - low_s) / close_s * 100
atr_pct14 = hl_pct.rolling(14).mean()
print(f"  SMA(HL/close*100, 14):                   {atr_pct14.iloc[-1]:.6f}")

# What if it's just the pure HL range * 100? 
hl100 = (high_s - low_s) * 100
atr_hl100_14 = hl100.rolling(14).mean()
print(f"  SMA(HL*100, 14):                          {atr_hl100_14.iloc[-1]:.6f}")

# Let's also check: ATR as cents times 100
print(f"  ATR_SMA * 22.3576 (full ratio):            {atr_sma.iloc[-1]*22.3576:.6f}")

# Download raw unadjusted data to compute true raw ATR
print("\n  → Loading raw (unadjusted) daily data to check...")
def load_raw_unadj(symbol, end_date_str="2026-01-05"):
    import glob
    date_dirs = sorted(glob.glob("data_cache/market_data/daily/stock_daily/date=*"))
    date_dirs = [d for d in date_dirs if d.split("=")[1] <= end_date_str]
    date_dirs = date_dirs[-756:]
    frames = []
    for ddir in date_dirs:
        for pf in sorted(glob.glob(f"{ddir}/*.parquet")):
            df = pd.read_parquet(pf)
            df = df[df["symbol"] == symbol]
            # Get unadjusted data - need to find it
            if "adjust" in df.columns:
                df = df[df["adjust"] == "none"]
            if not df.empty:
                frames.append(df)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(subset=["symbol", "date"])
    df = df.sort_values("date").reset_index(drop=True)
    df["date"] = pd.to_datetime(df["date"])
    df = df.dropna(subset=["date"])
    return df

raw_unadj = load_raw_unadj("002001.SZ")
if not raw_unadj.empty:
    cu = raw_unadj["close"]
    hu = raw_unadj["high"]
    lu = raw_unadj["low"]
    
    tr1u = hu - lu
    tr2u = (hu - cu.shift(1)).abs()
    tr3u = (lu - cu.shift(1)).abs()
    tru = pd.concat([tr1u, tr2u, tr3u], axis=1).max(axis=1)
    
    atr_u_sma = tru.rolling(14).mean()
    atr_u_wilder = tru.ewm(alpha=1/14, adjust=False).mean()
    
    print(f"  Raw close:                               {cu.iloc[-1]:.4f}")
    print(f"  ATR_SMA on raw prices:                   {atr_u_sma.iloc[-1]:.6f}")
    print(f"  ATR_Wilder on raw prices:                {atr_u_wilder.iloc[-1]:.6f}")
    print(f"  Ratio (comm/ATR_SMA_raw):                {comm['ATR14']/atr_u_sma.iloc[-1]:.4f}")
    print(f"  Ratio (comm/ATR_Wilder_raw):             {comm['ATR14']/atr_u_wilder.iloc[-1]:.4f}")
else:
    print("  No unadjusted data available")

# =====================================================================
# 2. CCI10/15/20/88
# =====================================================================
print("\n" + "="*80)
print("2. CCI Investigation")
print("="*80)

for w in [10, 15, 20, 88]:
    comm_val = comm.get(f"CCI{w}", np.nan)
    if np.isnan(comm_val):
        continue
    
    tp = (high_s + low_s + close_s) / 3
    ma_tp = tp.rolling(window=w).mean()
    mad = tp.rolling(window=w).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    
    print(f"\n  CCI{w} Commercial: {comm_val:.6f}")
    
    # Standard CCI
    cci_std = (tp - ma_tp) / (0.015 * mad.replace(0, np.nan))
    print(f"    CCI (0.015 * MAD):                     {cci_std.iloc[-1]:.6f}  ratio={comm_val/cci_std.iloc[-1]:.4f}")
    
    # Try different constants
    for const in [0.005, 0.006, 0.007, 0.008, 0.010, 0.012, 0.0105, 0.011]:
        cci_c = (tp - ma_tp) / (const * mad.replace(0, np.nan))
        r = comm_val / cci_c.iloc[-1]
        if 0.97 < r < 1.03:
            print(f"    *** MATCH with const={const:.4f}: {cci_c.iloc[-1]:.6f} ratio={r:.4f} ***")

# =====================================================================
# 3. PLRC6/12/24
# =====================================================================
print("\n" + "="*80)
print("3. PLRC Investigation")
print("="*80)

for w in [6, 12, 24]:
    comm_val = comm.get(f"PLRC{w}", np.nan)
    if np.isnan(comm_val):
        continue
    
    print(f"\n  PLRC{w} Commercial: {comm_val:.6f}")
    
    # Method 1: Our batch formula (slope / last_price * 100)
    def plrc_slope_price(series, window):
        def _f(x):
            x_c = pd.Series(x).dropna()
            if len(x_c) < window:
                return np.nan
            x_arr = x_c.iloc[-window:].values
            t = np.arange(window)
            slope = np.polyfit(t, x_arr, 1)[0]
            return slope / x_arr[-1] * 100
        return series.rolling(window=window, min_periods=window).apply(_f, raw=False)
    
    v1 = plrc_slope_price(close_s, w)
    print(f"    slope/price*100:                       {v1.iloc[-1]:.6f}  ratio={comm_val/v1.iloc[-1]:.4f}")
    
    # Method 2: Our class formula (close/mean(close) ratio polyfit slope)
    def plrc_norm_price(series, window):
        def _f(x):
            x = np.asarray(x)
            if len(x) < window:
                return np.nan
            x = x[-window:]
            m = np.mean(x)
            if abs(m) < 1e-10:
                return np.nan
            y = x / m
            t = np.arange(window)
            coeffs = np.polyfit(t, y, 1)
            return coeffs[0]
        return series.rolling(window=window).apply(_f, raw=True)
    
    v2 = plrc_norm_price(close_s, w)
    print(f"    polyfit(close/mean):                   {v2.iloc[-1]:.6f}  ratio={comm_val/v2.iloc[-1]:.4f}")
    
    # Method 3: slope of log price * 100
    log_c = np.log(close_s)
    def plrc_log(series, window):
        def _f(x):
            x = np.asarray(x)
            if len(x) < window:
                return np.nan
            t = np.arange(window)
            slope = np.polyfit(t, x[-window:], 1)[0]
            return slope * 100
        return series.rolling(window=window).apply(_f, raw=True)
    
    v3 = plrc_log(log_c, w)
    print(f"    slope(log_price)*100:                  {v3.iloc[-1]:.6f}  ratio={comm_val/v3.iloc[-1]:.4f}")
    
    # Method 4: simple pct change / window * 100  (ROC/window)
    v4 = (close_s - close_s.shift(w-1)) / close_s.shift(w-1).replace(0, np.nan) * (100 / w)
    print(f"    (ROC/{w})*100:                         {v4.iloc[-1]:.6f}  ratio={comm_val/v4.iloc[-1]:.4f}")
    
    # Method 5: t-statistic of slope
    def plrc_tstat(series, window):
        def _f(x):
            x_a = np.asarray(x)
            x_c = x_a[-window:]
            if len(x_c) < 3:
                return np.nan
            t = np.arange(window)
            res = scipy_stats.linregress(t, x_c)
            if res.stderr and res.stderr > 0:
                return res.slope / res.stderr
            return np.nan
        return series.rolling(window=window, min_periods=window).apply(_f, raw=True)
    
    v5 = plrc_tstat(close_s, w)
    print(f"    t-statistic(slope):                    {v5.iloc[-1]:.6f}  ratio={comm_val/v5.iloc[-1]:.4f}")

# =====================================================================
# 4. sharpe_ratio_20/60/120
# =====================================================================
print("\n" + "="*80)
print("4. Sharpe Ratio Investigation")
print("="*80)

ret = close_s.pct_change()
for w in [20, 60, 120]:
    comm_val = comm.get(f"sharpe_ratio_{w}", np.nan)
    if np.isnan(comm_val):
        continue
    
    roll_mean = ret.rolling(window=w, min_periods=2).mean()
    roll_std = ret.rolling(window=w, min_periods=2).std()
    
    print(f"\n  sharpe_ratio_{w} Commercial: {comm_val:.6f}")
    
    sr1 = (roll_mean / roll_std.replace(0, np.nan)) * np.sqrt(252)
    print(f"    (mean/std)*sqrt(252):                  {sr1.iloc[-1]:.6f}  ratio={comm_val/sr1.iloc[-1]:.4f}")
    
    sr2 = (roll_mean / roll_std.replace(0, np.nan)) * np.sqrt(250)
    print(f"    (mean/std)*sqrt(250):                  {sr2.iloc[-1]:.6f}  ratio={comm_val/sr2.iloc[-1]:.4f}")

# =====================================================================
# 5. variance_20/60/120
# =====================================================================
print("\n" + "="*80)
print("5. Variance Investigation")
print("="*80)

ret = close_s.pct_change()
for w in [20, 60, 120]:
    comm_val = comm.get(f"Variance{w}", np.nan)
    if np.isnan(comm_val):
        continue
    
    var_daily = ret.rolling(window=w, min_periods=2).var()
    var_annual = var_daily * 252
    var_log_daily = np.log(close_s/close_s.shift(1)).rolling(window=w, min_periods=2).var()
    var_log_annual = var_log_daily * 252
    
    print(f"\n  Variance{w} Commercial: {comm_val:.10f}")
    print(f"    Var daily (pct):                       {var_daily.iloc[-1]:.10f}  ratio={comm_val/var_daily.iloc[-1]:.4f}")
    print(f"    Var *252 (pct):                        {var_annual.iloc[-1]:.10f}  ratio={comm_val/var_annual.iloc[-1]:.4f}")
    print(f"    Var daily (log):                       {var_log_daily.iloc[-1]:.10f}  ratio={comm_val/var_log_daily.iloc[-1]:.4f}")
    print(f"    Var *252 (log):                        {var_log_annual.iloc[-1]:.10f}  ratio={comm_val/var_log_annual.iloc[-1]:.4f}")
    print(f"    Var *250 (pct):                        {var_daily.iloc[-1]*250:.10f}  ratio={comm_val/(var_daily.iloc[-1]*250):.4f}")

# =====================================================================
# 6. skewness/kurtosis
# =====================================================================
print("\n" + "="*80)
print("6. Skewness/Kurtosis Investigation")
print("="*80)

ret = close_s.pct_change()
for w in [20, 60, 120]:
    for metric, col_name in [("skewness", f"Skewness{w}"), ("kurtosis", f"Kurtosis{w}")]:
        comm_val = comm.get(col_name, np.nan)
        if np.isnan(comm_val):
            continue
        
        if metric == "skewness":
            our_val = ret.rolling(window=w, min_periods=5).skew()
        else:
            our_val = ret.rolling(window=w, min_periods=5).kurt()
        
        print(f"  {col_name} Commercial: {comm_val:.6f}")
        print(f"    Our (pct, min_periods=5):            {our_val.iloc[-1]:.6f}  ratio={comm_val/our_val.iloc[-1]:.4f}")
        
        # Full window
        if metric == "skewness":
            our_full = ret.rolling(window=w, min_periods=w).skew()
        else:
            our_full = ret.rolling(window=w, min_periods=w).kurt()
        print(f"    Our (pct, min_periods=full):         {our_full.iloc[-1]:.6f}  ratio={comm_val/our_full.iloc[-1]:.4f}")

# =====================================================================
# 7. historical_sigma
# =====================================================================
print("\n" + "="*80)
print("7. historical_sigma Investigation (comm=0.012411)")
print("="*80)

ret = close_s.pct_change()
hs_126 = ret.rolling(window=126, min_periods=2).std() * np.sqrt(252)
print(f"  Our (126d std * sqrt(252)):            {hs_126.iloc[-1]:.6f}  ratio={comm['historical_sigma']/hs_126.iloc[-1]:.4f}")

hs_250d = ret.rolling(window=250, min_periods=2).std() * np.sqrt(252)
print(f"  std_250 * sqrt(252):                   {hs_250d.iloc[-1]:.6f}  ratio={comm['historical_sigma']/hs_250d.iloc[-1]:.4f}")

hs_250a = ret.rolling(window=250, min_periods=2).std() * np.sqrt(250)
print(f"  std_250 * sqrt(250):                   {hs_250a.iloc[-1]:.6f}  ratio={comm['historical_sigma']/hs_250a.iloc[-1]:.4f}")

# Try various window + annualize combos
for w2 in [60, 120, 126, 250, 252]:
    for ann in [250, 252]:
        val = ret.rolling(window=w2, min_periods=2).std() * np.sqrt(ann)
        r = comm["historical_sigma"] / val.iloc[-1]
        if 0.97 < r < 1.03:
            print(f"  *** MATCH: std_{w2} * sqrt({ann}) = {val.iloc[-1]:.6f} ratio={r:.4f} ***")

# =====================================================================
# 8. cumulative_range
# =====================================================================
print("\n" + "="*80)
print("8. cumulative_range Investigation (comm=0.173337)")
print("="*80)

# Our: (20d close high - 20d close low) / 20d close MA
h20c = close_s.rolling(20, min_periods=1).max()
l20c = close_s.rolling(20, min_periods=1).min()
m20c = close_s.rolling(20, min_periods=1).mean()
cr_our = (h20c - l20c) / m20c
print(f"  Our ((H20c-L20c)/MA20c):              {cr_our.iloc[-1]:.6f}  ratio={comm['cumulative_range']/cr_our.iloc[-1]:.4f}")

# Try with actual high/low (not close)
h20 = high_s.rolling(20).max()
l20 = low_s.rolling(20).min()
for denom_name, denom in [("MA20c", m20c), ("close", close_s), ("MA20h", (h20 + l20)/2), 
                           ("low20", l20)]:
    val = (h20 - l20) / denom
    r = comm["cumulative_range"] / val.iloc[-1]
    print(f"  (H20h-L20l)/{denom_name:<10}:        {val.iloc[-1]:.6f}  ratio={r:.4f}")

# Different windows
for w2 in [10, 30, 60, 120, 250]:
    hw = close_s.rolling(w2).max()
    lw = close_s.rolling(w2).min()
    mw = close_s.rolling(w2).mean()
    val = (hw - lw) / mw
    r = comm["cumulative_range"] / val.iloc[-1]
    print(f"  (H{w2}c-L{w2}c)/MA{w2}c:              {val.iloc[-1]:.6f}  ratio={r:.4f}")

# Sum of daily ranges / close
daily_range = (high_s - low_s) / close_s
for w2 in [10, 20, 30, 60, 120, 250]:
    cs = daily_range.rolling(w2).sum()
    r = comm["cumulative_range"] / cs.iloc[-1]
    print(f"  sum_range_{w2}d:                      {cs.iloc[-1]:.6f}  ratio={r:.4f}")

# =====================================================================
# 9. bear_power / bull_power
# =====================================================================
print("\n" + "="*80)
print("9. Bear/Bull Power Investigation")
print("="*80)

ema13 = close_s.ewm(span=13, adjust=False).mean()
ema12 = close_s.ewm(span=12, adjust=False).mean()

for name in ["bear_power", "bull_power"]:
    comm_val = comm[name]
    print(f"\n  Commercial {name}: {comm_val:.6f}")
    
    if name == "bear_power":
        our_batch = low_s - ema13
        our_class = (low_s - ema13) / close_s
    else:
        our_batch = high_s - ema13
        our_class = (high_s - ema13) / close_s
    
    print(f"    Our batch (X-EMA13):                  {our_batch.iloc[-1]:.6f}  ratio={comm_val/our_batch.iloc[-1]:.4f}")
    print(f"    Our class ((X-EMA13)/close):          {our_class.iloc[-1]:.6f}  ratio={comm_val/our_class.iloc[-1]:.4f}")
    
    if name == "bear_power":
        v12 = low_s - ema12
    else:
        v12 = high_s - ema12
    print(f"    (X-EMA12):                            {v12.iloc[-1]:.6f}  ratio={comm_val/v12.iloc[-1]:.4f}")

# =====================================================================
# 10. cr_20
# =====================================================================
print("\n" + "="*80)
print("10. cr_20 Investigation (comm=141.216)")
print("="*80)

# Our batch formula: (H-L)/prev_close*100
prev_close = close_s.shift(1).replace(0, np.nan)
cr20_batch = (high_s - low_s) / prev_close * 100
print(f"  Our batch ((H-L)/prevC*100):          {cr20_batch.iloc[-1]:.6f}  ratio={comm['CR20']/cr20_batch.iloc[-1]:.4f}")

# Our class: CR (rise/fall rolling sum)
prev_mid = (high_s + low_s).shift(1) / 2
rise = (high_s - prev_mid).clip(lower=0)
fall = (prev_mid - low_s).clip(lower=0)
n = 20
fall_sum = fall.rolling(n).sum()
cr20_class = np.where(fall_sum == 0, 100, rise.rolling(n).sum() / fall_sum * 100)
cr20_class = pd.Series(cr20_class, index=close_s.index)
print(f"  Our class (CR index):                 {cr20_class.iloc[-1]:.6f}  ratio={comm['CR20']/cr20_class.iloc[-1]:.4f}")

# Other variants
cr20_v3 = (high_s - low_s) / close_s * 100
print(f"  (H-L)/close*100:                      {cr20_v3.iloc[-1]:.6f}  ratio={comm['CR20']/cr20_v3.iloc[-1]:.4f}")

cr20_v4 = ((high_s - low_s) / prev_close).rolling(20).mean() * 100
print(f"  MA20((H-L)/prevC)*100:                {cr20_v4.iloc[-1]:.6f}  ratio={comm['CR20']/cr20_v4.iloc[-1]:.4f}")

# CR20 as per commercial standard: N-day sum of (H-L)/prevC*100? 
cr20_v5 = ((high_s - low_s) / prev_close * 100).rolling(20).sum()
print(f"  SUM20((H-L)/prevC*100):               {cr20_v5.iloc[-1]:.6f}  ratio={comm['CR20']/cr20_v5.iloc[-1]:.4f}")

# What about "CR" as in Energy index? = sum of (H - prev_mid) over N / sum of (prev_mid - L) over N * 100
print(f"\n  CR energy formula check:")
p_mid = (high_s + low_s).shift(1) / 2
rise_sum = (high_s - p_mid).clip(lower=0).rolling(20).sum()
fall_sum_v2 = (p_mid - low_s).clip(lower=0).rolling(20).sum()
cr_energy = (rise_sum / fall_sum_v2.replace(0, np.nan)) * 100
print(f"    Sum(Rise20)/Sum(Fall20)*100:         {cr_energy.iloc[-1]:.6f}  ratio={comm['CR20']/cr_energy.iloc[-1]:.4f}")

# Check: could commercial CR20 just be sum of daily (H-L)/prevC * 100?
sum_val = ((high_s - low_s) / prev_close * 100).rolling(20).sum()
print(f"    Sum20((H-L)/prevC*100):              {sum_val.iloc[-1]:.6f}  ratio={comm['CR20']/sum_val.iloc[-1]:.4f}")

# Try: sum of (H-L)*100 / close (not prev_close)
sum_val2 = ((high_s - low_s) * 100 / prev_close).rolling(20).sum()
print(f"    Sum20((H-L)*100/prevC):              {sum_val2.iloc[-1]:.6f}  ratio={comm['CR20']/sum_val2.iloc[-1]:.4f}")

print("\n" + "="*80)
print("SUMMARY")
print("="*80)
