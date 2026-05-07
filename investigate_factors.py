#!/usr/bin/env python3
"""
Investigate EXACT formulas for remaining factors with correlation differences.
Tests for 002001.SZ on 2026-01-05.
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

# ── Load commercial data ──
comm = pd.read_csv("data_cache/ml_data/factors/2026/factors_20260105.csv")
comm = comm[comm["instrument"] == "002001.XSHE"].iloc[0]
print("=== Commercial values for 002001.SZ on 2026-01-05 ===")
for c in comm.index:
    v = comm[c]
    if isinstance(v, (float, np.floating)) and not np.isnan(v):
        print(f"  {c}: {v:.6f}")

# ── Load user's parquet ──
user = pd.read_parquet("data_cache/factors/2026/2026-01-05/factors.parquet")
user_cols = [c for c in user.columns if c not in ("date", "symbol")]
print(f"\nUser parquet: {user.shape[0]} rows, {len(user_cols)} factor cols")

# ── Load raw stock_daily data for 002001.SZ (enough history) ──
print("\n=== Loading raw daily data for 002001.SZ ===")

def load_raw(symbol, end_date_str="2026-01-05", n_dates=756):
    """Load raw daily data for a single symbol, deduplicating."""
    import glob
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
    # Deduplicate
    df = df.drop_duplicates(subset=["symbol", "date"])
    df = df.sort_values("date").reset_index(drop=True)
    df["date"] = pd.to_datetime(df["date"])
    return df

raw = load_raw("002001.SZ")
print(f"Loaded {len(raw)} rows for 002001.SZ")
print(f"Date range: {raw['date'].min()} to {raw['date'].max()}")
print(f"Columns: {list(raw.columns)}")
print(f"\nLast 5 rows:")
print(raw.tail())

close = raw["close"].values
high = raw["high"].values
low = raw["low"].values
open_ = raw["open"].values
volume = raw["volume"].values
amount = raw["amount"].values if "amount" in raw.columns else np.zeros_like(close)
turnover = raw["turnover_rate"].values if "turnover_rate" in raw.columns else np.zeros_like(close)
dates = raw["date"].values

n = len(close)
idx_last = n - 1
close_s = pd.Series(close)
high_s = pd.Series(high)
low_s = pd.Series(low)
open_s = pd.Series(open_)
volume_s = pd.Series(volume)

print(f"\nLast date: {dates[-1]}")
print(f"Last OHLCV: O={open_[-1]:.4f} H={high[-1]:.4f} L={low[-1]:.4f} C={close[-1]:.4f} V={volume[-1]:.0f}")

# =====================================================================
# 1. ATR14 — corr=0.68, ratio=3.89x
# =====================================================================
print("\n" + "="*80)
print("1. ATR14 Investigation")
print("="*80)

comm_atr14 = comm.get("ATR14", np.nan)
print(f"\nCommercial ATR14: {comm_atr14:.6f}")

# Method A: Standard SMA-based ATR (our current method)
def calc_atr_sma(h, l, c, window=14):
    n = len(h)
    tr = np.zeros(n)
    for i in range(1, n):
        tr1 = h[i] - l[i]
        tr2 = abs(h[i] - c[i-1])
        tr3 = abs(l[i] - c[i-1])
        tr[i] = max(tr1, tr2, tr3)
    atr_sma = pd.Series(tr).rolling(window=window).mean()
    return atr_sma

atr_sma = calc_atr_sma(high, low, close, 14)
print(f"ATR (SMA, 14):                    {atr_sma.iloc[-1]:.6f}")

# Method B: Wilder's smoothed ATR (EMA with alpha=1/14)
def calc_atr_wilder(h, l, c, window=14):
    n = len(h)
    tr = np.zeros(n)
    for i in range(1, n):
        tr1 = h[i] - l[i]
        tr2 = abs(h[i] - c[i-1])
        tr3 = abs(l[i] - c[i-1])
        tr[i] = max(tr1, tr2, tr3)
    tr_s = pd.Series(tr)
    atr_w = pd.Series(0.0, index=tr_s.index)
    # First ATR = SMA of first window TR
    atr_w.iloc[window] = tr_s.iloc[1:window+1].mean()
    for i in range(window+1, n):
        atr_w.iloc[i] = (atr_w.iloc[i-1] * (window-1) + tr_s.iloc[i]) / window
    return atr_w

atr_wilder = calc_atr_wilder(high, low, close, 14)
print(f"ATR (Wilder's smoothed, 14):       {atr_wilder.iloc[-1]:.6f}")

# Method B2: Wilder's using EMA
def calc_atr_wilder_ema(h, l, c, window=14):
    tr1 = h - l
    tr2 = np.abs(h - np.roll(c, 1))
    tr3 = np.abs(l - np.roll(c, 1))
    tr = np.maximum(np.maximum(tr1, tr2), tr3)
    tr_s = pd.Series(tr)
    # EMA with alpha=1/window
    atr_val = tr_s.ewm(alpha=1/window, adjust=False).mean()
    return atr_val

atr_wilder_ema = calc_atr_wilder_ema(high_s, low_s, close_s, 14)
print(f"ATR (Wilder's EMA alpha=1/14):     {atr_wilder_ema.iloc[-1]:.6f}")

# Method C: Wilder's EMA alpha=1/14 with min_periods
atr_wilder_ema2 = high_s.copy() * 0.0
tr1 = high_s - low_s
tr2 = (high_s - close_s.shift(1)).abs()
tr3 = (low_s - close_s.shift(1)).abs()
tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
atr_wilder_ema2 = tr.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
print(f"ATR (Wilder's EMA min_periods=14): {atr_wilder_ema2.iloc[-1]:.6f}")

# Method D: ATR normalized by close
atr_sma_norm = atr_sma.iloc[-1] / close[-1]
print(f"ATR_SMA / close:                   {atr_sma_norm:.6f}")
atr_wilder_norm = atr_wilder_ema.iloc[-1] / close[-1]
print(f"ATR_Wilder / close:                {atr_wilder_norm:.6f}")
atr_sma_norm_pct = atr_sma.iloc[-1] / close[-1] * 100
print(f"ATR_SMA / close * 100:             {atr_sma_norm_pct:.6f}")
atr_wilder_norm_pct = atr_wilder_ema.iloc[-1] / close[-1] * 100
print(f"ATR_Wilder / close * 100:          {atr_wilder_norm_pct:.6f}")

# Check if commercial ATR14 is possibly an atr_norm type
atr_norm = atr_sma.iloc[-1] / close[-1]  # simple normalized
print(f"\nCommercial/ATR_SMA ratio: {comm_atr14/atr_sma.iloc[-1]:.4f}")
print(f"Commercial/ATR_Wilder ratio: {comm_atr14/atr_wilder_ema.iloc[-1]:.4f}")
print(f"Ratio suggests ~3.89x, maybe ATR * 100 or something different?")

# Also try: commercial might use atr in percentage terms (ATR/close*100)
if not np.isnan(comm_atr14):
    # Compare to our data close price
    last_close_commercial = close[-1]  # we need commercial's close
    # The ratio 3.89x: our atr ~0.49, commercial ~1.90
    # If commercial uses Wilder, our Wilder is similar to SMA
    # Maybe commercial reports ATR differently

    # Let's try: (High-Low) range based ATR
    hl_range = (high_s - low_s).rolling(14).mean()
    print(f"\nHL range SMA(14):                  {hl_range.iloc[-1]:.6f}")
    print(f"Commercial/HL_range:               {comm_atr14/hl_range.iloc[-1]:.4f}")

# =====================================================================
# 2. CCI10/15/20/88 — corr=0.81-0.86, ratio=0.93-1.14
# =====================================================================
print("\n" + "="*80)
print("2. CCI Investigation")
print("="*80)

for w in [10, 15, 20, 88]:
    cci_col = f"CCI{w}"
    comm_val = comm.get(cci_col, np.nan)
    if not np.isnan(comm_val):
        tp = (high_s + low_s + close_s) / 3
        ma_tp = tp.rolling(window=w).mean()
        mad = tp.rolling(window=w).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)

        # Standard CCI (constant=0.015)
        cci_0015 = (tp - ma_tp) / (0.015 * mad.replace(0, np.nan))
        print(f"\n{cci_col} Commercial: {comm_val:.6f}")
        print(f"  CCI (0.015 constant, MAD):        {cci_0015.iloc[-1]:.6f}")

        # CCI with std instead of MAD
        tp_std = tp.rolling(window=w).std()
        cci_std = (tp - ma_tp) / (tp_std.replace(0, np.nan))
        print(f"  CCI (no constant, std):           {cci_std.iloc[-1]:.6f}")

        # CCI with different constant
        for const in [0.01, 0.012, 0.013, 0.014, 0.0155, 0.016, 0.017, 0.018, 0.02, 0.022, 0.025, 0.03]:
            cci_c = (tp - ma_tp) / (const * mad.replace(0, np.nan))
            ratio_c = comm_val / cci_c.iloc[-1]
            if 0.95 < abs(ratio_c) < 1.05:
                print(f"  *** CCI (const={const:.4f}):      {cci_c.iloc[-1]:.6f}  ratio={ratio_c:.4f} ***")

        # CCI with median instead of mean
        tp_median = tp.rolling(window=w).median()
        mad_median = tp.rolling(window=w).apply(lambda x: np.abs(x - x.median()).mean(), raw=True)
        cci_median = (tp - tp_median) / (0.015 * mad_median.replace(0, np.nan))
        print(f"  CCI (median MAD):                 {cci_median.iloc[-1]:.6f}  ratio={comm_val/cci_median.iloc[-1]:.4f}")

        # CCI with different TP formula: (H+L+C+O)/4
        tp2 = (high_s + low_s + close_s + open_s) / 4
        ma_tp2 = tp2.rolling(window=w).mean()
        mad2 = tp2.rolling(window=w).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
        cci_tp4 = (tp2 - ma_tp2) / (0.015 * mad2.replace(0, np.nan))
        print(f"  CCI (TP=OHLC/4):                  {cci_tp4.iloc[-1]:.6f}  ratio={comm_val/cci_tp4.iloc[-1]:.4f}")

        # CCI with TP=(H+L)/2 only
        tp3 = (high_s + low_s) / 2
        ma_tp3 = tp3.rolling(window=w).mean()
        mad3 = tp3.rolling(window=w).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
        cci_tp2 = (tp3 - ma_tp3) / (0.015 * mad3.replace(0, np.nan))
        print(f"  CCI (TP=HL/2):                    {cci_tp2.iloc[-1]:.6f}  ratio={comm_val/cci_tp2.iloc[-1]:.4f}")

        # Also try: EMA of TP instead of SMA
        ema_tp = tp.ewm(span=w, adjust=True).mean()
        cci_ema = (tp - ema_tp) / (0.015 * mad.replace(0, np.nan))
        print(f"  CCI (EMA TP):                     {cci_ema.iloc[-1]:.6f}  ratio={comm_val/cci_ema.iloc[-1]:.4f}")

# =====================================================================
# 3. PLRC6/12/24 — corr=0.59-0.71, ratio=0.36-0.88
# =====================================================================
print("\n" + "="*80)
print("3. PLRC Investigation")
print("="*80)

for w in [6, 12, 24]:
    col_name = f"PLRC{w}"
    comm_val = comm.get(col_name, np.nan)
    if not np.isnan(comm_val):
        print(f"\n{col_name} Commercial: {comm_val:.6f}")

        # Our formula: slope of (close/mean(close)) over window 
        def plrc_our(series, window):
            def _slope(x):
                x = np.asarray(x)
                if len(x) < window:
                    return np.nan
                x = x[-window:]
                mean_x = np.mean(x)
                if np.abs(mean_x) < 1e-10:
                    return np.nan
                y = x / mean_x
                t = np.arange(len(y))
                coeffs = np.polyfit(t, y, 1)
                return coeffs[0]
            return series.rolling(window=window).apply(_slope, raw=True)

        plrc_our_val = plrc_our(close_s, w)
        print(f"  PLRC (our: close/mean ratio):     {plrc_our_val.iloc[-1]:.6f}  ratio={comm_val/plrc_our_val.iloc[-1]:.4f}")

        # Batch compute formula: slope / last_price * 100
        def plrc_batch_val():
            def _plrc_window(x):
                x_clean = x.dropna()
                if len(x_clean) < w:
                    return np.nan
                try:
                    slope = np.polyfit(np.arange(w), x_clean.iloc[:w], 1)[0]
                    return slope / x_clean.iloc[-1] * 100
                except:
                    return np.nan
            return close_s.rolling(w, min_periods=w).apply(_plrc_window, raw=False)
        
        plrc_batch = plrc_batch_val()
        print(f"  PLRC (batch: slope/price*100):    {plrc_batch.iloc[-1]:.6f}  ratio={comm_val/plrc_batch.iloc[-1]:.4f}")

        # PLRC: slope of log prices * 100
        def plrc_log():
            log_c = np.log(close_s)
            def _slope_log(x):
                x = np.asarray(x)
                if len(x) < w:
                    return np.nan
                t = np.arange(w)
                coeffs = np.polyfit(t, x[-w:], 1)
                return coeffs[0] * 100
            return pd.Series(log_c).rolling(window=w).apply(_slope_log, raw=True)
        
        plrc_log_val = plrc_log()
        print(f"  PLRC (log price slope*100):       {plrc_log_val.iloc[-1]:.6f}  ratio={comm_val/plrc_log_val.iloc[-1]:.4f}")

        # PLRC: simple slope of price
        def plrc_slope_raw():
            def _slope_p(x):
                x = np.asarray(x)
                if len(x) < w:
                    return np.nan
                t = np.arange(w)
                coeffs = np.polyfit(t, x[-w:], 1)
                return coeffs[0]
            return close_s.rolling(window=w).apply(_slope_p, raw=True)

        plrc_raw = plrc_slope_raw()
        print(f"  PLRC (raw price slope):           {plrc_raw.iloc[-1]:.6f}  ratio={comm_val/plrc_raw.iloc[-1]:.4f}")

        # PLRC: slope of price / MA(price) * 100
        def plrc_ma():
            ma_close = close_s.rolling(window=w).mean()
            def _slope_ma(x):
                x = np.asarray(x)
                if len(x) < w:
                    return np.nan
                t = np.arange(w)
                coeffs = np.polyfit(t, x[-w:], 1)
                return coeffs[0]
            slope_raw = close_s.rolling(window=w).apply(_slope_ma, raw=True)
            return slope_raw / ma_close * 100

        plrc_ma_val = plrc_ma()
        print(f"  PLRC (slope/MA*100):              {plrc_ma_val.iloc[-1]:.6f}  ratio={comm_val/plrc_ma_val.iloc[-1]:.4f}")

        # PLRC: slope of log price / last price * 100
        def plrc_log_div():
            log_c = np.log(close_s)
            def _slope(x):
                x = np.asarray(x)
                if len(x) < w:
                    return np.nan
                t = np.arange(w)
                coeffs = np.polyfit(t, x[-w:], 1)
                return coeffs[0]
            slope_log = pd.Series(log_c).rolling(window=w).apply(_slope, raw=True)
            return slope_log / close_s * 100

        plrc_log_div_val = plrc_log_div()
        print(f"  PLRC (log_slope/price*100):       {plrc_log_div_val.iloc[-1]:.6f}  ratio={comm_val/plrc_log_div_val.iloc[-1]:.4f}")

        # PLRC: slope / stderr (Theil-Sen or OLS with stat)
        def plrc_t_stat():
            from scipy import stats
            def _t_stat(x):
                x = np.asarray(x)
                if len(x) < w:
                    return np.nan
                t = np.arange(w)
                result = stats.linregress(t, x[-w:])
                return result.slope / result.stderr if result.stderr else np.nan
            return close_s.rolling(window=w).apply(_t_stat, raw=True)
        
        try:
            plrc_t = plrc_t_stat()
            print(f"  PLRC (t-statistic):               {plrc_t.iloc[-1]:.6f}  ratio={comm_val/plrc_t.iloc[-1]:.4f}")
        except:
            print(f"  PLRC (t-statistic):               scipy not available")

        # PLRC: (last_price - first_price) / first_price * (100 / window)
        def plrc_simple():
            shifted = close_s.shift(w - 1)
            return (close_s - shifted) / shifted * (100 / w)
        plrc_simple_val = plrc_simple()
        print(f"  PLRC (simple % / window):          {plrc_simple_val.iloc[-1]:.6f}  ratio={comm_val/plrc_simple_val.iloc[-1]:.4f}")

# =====================================================================
# 4. sharpe_ratio_20/60/120 — corr=0.15/0.31/0.57
# =====================================================================
print("\n" + "="*80)
print("4. Sharpe Ratio Investigation")
print("="*80)

for w in [20, 60, 120]:
    col_name = f"sharpe_ratio_{w}"
    comm_val = comm.get(col_name, np.nan)
    if not np.isnan(comm_val):
        ret = close_s.pct_change()
        roll_mean = ret.rolling(window=w, min_periods=2).mean()
        roll_std = ret.rolling(window=w, min_periods=2).std()
        sharpe = (roll_mean / roll_std.replace(0, np.nan)) * np.sqrt(252)
        print(f"\n{col_name} Commercial: {comm_val:.6f}")
        print(f"  Sharpe (our formula):                {sharpe.iloc[-1]:.6f}  ratio={comm_val/sharpe.iloc[-1]:.4f}")

        # Different annualization
        sharpe_n = (roll_mean / roll_std.replace(0, np.nan)) * np.sqrt(w)
        print(f"  Sharpe (sqrt({w}) annualize):         {sharpe_n.iloc[-1]:.6f}  ratio={comm_val/sharpe_n.iloc[-1]:.4f}")

        # No annualization
        sharpe_raw = (roll_mean / roll_std.replace(0, np.nan))
        print(f"  Sharpe (no annualize):                {sharpe_raw.iloc[-1]:.6f}  ratio={comm_val/sharpe_raw.iloc[-1]:.4f}")

        # Different window min_periods
        sharpe_full = ret.rolling(window=w).apply(
            lambda x: (x.mean() / x.std()) * np.sqrt(252) if x.std() > 0 else np.nan, raw=True
        )
        print(f"  Sharpe (full window, apply):          {sharpe_full.iloc[-1]:.6f}  ratio={comm_val/sharpe_full.iloc[-1]:.6f}")

# =====================================================================
# 5. variance_20/60/120 — corr=0.83-0.86, ratio≈2x
# =====================================================================
print("\n" + "="*80)
print("5. Variance Investigation")
print("="*80)

for w in [20, 60, 120]:
    col_name = f"Variance{w}"
    comm_val = comm.get(col_name, np.nan)
    if not np.isnan(comm_val):
        ret = close_s.pct_change()
        var_daily = ret.rolling(window=w, min_periods=2).var()
        var_annual = var_daily * 252
        print(f"\n{col_name} Commercial: {comm_val:.10f}")
        print(f"  Variance (daily):                     {var_daily.iloc[-1]:.10f}  ratio={comm_val/var_daily.iloc[-1]:.4f}")
        print(f"  Variance (annualized*252):            {var_annual.iloc[-1]:.10f}  ratio={comm_val/var_annual.iloc[-1]:.4f}")

        # Maybe commercial uses non-pct_change? (log returns)
        log_ret = np.log(close_s / close_s.shift(1))
        var_log = log_ret.rolling(window=w, min_periods=2).var()
        var_log_a = var_log * 252
        print(f"  Variance (log ret, daily):            {var_log.iloc[-1]:.10f}  ratio={comm_val/var_log.iloc[-1]:.4f}")
        print(f"  Variance (log ret, *252):             {var_log_a.iloc[-1]:.10f}  ratio={comm_val/var_log_a.iloc[-1]:.4f}")

        # Maybe commercial uses different annualization (e.g. 250 instead of 252)
        var_250 = var_daily * 250
        print(f"  Variance (*250):                      {var_250.iloc[-1]:.10f}  ratio={comm_val/var_250.iloc[-1]:.4f}")

# =====================================================================
# 6. skewness/kurtosis — corr=0.49-0.61
# =====================================================================
print("\n" + "="*80)
print("6. Skewness/Kurtosis Investigation")
print("="*80)

for w in [20, 60, 120]:
    for stat_name in ["skewness", "kurtosis"]:
        if stat_name == "skewness":
            col_name = f"Skewness{w}"
        else:
            col_name = f"Kurtosis{w}"
        comm_val = comm.get(col_name, np.nan)
        if not np.isnan(comm_val):
            ret = close_s.pct_change()
            if stat_name == "skewness":
                our_val = ret.rolling(window=w, min_periods=5).skew()
            else:
                our_val = ret.rolling(window=w, min_periods=5).kurt()
            print(f"\n{col_name} Commercial: {comm_val:.6f}")
            print(f"  Our: {our_val.iloc[-1]:.6f}  ratio={comm_val/our_val.iloc[-1]:.4f}")

            # Try with log returns
            log_ret = np.log(close_s / close_s.shift(1))
            if stat_name == "skewness":
                our_log = log_ret.rolling(window=w, min_periods=5).skew()
            else:
                our_log = log_ret.rolling(window=w, min_periods=5).kurt()
            print(f"  Log ret: {our_log.iloc[-1]:.6f}  ratio={comm_val/our_log.iloc[-1]:.4f}")

            # Try with full window (no min_periods shortcut)
            if stat_name == "skewness":
                our_full = ret.rolling(window=w, min_periods=w).skew()
            else:
                our_full = ret.rolling(window=w, min_periods=w).kurtosis()  # excess kurtosis
            print(f"  Full window: {our_full.iloc[-1]:.6f}  ratio={comm_val/our_full.iloc[-1]:.4f}")

            # Try with pandas kurt (not kurtosis)
            if stat_name == "kurtosis":
                our_kurt = ret.rolling(window=w, min_periods=5).kurt()
                our_kurtosis = ret.rolling(window=w, min_periods=5).kurtosis()
                print(f"  kurt(): {our_kurt.iloc[-1]:.6f}  ratio={comm_val/our_kurt.iloc[-1]:.4f}")
                print(f"  kurtosis(): {our_kurtosis.iloc[-1]:.6f}  ratio={comm_val/our_kurtosis.iloc[-1]:.4f}")

# =====================================================================
# 7. historical_sigma — corr=0.80, ratio=1.37x
# =====================================================================
print("\n" + "="*80)
print("7. historical_sigma Investigation")
print("="*80)

comm_hs = comm.get("historical_sigma", np.nan)
if not np.isnan(comm_hs):
    print(f"\nCommercial historical_sigma: {comm_hs:.6f}")

    # Our: 126-day std of returns * sqrt(252)
    ret = close_s.pct_change()
    hs_126 = ret.rolling(window=126, min_periods=2).std() * np.sqrt(252)
    print(f"  Our (126d std * sqrt(252)):       {hs_126.iloc[-1]:.6f}  ratio={comm_hs/hs_126.iloc[-1]:.4f}")

    # 250-day?
    hs_250 = ret.rolling(window=250, min_periods=2).std() * np.sqrt(252)
    print(f"  std_250 * sqrt(252):              {hs_250.iloc[-1]:.6f}  ratio={comm_hs/hs_250.iloc[-1]:.4f}")

    # 126-day * sqrt(250)?
    hs_126x = ret.rolling(window=126, min_periods=2).std() * np.sqrt(250)
    print(f"  std_126 * sqrt(250):              {hs_126x.iloc[-1]:.6f}  ratio={comm_hs/hs_126x.iloc[-1]:.4f}")

    # 252-day?
    hs_252 = ret.rolling(window=252, min_periods=2).std() * np.sqrt(252)
    print(f"  std_252 * sqrt(252):              {hs_252.iloc[-1]:.6f}  ratio={comm_hs/hs_252.iloc[-1]:.4f}")

    # 120-day?
    hs_120 = ret.rolling(window=120, min_periods=2).std() * np.sqrt(252)
    print(f"  std_120 * sqrt(252):              {hs_120.iloc[-1]:.6f}  ratio={comm_hs/hs_120.iloc[-1]:.4f}")

    # 126-day, no annualize
    hs_noann = ret.rolling(window=126, min_periods=2).std()
    print(f"  std_126 (no annualize):           {hs_noann.iloc[-1]:.8f}  ratio={comm_hs/hs_noann.iloc[-1]:.4f}")

    # Maybe commercial uses 126-day but based on highs/lows (Parkinson style)?
    # Or maybe it uses 252-day window with 252 annualize
    for w2 in [126, 250, 252]:
        for ann in [250, 252]:
            val = ret.rolling(window=w2, min_periods=2).std() * np.sqrt(ann)
            r = comm_hs / val.iloc[-1]
            if 0.98 < r < 1.02:
                print(f"  *** MATCH: std_{w2} * sqrt({ann}) = {val.iloc[-1]:.6f} ratio={r:.4f} ***")

# =====================================================================
# 8. cumulative_range — corr=0.77, ratio=11x
# =====================================================================
print("\n" + "="*80)
print("8. cumulative_range Investigation")
print("="*80)

comm_cr = comm.get("cumulative_range", np.nan)
if not np.isnan(comm_cr):
    print(f"\nCommercial cumulative_range: {comm_cr:.6f}")

    # Our: (20d_high - 20d_low) / 20d_MA
    h20 = close_s.rolling(window=20, min_periods=1).max()
    l20 = close_s.rolling(window=20, min_periods=1).min()
    m20 = close_s.rolling(window=20, min_periods=1).mean()
    cr_our = (h20 - l20) / m20
    print(f"  Our ((H20-L20)/MA20):            {cr_our.iloc[-1]:.6f}  ratio={comm_cr/cr_our.iloc[-1]:.4f}")

    # Try: (H20-L20)/close (not MA20)
    cr_c = (h20 - l20) / close_s
    print(f"  (H20-L20)/close:                 {cr_c.iloc[-1]:.6f}  ratio={comm_cr/cr_c.iloc[-1]:.4f}")

    # Try: (H20-L20)/L20
    cr_l20 = (h20 - l20) / l20
    print(f"  (H20-L20)/L20:                   {cr_l20.iloc[-1]:.6f}  ratio={comm_cr/cr_l20.iloc[-1]:.4f}")

    # Try: (H20-L20) * 100 / MA20
    cr_100 = (h20 - l20) / m20 * 100
    print(f"  (H20-L20)/MA20*100:              {cr_100.iloc[-1]:.6f}  ratio={comm_cr/cr_100.iloc[-1]:.4f}")

    # Different windows: 30, 60, 120
    for w2 in [10, 30, 60, 120, 250]:
        hw = close_s.rolling(window=w2, min_periods=1).max()
        lw = close_s.rolling(window=w2, min_periods=1).min()
        mw = close_s.rolling(window=w2, min_periods=1).mean()
        val = (hw - lw) / mw
        r = comm_cr / val.iloc[-1]
        print(f"  (H{w2}-L{w2})/MA{w2}:            {val.iloc[-1]:.6f}  ratio={r:.4f}")

    # Try with EMA instead of SMA
    for w2 in [20, 60, 120]:
        hw = high_s.rolling(window=w2).max()
        lw = low_s.rolling(window=w2).min()
        ema_w = close_s.ewm(span=w2, adjust=True).mean()
        val = (hw - lw) / ema_w
        r = comm_cr / val.iloc[-1]
        print(f"  (H{w2}_h-L{w2}_l)/EMA_{w2}:     {val.iloc[-1]:.6f}  ratio={r:.4f}")

    # Try: cumsum of daily ranges
    daily_range = (high_s - low_s) / close_s
    cumsum_range = daily_range.rolling(window=20).sum()
    print(f"  sum((H-L)/C) over 20d:           {cumsum_range.iloc[-1]:.6f}  ratio={comm_cr/cumsum_range.iloc[-1]:.4f}")

    for w2 in [20, 60, 250]:
        dr = (high_s - low_s) / close_s
        cs = dr.rolling(window=w2).sum()
        r = comm_cr / cs.iloc[-1]
        print(f"  sum_range_{w2}d:                  {cs.iloc[-1]:.6f}  ratio={r:.4f}")

# =====================================================================
# 9. bear_power / bull_power — corr=0.89-0.96
# =====================================================================
print("\n" + "="*80)
print("9. Bear/Bull Power Investigation")
print("="*80)

for name in ["bear_power", "bull_power"]:
    comm_val = comm.get(name, np.nan)
    if not np.isnan(comm_val):
        print(f"\nCommercial {name}: {comm_val:.6f}")

        # Our batch formula: low - EMA13(close) or high - EMA13(close)
        ema13 = close_s.ewm(span=13, adjust=False).mean()
        if name == "bear_power":
            our_batch = low_s - ema13
            print(f"  Our batch (L-EMA13):             {our_batch.iloc[-1]:.6f}  ratio={comm_val/our_batch.iloc[-1]:.4f}")
            # Factor class: (L - EMA13) / close
            our_class = (low_s - ema13) / close_s
            print(f"  Our class ((L-EMA13)/close):     {our_class.iloc[-1]:.6f}  ratio={comm_val/our_class.iloc[-1]:.4f}")
        else:
            our_batch = high_s - ema13
            print(f"  Our batch (H-EMA13):             {our_batch.iloc[-1]:.6f}  ratio={comm_val/our_batch.iloc[-1]:.4f}")
            our_class = (high_s - ema13) / close_s
            print(f"  Our class ((H-EMA13)/close):     {our_class.iloc[-1]:.6f}  ratio={comm_val/our_class.iloc[-1]:.4f}")

        # Maybe EMA12 instead of 13?
        ema12 = close_s.ewm(span=12, adjust=False).mean()
        if name == "bear_power":
            val = low_s - ema12
        else:
            val = high_s - ema12
        print(f"  (H/L - EMA12):                   {val.iloc[-1]:.6f}  ratio={comm_val/val.iloc[-1]:.4f}")

        # EMA with adjust=True?
        ema13t = close_s.ewm(span=13, adjust=True).mean()
        if name == "bear_power":
            val = low_s - ema13t
        else:
            val = high_s - ema13t
        print(f"  (H/L - EMA13 adjust=True):       {val.iloc[-1]:.6f}  ratio={comm_val/val.iloc[-1]:.4f}")

# =====================================================================
# 10. cr_20 — corr=0.71, ratio=0.88
# =====================================================================
print("\n" + "="*80)
print("10. cr_20 Investigation")
print("="*80)

comm_cr20 = comm.get("cr_20", np.nan)
if not np.isnan(comm_cr20):
    print(f"\nCommercial cr_20: {comm_cr20:.6f}")

    # Our batch formula: (high - low) / close_shift(1) * 100
    prev_close = close_s.shift(1).replace(0, np.nan)
    cr20_batch = (high_s - low_s) / prev_close * 100
    print(f"  Our batch ((H-L)/prevC*100):     {cr20_batch.iloc[-1]:.6f}  ratio={comm_cr20/cr20_batch.iloc[-1]:.4f}")

    # Our class formula (momentum.py): prev_mid = (H+L).shift(1)/2, rise/fall based
    prev_mid = (high_s + low_s).shift(1) / 2
    rise = (high_s - prev_mid).clip(lower=0)
    fall = (prev_mid - low_s).clip(lower=0)
    n = 20
    fall_sum = fall.rolling(window=n).sum()
    cr20_class = np.where(fall_sum == 0, 100, rise.rolling(window=n).sum() / fall_sum * 100)
    cr20_class = pd.Series(cr20_class, index=close_s.index)
    print(f"  Our class (CR rise/fall):        {cr20_class.iloc[-1]:.6f}  ratio={comm_cr20/cr20_class.iloc[-1]:.4f}")

    # Without *100 in batch
    cr20_batch2 = (high_s - low_s) / prev_close
    print(f"  (H-L)/prevC (no *100):           {cr20_batch2.iloc[-1]:.6f}  ratio={comm_cr20/cr20_batch2.iloc[-1]:.4f}")

    # Using close instead of prev_close
    cr20_c = (high_s - low_s) / close_s * 100
    print(f"  (H-L)/close*100:                 {cr20_c.iloc[-1]:.6f}  ratio={comm_cr20/cr20_c.iloc[-1]:.4f}")

    # Rolling mean of daily range ratio
    cr20_rm = ((high_s - low_s) / prev_close).rolling(window=20).mean() * 100
    print(f"  MA20 of (H-L)/prevC*100:         {cr20_rm.iloc[-1]:.6f}  ratio={comm_cr20/cr20_rm.iloc[-1]:.4f}")

# =====================================================================
# Summary
# =====================================================================
print("\n" + "="*80)
print("SUMMARY OF FINDINGS")
print("="*80)
