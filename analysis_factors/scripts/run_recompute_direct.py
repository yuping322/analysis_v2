"""Recompute batch factors for 2024-06-04 — direct low-level approach."""
import sys, logging
sys.path.insert(0, '/Users/fengzhi/Downloads/git2/analysis_v2')
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logging.getLogger('analysis_v2').setLevel(logging.WARNING)

import time, glob
import numpy as np
import pandas as pd

DATE = "2024-06-04"
YEAR = "2024"

# 1. Load daily market data directly
base = "data_cache/market_data/daily/stock_daily"
parq = glob.glob(f"{base}/date={DATE}/data.parquet")
if not parq:
    print(f"No market data for {DATE}")
    sys.exit(1)

daily = pd.read_parquet(parq[0])
print(f"Loaded: {len(daily)} rows")

# 2. Get symbols (use adjust=qfq)
daily = daily[daily["adjust"] == "qfq"].copy()
symbols = sorted(daily["symbol"].unique())
print(f"Symbols: {len(symbols)}")

# 3. Load historical data for lookback
start = (pd.Timestamp(DATE) - pd.Timedelta(days=400)).strftime("%Y-%m-%d")
all_parts = sorted(glob.glob(f"{base}/date=*"))
frames = []
for p in all_parts:
    dt = p.split("date=")[1]
    if start <= dt <= DATE:
        seg = pd.read_parquet(f"{p}/data.parquet")
        seg = seg[seg["adjust"] == "qfq"] if "adjust" in seg.columns else seg
        seg = seg[seg["symbol"].isin(symbols)]
        if not seg.empty:
            frames.append(seg)
    
if not frames:
    print("No historical data")
    sys.exit(1)

daily_hist = pd.concat(frames, ignore_index=True)
print(f"Historical data: {len(daily_hist)} rows ({daily_hist['date'].nunique()} days)")

# Deduplicate
dedup_cols = [c for c in ["symbol", "date", "adjust"] if c in daily_hist.columns]
if dedup_cols:
    daily_hist = daily_hist.drop_duplicates(subset=dedup_cols, keep="last")

daily_hist = daily_hist.sort_values(["symbol", "date"]).reset_index(drop=True)

# Normalize columns
for col in ["date", "symbol", "open", "high", "low", "close", "volume", "amount"]:
    if col not in daily_hist.columns:
        daily_hist[col] = np.nan

# 4. Run _compute_batch_factors directly
from analysis_v2.factor_compute.computer import FactorComputer, _BATCH_COMPUTABLE_FACTORS

# Create a minimal FactorComputer that uses the raw daily data
computer = FactorComputer(
    factor_names=list(_BATCH_COMPUTABLE_FACTORS),
    lookback_days=250
)

# Monkey-patch the data loading: use our pre-loaded data directly
def fast_batch_compute(self, factor_names, symbols, date):
    from ..data.abstract_data_source import DataSourceContext
    ds = DataSourceContext.get_data_source()
    if ds is None:
        return None
    
    # Use our pre-loaded daily_hist
    import datetime
    start = (pd.Timestamp(date) - pd.Timedelta(days=int(self.lookback_days * 1.5))).strftime("%Y-%m-%d")
    try:
        raw = ds.get_stock_daily(symbols, start_date=start, end_date=date)
    except Exception as e:
        print(f"Failed to load: {e}")
        return None
    
    # Convert dict of DataFrames to single DataFrame
    if isinstance(raw, dict):
        dfs = [v for v in raw.values() if isinstance(v, pd.DataFrame) and not v.empty]
        if not dfs:
            return None
        daily = pd.concat(dfs)
    elif isinstance(raw, pd.DataFrame) and not raw.empty:
        daily = raw
    else:
        daily = pd.DataFrame()
    
    if daily.empty:
        return None
    
    print(f"Daily data for batch: {len(daily)} rows, {daily['symbol'].nunique()} symbols")
    
    # Dedup
    dedup_cols = [c for c in ["symbol", "date", "adjust"] if c in daily.columns]
    if dedup_cols:
        daily = daily.drop_duplicates(subset=dedup_cols, keep="last")
    
    # Normalize
    for col in ["date", "symbol", "open", "high", "low", "close", "volume", "amount"]:
        if col not in daily.columns:
            daily[col] = np.nan
    
    daily = daily.sort_values(["symbol", "date"]).reset_index(drop=True)
    
    # Actually run batch compute
    return self._compute_batch_factors(factor_names, symbols, date)

# Try running through the normal pipeline
print(f"\nStarting factor computation (no session preload)...")

# Use a simple data source
from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.factor_compute.data import init_data_source
init_data_source("data_cache/market_data")
base_ds = DataSourceContext.get_data_source()

# Do NOT use SessionDataSource (which preloads all data)
# Instead, use base_ds directly but only call get_stock_daily

print(f"Data source: {type(base_ds).__name__}")

# Now run the compute
computer = FactorComputer(factor_names=list(_BATCH_COMPUTABLE_FACTORS))
from analysis_v2.factor_compute.computer import FactorResult

# Override the compute method to skip individual factor computation
original_compute = computer.compute
def quick_compute(self, date, symbols):
    batch_names = [n for n in self.factor_names if n in _BATCH_COMPUTABLE_FACTORS]
    print(f"Computing {len(batch_names)} batch factors for {len(symbols)} symbols...")
    t0 = time.time()
    batch_result = self._compute_batch_factors(batch_names, symbols, date)
    elapsed = time.time() - t0
    print(f"Batch compute done in {elapsed:.1f}s, result: {len(batch_result) if batch_result is not None else 0} rows")
    
    if batch_result is not None and not batch_result.empty:
        return FactorResult(df=batch_result)
    return FactorResult(df=pd.DataFrame())

computer.compute = quick_compute.__get__(computer, FactorComputer)

# Run
result = computer.compute(DATE, symbols[:200])  # Limit to 200 symbols for speed
# Actually let's try all symbols
result = computer.compute(DATE, symbols)

if not result.df.empty:
    print(f"\nResult: {len(result.df)} rows, {len([c for c in result.df.columns if c not in ('date','symbol')])} factor cols")
    
    # Check key factors
    key_factors = [
        "MAC5", "MAC10", "MAC20", "MAC60", "MAC120",
        "ATR14_raw", "ATR6_raw", "ATR14", "ATR6",
        "VOL5", "VOL10", "VOL240", "VROC6", "VROC12",
        "BIAS5", "BIAS10", "BIAS60",
        "ROC6", "ROC12", "ROC60", "ROC120",
        "CCI10", "CCI20", "CCI88",
        "Price1M", "Price3M", "Price1Y", "Rank1M",
        "Variance20", "Variance60", "Variance120",
        "Skewness20", "Kurtosis20",
        "sharpe_ratio_20", "sharpe_ratio_60",
        "momentum", "cumulative_range", "historical_sigma",
        "average_share_turnover_quarterly",
        "EMAC10", "EMAC120",
    ]
    
    print(f"\n{'Factor':30s} {'Status':>8s} {'Mean':>12s}")
    print("-" * 52)
    for f in key_factors:
        if f in result.df.columns:
            vals = result.df[f].dropna()
            if len(vals) > 0:
                print(f"{f:30s} {'✅ OK':>8s} {vals.mean():>12.6f}")
            else:
                print(f"{f:30s} {'❌ NaN':>8s}")
        else:
            print(f"{f:30s} {'❌ MISS':>8s}")
    
    # Merge into parquet
    from analysis_v2.core.config import CACHE_DIR
    from analysis_v2.core.cache import FactorStore
    store = FactorStore(CACHE_DIR / "factors")
    meta = {"factor_count": len(result.df.columns), "note": "batch_recompute_direct"}
    merged, _ = store.merge_and_write(DATE, result.df, meta=meta, force=False,
                                       on=["date", "symbol"])
    print(f"\n✅ Parquet merged: {len(merged)} rows")
else:
    print("❌ No results")
    import traceback
