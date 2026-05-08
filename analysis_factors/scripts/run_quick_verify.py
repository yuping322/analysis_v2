"""Quick verify: run _compute_batch_factors directly with pre-loaded data."""
import sys, glob, logging, time
sys.path.insert(0, '/Users/fengzhi/Downloads/git2/analysis_v2')
logging.basicConfig(level=logging.WARNING)

import numpy as np
import pandas as pd

DATE = "2024-06-04"

# Load daily data directly  
base = "data_cache/market_data/daily/stock_daily"
all_parts = sorted(glob.glob(f"{base}/date=*"))
start = (pd.Timestamp(DATE) - pd.Timedelta(days=375)).strftime("%Y-%m-%d")

# Get symbols from the target date
target_data = pd.read_parquet(f"{base}/date={DATE}/data.parquet")
target_data = target_data[target_data["adjust"] == "qfq"]
symbols = sorted(target_data["symbol"].unique())[:50]  # 50 symbols for speed
print(f"Symbols: {len(symbols)}")

# Load historical data
frames = []
for p in all_parts:
    dt = p.split("date=")[1]
    if start <= dt <= DATE:
        seg = pd.read_parquet(f"{p}/data.parquet")
        seg = seg[seg["adjust"] == "qfq"] if "adjust" in seg.columns else seg
        seg = seg[seg["symbol"].isin(symbols)]
        if not seg.empty:
            frames.append(seg)

daily = pd.concat(frames, ignore_index=True)
daily = daily.drop_duplicates(subset=["symbol", "date"], keep="last")
daily = daily.sort_values(["symbol", "date"]).reset_index(drop=True)
for col in ["date", "symbol", "open", "high", "low", "close", "volume", "amount"]:
    if col not in daily.columns:
        daily[col] = np.nan

print(f"Historical: {len(daily)} rows, {daily['date'].nunique()} days")

# Run _compute_batch_factors logic directly by calling the method
# We need a FactorComputer instance. Let's create a minimal one.
from analysis_v2.factor_compute.computer import FactorComputer, _BATCH_COMPUTABLE_FACTORS
from analysis_v2.factor_compute.config import POSTPROCESS

# We'll directly call the _compute_batch_factors method
# First set up a data source that returns our pre-loaded data
from analysis_v2.data.abstract_data_source import DataSourceContext

class QuickDataSource:
    """Minimal data source that returns pre-loaded daily data"""
    def get_stock_daily(self, symbols, start_date=None, end_date=None, adjust=None):
        return daily[daily["symbol"].isin(symbols)]
    def get_valuation(self, *args, **kwargs):
        return {}
    def get_financial(self, *args, **kwargs):
        return {}
    def get_industry_classification(self, *args, **kwargs):
        return None

DataSourceContext.set_data_source(QuickDataSource())

# Create FactorComputer
computer = FactorComputer(
    factor_names=list(_BATCH_COMPUTABLE_FACTORS),
    lookback_days=250,
    postprocess=POSTPROCESS,
)

t0 = time.time()
result_df = computer._compute_batch_factors(list(_BATCH_COMPUTABLE_FACTORS), symbols, DATE)
elapsed = time.time() - t0
print(f"\nComputed in {elapsed:.1f}s")

if result_df is None or result_df.empty:
    print("❌ No results")
    sys.exit(1)

print(f"Result: {len(result_df)} rows, {len(result_df.columns)} cols")

# Verify key factors
key_factors = [
    "MAC5", "MAC10", "MAC20", "MAC60", "MAC120",
    "ATR14_raw", "ATR6_raw", "ATR14", "ATR6",
    "VOL5", "VOL10", "VROC6", "VROC12",
    "BIAS5", "BIAS10", "BIAS60",
    "ROC6", "ROC12", "ROC60", "ROC120",
    "CCI10", "CCI20", "CCI88",
    "Price1M", "Price3M", "Price1Y", "Rank1M",
    "Variance20", "Variance60", "Variance120",
    "Skewness20", "Kurtosis20",
    "sharpe_ratio_20", "sharpe_ratio_60",
    "momentum", "cumulative_range", "historical_sigma",
    "EMAC10", "EMAC120",
]

print(f"\n{'Factor':30s} {'Status':>8s} {'Mean':>14s} {'NonNaN':>8s}")
print("-" * 62)
ok_count = 0
for f in key_factors:
    if f in result_df.columns:
        vals = result_df[f].dropna()
        nnan = len(vals)
        if nnan > 0:
            print(f"{f:30s} {'✅ OK':>8s} {vals.mean():>14.6f} {nnan:>8d}")
            ok_count += 1
        else:
            print(f"{f:30s} {'❌ ALLNAN':>8s}")
    else:
        print(f"{f:30s} {'❌ MISS':>8s}")

print(f"\n✅ {ok_count}/{len(key_factors)} key factors have data")

# Check for all batch factors
batch_ok = sum(1 for c in _BATCH_COMPUTABLE_FACTORS 
               if c in result_df.columns and not result_df[c].isna().all())
print(f"Batch factors with data: {batch_ok}/{len(_BATCH_COMPUTABLE_FACTORS)}")

# Save to parquet
from analysis_v2.core.config import CACHE_DIR
from analysis_v2.core.cache import FactorStore
store = FactorStore(CACHE_DIR / "factors")
meta = {"note": "verify_20240604", "batch_ok": batch_ok}
merged, _ = store.merge_and_write(DATE, result_df, meta=meta, force=False,
                                   on=["date", "symbol"])
print(f"\n✅ Parquet saved/merged: {len(merged)} rows")
