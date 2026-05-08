"""Full recompute: run _compute_batch_factors for ALL symbols and merge into parquet."""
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

# Get ALL symbols from the target date
target_data = pd.read_parquet(f"{base}/date={DATE}/data.parquet")
target_data = target_data[target_data["adjust"] == "qfq"]
symbols = sorted(target_data["symbol"].unique())
print(f"Symbols: {len(symbols)}")

# Load historical data for ALL symbols
t0 = time.time()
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

print(f"Historical: {len(daily)} rows, {daily['date'].nunique()} days, {daily['symbol'].nunique()} symbols ({time.time()-t0:.0f}s)")

# Set up data source
from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.factor_compute.computer import FactorComputer, _BATCH_COMPUTABLE_FACTORS
from analysis_v2.factor_compute.config import POSTPROCESS

class QuickDataSource:
    def get_stock_daily(self, symbols, start_date=None, end_date=None, adjust=None):
        return daily[daily["symbol"].isin(symbols)]
    def get_valuation(self, *args, **kwargs):
        return {}
    def get_financial(self, *args, **kwargs):
        return {}
    def get_industry_classification(self, *args, **kwargs):
        return None

DataSourceContext.set_data_source(QuickDataSource())

# Compute batch factors
computer = FactorComputer(
    factor_names=list(_BATCH_COMPUTABLE_FACTORS),
    lookback_days=250,
    postprocess=POSTPROCESS,
)

t0 = time.time()
result_df = computer._compute_batch_factors(list(_BATCH_COMPUTABLE_FACTORS), symbols, DATE)
elapsed = time.time() - t0
print(f"\nComputed in {elapsed:.0f}s")

if result_df is None or result_df.empty:
    print("❌ No results")
    sys.exit(1)

print(f"Result: {len(result_df)} rows, {len(result_df.columns)} cols")

# Check
batch_ok = sum(1 for c in _BATCH_COMPUTABLE_FACTORS 
               if c in result_df.columns and not result_df[c].isna().all())
print(f"Batch factors with data: {batch_ok}/{len(_BATCH_COMPUTABLE_FACTORS)}")

# Find NaN batch factors
nan_factors = [c for c in _BATCH_COMPUTABLE_FACTORS 
               if c not in result_df.columns or result_df[c].isna().all()]
if nan_factors:
    print(f"NaN factors ({len(nan_factors)}): {nan_factors[:20]}...")

# Merge into parquet
from analysis_v2.core.config import CACHE_DIR
from analysis_v2.core.cache import FactorStore
store = FactorStore(CACHE_DIR / "factors")
meta = {"note": "final_recompute_20240604", "batch_ok": batch_ok}
merged, _ = store.merge_and_write(DATE, result_df, meta=meta, force=False,
                                   on=["date", "symbol"])
print(f"\n✅ Parquet merged: {len(merged)} rows")
