"""Batch recompute for the ~900 commercial symbols."""
import glob
import logging
import sys
import time
from pathlib import Path

_proj = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_proj))
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("batch")
logger.setLevel(logging.INFO)

import numpy as np
import pandas as pd

# Use latest date with both commercial and market data
DATE = "2025-12-31"
YEAR = "2025"

# Load commercial symbols via shared function
from analysis_v2.factor_compute.runner import get_commercial_symbols

syms = get_commercial_symbols()
print(f"Commercial symbols: {len(syms)}")

# Load market data
base = "data_cache/market_data/daily/stock_daily"
target_data = pd.read_parquet(f"{base}/date={DATE}/data.parquet")
target_data = target_data[target_data["adjust"] == "qfq"]
avail = set(target_data["symbol"].unique())
syms_avail = sorted(set(syms) & avail)
print(f"Symbols with market data: {len(syms_avail)}")

# Load historical data
start = (pd.Timestamp(DATE) - pd.Timedelta(days=375)).strftime("%Y-%m-%d")
all_parts = sorted(glob.glob(f"{base}/date=*"))
t0 = time.time()
frames = []
for p in all_parts:
    dt = p.split("date=")[1]
    if start <= dt <= DATE:
        seg = pd.read_parquet(f"{p}/data.parquet")
        seg = seg[seg["adjust"] == "qfq"] if "adjust" in seg.columns else seg
        seg = seg[seg["symbol"].isin(syms_avail)]
        if not seg.empty:
            frames.append(seg)

daily = pd.concat(frames, ignore_index=True)
daily = daily.drop_duplicates(subset=["symbol", "date"], keep="last")
daily["date"] = pd.to_datetime(daily["date"]).dt.strftime("%Y-%m-%d")
daily = daily.sort_values(["symbol", "date"]).reset_index(drop=True)
for col in ["date", "symbol", "open", "high", "low", "close", "volume", "amount"]:
    if col not in daily.columns:
        daily[col] = np.nan
print(f"Historical: {len(daily)} rows, {daily['date'].nunique()} days ({time.time()-t0:.0f}s)")

# Setup data source
from analysis_v2.data.abstract_data_source import DataSourceContext


class ChunkSource:
    def __init__(self, daily):
        self._daily = daily
    def get_stock_daily(self, symbols, start_date=None, end_date=None, adjust=None):
        return self._daily[self._daily["symbol"].isin(symbols)]
    def get_valuation(self, *args, **kwargs):
        return pd.DataFrame()
    def get_financial(self, *args, **kwargs):
        return {}
    def get_industry_classification(self, *args, **kwargs):
        return None
DataSourceContext.set_data_source(ChunkSource(daily))

# Compute
from analysis_v2.core.cache import FactorStore
from analysis_v2.core.config import CACHE_DIR
from analysis_v2.factor_compute.computer import (
    _BATCH_COMPUTABLE_FACTORS,
    FactorComputer,
)
from analysis_v2.factor_compute.config import POSTPROCESS

CHUNK = 300
store = FactorStore(CACHE_DIR / "factors")

for i in range(0, len(syms_avail), CHUNK):
    chunk = syms_avail[i:i+CHUNK]
    tc = time.time()
    computer = FactorComputer(factor_names=list(_BATCH_COMPUTABLE_FACTORS),
                               lookback_days=250, postprocess=POSTPROCESS)
    result = computer._compute_batch_factors(list(_BATCH_COMPUTABLE_FACTORS), chunk, DATE)
    if result is not None and not result.empty:
        ok = sum(1 for c in _BATCH_COMPUTABLE_FACTORS
                 if c in result.columns and not result[c].isna().all())
        store.merge_and_write(DATE, result, meta={"chunk": i // CHUNK},
                              force=False, on=["date", "symbol"])
        print(f"Chunk {i//CHUNK+1}: {len(chunk)} syms, {ok}/{len(_BATCH_COMPUTABLE_FACTORS)} OK, {time.time()-tc:.0f}s")
    else:
        print(f"Chunk {i//CHUNK+1}: FAILED")

# Verify
final = pd.read_parquet(CACHE_DIR / "factors" / YEAR / DATE / "factors.parquet")
print(f"\n✅ Final parquet: {len(final)} rows, {len(final.columns)} cols")

# Check key factors
for f in ["MAC5","MAC10","MAC20","MAC60","MAC120",
          "ATR14_raw","ATR6_raw","ATR14","ATR6",
          "VOL5","VOL10","VROC6","VROC12",
          "BIAS5","ROC6","ROC20","CCI10","Price1M","Rank1M"]:
    if f in final.columns:
        nn = final[f].notna().sum()
        print(f"  {f:20s}: {nn:>5d} non-NaN")
