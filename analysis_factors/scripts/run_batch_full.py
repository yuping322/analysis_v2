"""Full batch recompute for 2024-06-04 — processes all symbols in chunks.

Usage:
    python3 analysis_factors/scripts/run_batch_full.py
"""
import glob
import logging
import sys
import time
from pathlib import Path

_proj = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_proj))
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

import numpy as np
import pandas as pd

from analysis_v2.core.cache import FactorStore
from analysis_v2.core.config import CACHE_DIR
from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.factor_compute.computer import (
    _BATCH_COMPUTABLE_FACTORS,
    FactorComputer,
)
from analysis_v2.factor_compute.config import POSTPROCESS
from analysis_v2.factor_compute.runner import get_commercial_symbols

DATE = "2024-06-04"
CHUNK_SIZE = 500  # symbols per chunk

# 1. Load ALL daily data
base = "data_cache/market_data/daily/stock_daily"
all_parts = sorted(glob.glob(f"{base}/date=*"))
start = (pd.Timestamp(DATE) - pd.Timedelta(days=375)).strftime("%Y-%m-%d")

target_data = pd.read_parquet(f"{base}/date={DATE}/data.parquet")
target_data = target_data[target_data["adjust"] == "qfq"]
all_symbols = get_commercial_symbols()
print(f"Total symbols: {len(all_symbols)}")

# 2. Load historical data (in chunks if needed, but we load all at once for now)
t0 = time.time()
frames = []
for p in all_parts:
    dt = p.split("date=")[1]
    if start <= dt <= DATE:
        seg = pd.read_parquet(f"{p}/data.parquet")
        seg = seg[seg["adjust"] == "qfq"] if "adjust" in seg.columns else seg
        if not seg.empty:
            frames.append(seg)

daily_all = pd.concat(frames, ignore_index=True)
daily_all = daily_all.drop_duplicates(subset=["symbol", "date"], keep="last")
daily_all = daily_all.sort_values(["symbol", "date"]).reset_index(drop=True)
for col in ["date", "symbol", "open", "high", "low", "close", "volume", "amount"]:
    if col not in daily_all.columns:
        daily_all[col] = np.nan
print(f"Historical: {len(daily_all)} rows, {daily_all['date'].nunique()} days ({time.time()-t0:.0f}s)")

# 3. Setup data source
class ChunkDataSource:
    def __init__(self, daily):
        self._daily = daily
    def get_stock_daily(self, symbols, start_date=None, end_date=None, adjust=None):
        return self._daily[self._daily["symbol"].isin(symbols)]
    def get_valuation(self, *args, **kwargs):
        return {}
    def get_financial(self, *args, **kwargs):
        return {}
    def get_industry_classification(self, *args, **kwargs):
        return None

DataSourceContext.set_data_source(ChunkDataSource(daily_all))

# 4. Compute in chunks
store = FactorStore(CACHE_DIR / "factors")
total_batch_ok = 0

for i in range(0, len(all_symbols), CHUNK_SIZE):
    chunk = all_symbols[i:i+CHUNK_SIZE]
    t_chunk = time.time()

    computer = FactorComputer(
        factor_names=list(_BATCH_COMPUTABLE_FACTORS),
        lookback_days=250, postprocess=POSTPROCESS,
    )
    result_df = computer._compute_batch_factors(
        list(_BATCH_COMPUTABLE_FACTORS), chunk, DATE,
    )

    if result_df is not None and not result_df.empty:
        batch_ok = sum(1 for c in _BATCH_COMPUTABLE_FACTORS
                       if c in result_df.columns and not result_df[c].isna().all())
        total_batch_ok += batch_ok
        meta = {"note": f"chunk_{i}", "chunk": i // CHUNK_SIZE}
        merged, _ = store.merge_and_write(DATE, result_df, meta=meta, force=False,
                                           on=["date", "symbol"])
        print(f"Chunk {i//CHUNK_SIZE+1}: {len(chunk)} syms, {len(result_df)} rows, "
              f"{batch_ok}/{len(_BATCH_COMPUTABLE_FACTORS)} batch OK, "
              f"{time.time()-t_chunk:.0f}s, merged={len(merged)} total")
    else:
        print(f"Chunk {i//CHUNK_SIZE+1}: FAILED for {len(chunk)} syms")

print(f"\n✅ Done! Total rows in parquet: {len(pd.read_parquet(CACHE_DIR/'factors'/DATE[:4]/DATE/'factors.parquet'))}")
