"""Batch recompute all factors for April 2026 dates, merging into existing parquet.

Usage:
    python3 analysis_factors/scripts/recompute_april2026.py
"""
import glob
import logging
import sys
import time
from pathlib import Path

_proj = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_proj))
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("recompute")
logger.setLevel(logging.INFO)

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

# ─── Dates to process ──────────────────────────────────────
APRIL_DATES = sorted([
    d.name for d in (Path("data_cache/factors/2026")).iterdir()
    if d.is_dir() and d.name.startswith("2026-04")
])

print(f"Processing {len(APRIL_DATES)} dates: {APRIL_DATES[0]} ~ {APRIL_DATES[-1]}")

# ─── Load ALL commercial symbols ───────────────────────────
comm_files = sorted(glob.glob("data_cache/ml_data/factors/2026/factors_*.csv"))
comm = pd.read_csv(comm_files[0])
syms = sorted(set(comm["instrument"].str.replace(".XSHE",".SZ").str.replace(".XSHG",".SH")))
print(f"Commercial symbols: {len(syms)}")

# ─── Load ALL daily data once (for the full period) ────────
base = "data_cache/market_data/daily/stock_daily"
all_parts = sorted(glob.glob(f"{base}/date=*"))
# Need data from ~2025-04 to 2026-04 (1 year + buffer for shift(252))
min_date = (pd.Timestamp(APRIL_DATES[0]) - pd.Timedelta(days=600)).strftime("%Y-%m-%d")
max_date = APRIL_DATES[-1]

t0 = time.time()
frames = []
for p in all_parts:
    dt = p.split("date=")[1]
    if min_date <= dt <= max_date:
        seg = pd.read_parquet(f"{p}/data.parquet")
        seg = seg[seg["adjust"] == "qfq"] if "adjust" in seg.columns else seg
        seg = seg[seg["symbol"].isin(syms)]
        if not seg.empty:
            frames.append(seg)

daily_all = pd.concat(frames, ignore_index=True)
daily_all["date"] = pd.to_datetime(daily_all["date"]).dt.strftime("%Y-%m-%d")
daily_all = daily_all.drop_duplicates(subset=["symbol", "date"], keep="last")
daily_all = daily_all.sort_values(["symbol", "date"]).reset_index(drop=True)
for col in ["date", "symbol", "open", "high", "low", "close", "volume", "amount", "turnover_rate"]:
    if col not in daily_all.columns:
        daily_all[col] = np.nan
print(f"Historical data: {len(daily_all)} rows, {daily_all['date'].nunique()} days [{time.time()-t0:.0f}s]")

# ─── Per-date batch compute & merge ────────────────────────
CHUNK_SIZE = 500
store = FactorStore(CACHE_DIR / "factors")

for date_str in APRIL_DATES:
    t_date = time.time()
    year = date_str[:4]

    # Filter daily data up to this date
    daily = daily_all[daily_all["date"] <= date_str].copy()

    # Setup data source
    class DailySource:
        def get_stock_daily(self, symbols, start_date=None, end_date=None, adjust=None):
            return daily[daily["symbol"].isin(symbols)]
        def get_valuation(self, *args, **kwargs):
            return pd.DataFrame()
        def get_financial(self, *args, **kwargs):
            return {}
        def get_industry_classification(self, *args, **kwargs):
            return None
    DataSourceContext.set_data_source(DailySource())

    # Compute in chunks
    n_ok = 0
    for i in range(0, len(syms), CHUNK_SIZE):
        chunk = syms[i:i+CHUNK_SIZE]
        computer = FactorComputer(
            factor_names=list(_BATCH_COMPUTABLE_FACTORS),
            lookback_days=250, postprocess=POSTPROCESS,
        )
        result = computer._compute_batch_factors(
            list(_BATCH_COMPUTABLE_FACTORS), chunk, date_str,
        )
        if result is not None and not result.empty:
            ok = sum(1 for c in _BATCH_COMPUTABLE_FACTORS
                     if c in result.columns and not result[c].isna().all())
            n_ok = max(n_ok, ok)
            store.merge_and_write(date_str, result, meta={"chunk": i // CHUNK_SIZE},
                                  force=False, on=["date", "symbol"])

    # Verify result
    parquet_path = CACHE_DIR / "factors" / year / date_str / "factors.parquet"
    if parquet_path.exists():
        final = pd.read_parquet(parquet_path)
        # Check which batch factors now have data
        batch_filled = 0
        for c in _BATCH_COMPUTABLE_FACTORS:
            if c in final.columns and not final[c].isna().all():
                batch_filled += 1
        # Check commercial coverage
        comm_path = Path(f"data_cache/ml_data/factors/{year}/factors_{date_str.replace('-','')}.csv")
        if comm_path.exists():
            comm_df = pd.read_csv(comm_path)
            comm_cols = set(comm_df.columns) - {"instrument","trade_date","symbol",
                "is_suspended","is_st","risk_flag","future_return_1d","label"}
            our_cols = set(final.columns) - {"date","symbol"}
            matched = len(comm_cols & our_cols)
            missing = len(comm_cols - our_cols)
            print(f"  {date_str}: {batch_filled}/{len(_BATCH_COMPUTABLE_FACTORS)} batch OK, "
                  f"{matched} matched, {missing} missing [{time.time()-t_date:.0f}s]")
        else:
            print(f"  {date_str}: {batch_filled}/{len(_BATCH_COMPUTABLE_FACTORS)} batch OK [{time.time()-t_date:.0f}s]")

print(f"\n✅ Done! Processed {len(APRIL_DATES)} dates.")
