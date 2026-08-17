"""Full IC scan v2: Load all 1764 factors via FactorCache, run fast_ic_eval in batches, save Top-N for Gate evaluation."""

import gc
import glob
import logging
import os
import time

import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("logs/full_eval_v2.log", mode="w"),
    ],
)
logger = logging.getLogger("full_eval")
t0 = time.time()

OUT_DIR = "data_cache/temp/evaluation/full_scan_20260708"
os.makedirs(OUT_DIR, exist_ok=True)

from analysis_v2.core import FactorCache
from analysis_v2.core.fast_ic import fast_ic_eval

cache = FactorCache()

# 1) Market data
logger.info("Loading market panel...")
ohlcv = cache.load_market_panel("2026-01-05", "2026-06-30")
close = ohlcv["close"]
rets = close.pct_change().shift(-1)
logger.info(f"Market: {close.shape}")

# 2) Factor list — use FactorCache.list_available (single source of truth)
avail = cache.list_available("2026-01-05", "2026-06-30")
logger.info(f"FactorCache available: {len(avail)}")

# 3) Batch load + IC scan
CHUNK = 100
all_panels = {}
chunk_idx = 0
loaded = 0
missing = []

for i, name in enumerate(avail):
    try:
        f = cache.get(name, "2026-01-05", "2026-06-30")
        if f is not None and not f.empty and f.notna().sum().sum() > 0:
            all_panels[name] = f
            loaded += 1
        else:
            missing.append(name)
    except Exception as e:
        missing.append(f"{name}: {type(e).__name__}")

    if (i + 1) % 50 == 0:
        logger.info(
            f"  [{i + 1}/{len(avail)}] loaded={loaded}, panels={len(all_panels)}, {time.time() - t0:.0f}s"
        )

    # Run IC every CHUNK panels
    if len(all_panels) >= CHUNK:
        logger.info(f"Running IC on {len(all_panels)} panels (chunk {chunk_idx})...")
        res = fast_ic_eval(all_panels, rets, min_dates=10, min_stocks=30)
        res.to_csv(f"{OUT_DIR}/chunk_{chunk_idx:03d}.csv", index=False)
        logger.info(f"  → {len(res)} factors with valid IC")
        all_panels = {}
        chunk_idx += 1
        gc.collect()

# Final chunk
if all_panels:
    logger.info(f"Final chunk: {len(all_panels)} panels")
    res = fast_ic_eval(all_panels, rets, min_dates=10, min_stocks=30)
    res.to_csv(f"{OUT_DIR}/chunk_{chunk_idx:03d}.csv", index=False)
    chunk_idx += 1

logger.info(f"Loaded: {loaded}/{len(avail)}, missing: {len(missing)}")

# 4) Concat all chunks
logger.info("Concatenating all chunk results...")
parts = []
for f in sorted(glob.glob(f"{OUT_DIR}/chunk_*.csv")):
    parts.append(pd.read_csv(f))
all_results = pd.concat(parts, ignore_index=True)
all_results = all_results.sort_values("score", ascending=False).reset_index(drop=True)
all_results.to_csv(f"{OUT_DIR}/all_results.csv", index=False)
logger.info(f"Total factors with valid IC: {len(all_results)}")

# Top 50
top50 = all_results.head(50)
top50.to_csv(f"{OUT_DIR}/top50.csv", index=False)

print("\n=== Top 20 factors by score ===")
print(
    top50.head(20)[
        ["factor", "n_dates", "n_stocks", "ic_mean", "ic_ir", "score"]
    ].to_string()
)

print("\n=== Summary ===")
print(f"Total factors available: {len(avail)}")
print(f"Factors successfully loaded: {loaded}")
print(f"Factors with valid IC: {len(all_results)}")
print(f"Factors with score > 50: {(all_results.score > 50).sum()}")
print(f"Factors with |IC_IR| > 0.5: {(all_results.ic_ir.abs() > 0.5).sum()}")
print(f"\n=== Total: {time.time() - t0:.0f}s ===")
