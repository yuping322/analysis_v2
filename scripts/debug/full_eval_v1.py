"""全量 IC 扫描 v1：通过 FactorCache 直接读 1027 因子，分批跑 fast_ic_eval，合并结果。"""

import gc
import glob
import logging
import os
import sys
import time

import pandas as pd
import pyarrow.parquet as pq

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger("eval_v1")
t0 = time.time()

from analysis_v2.core import FactorCache
from analysis_v2.core.fast_ic import fast_ic_eval

cache = FactorCache()
ohlcv = cache.load_market_panel("2026-01-05", "2026-06-30")
close = ohlcv["close"]
rets = close.pct_change().shift(-1)
logger.info(f"Market: {close.shape}")

# 因子列表
files = sorted(glob.glob("data_cache/factors/consolidated_v3/2026/factors_*.parquet"))
s = pq.read_schema(files[0])
meta = {
    "date",
    "symbol",
    "__fragment_index",
    "__batch_index",
    "__last_in_fragment",
    "__filename",
}
all_names = [c for c in s.names if c not in meta]
logger.info(f"Target: {len(all_names)} factors")

# 输出目录
out_dir = "data_cache/temp/evaluation/full_scan_20260708"
os.makedirs(out_dir, exist_ok=True)

# 检查已有 chunk 文件，支持断点续跑
import re

done_chunks = set()
for fn in os.listdir(out_dir):
    m = re.match(r"results_chunk_(\d+)\.csv", fn)
    if m:
        done_chunks.add(int(m.group(1)))
logger.info(f"Resuming: {len(done_chunks)} chunks already done")

CHUNK = 25
panels = {}
chunk_idx = 0
all_results = []

# 用 cache.get_with_returns 一次拿因子+returns
for i, name in enumerate(all_names):
    # chunk boundary?
    if i % CHUNK == 0:
        chunk_idx = i
        # 已经处理过的 chunk，跳过加载
        if chunk_idx in done_chunks:
            logger.info(
                f"  [{i}/{len(all_names)}] chunk {chunk_idx} already done, skipping load"
            )
            panels = {}
            continue
        # 如果累计够了，先评估再清空
        if panels:
            res = fast_ic_eval(panels, rets, min_dates=10, min_stocks=30)
            res.to_csv(f"{out_dir}/results_chunk_{chunk_idx - CHUNK}.csv", index=False)
            logger.info(
                f"  → chunk {chunk_idx - CHUNK}: {len(res)} factors, {time.time() - t0:.0f}s"
            )
            all_results.append(res)
            panels = {}
            gc.collect()

    try:
        f = cache.get(name, "2026-01-05", "2026-06-30")
        if f is not None and not f.empty and f.notna().sum().sum() > 0:
            panels[name] = f
    except Exception:
        pass

# 最后一批
if panels and chunk_idx not in done_chunks:
    res = fast_ic_eval(panels, rets, min_dates=10, min_stocks=30)
    res.to_csv(f"{out_dir}/results_chunk_final.csv", index=False)
    all_results.append(res)
    logger.info(f"  → final chunk: {len(res)} factors")

# 合并所有 chunk
import glob as glb

all_csvs = sorted(glb.glob(f"{out_dir}/results_chunk_*.csv"))
logger.info(f"Merging {len(all_csvs)} chunk CSVs...")
merged = pd.concat([pd.read_csv(f) for f in all_csvs], ignore_index=True)
merged = merged.drop_duplicates(subset=["factor"]).reset_index(drop=True)
merged = merged.sort_values("score", ascending=False)
merged.to_csv(f"{out_dir}/results_merged.csv", index=False)

logger.info(f"=== Total: {len(merged)} factors, {time.time() - t0:.0f}s ===")

# Top 30
print("\n=== Top 30 by score ===")
print(
    merged.head(30)[
        ["factor", "n_dates", "n_stocks", "ic_mean", "ic_ir", "score"]
    ].to_string()
)

print("\n=== Score distribution ===")
print(f"  Score > 80: {(merged.score > 80).sum()}")
print(f"  Score 60-80: {((merged.score > 60) & (merged.score <= 80)).sum()}")
print(f"  Score 40-60: {((merged.score > 40) & (merged.score <= 60)).sum()}")
print(f"  Score <= 40: {(merged.score <= 40).sum()}")
