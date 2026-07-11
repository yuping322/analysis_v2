"""Full-factor IC scan via FactorCache — writes results to disk, runs in background.

Usage:
    nohup python3 scripts/_full_scan_v3.py > logs/full_scan_v3.log 2>&1 &

Output:
    data_cache/temp/evaluation/full_scan_20260708/results_v3.csv
    data_cache/temp/evaluation/full_scan_20260708/top_factors.csv
    data_cache/temp/evaluation/full_scan_20260708/report.md
"""

from __future__ import annotations

import gc
import glob
import logging
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

# Ensure logs/ exists
os.makedirs("logs", exist_ok=True)
os.makedirs("data_cache/temp/evaluation/full_scan_20260708", exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("logs/full_scan_v3.log"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger("full_scan_v3")
t0 = time.time()


def main() -> None:
    from analysis_v2.core import FactorCache
    from analysis_v2.core.fast_ic import fast_ic_eval

    cache = FactorCache()

    # 1. Market panel
    logger.info("Loading market panel...")
    ohlcv = cache.load_market_panel("2026-01-05", "2026-06-30")
    close = ohlcv["close"]
    rets = close.pct_change().shift(-1)
    logger.info(f"Close: {close.shape}")

    # 2. Factor list — use FactorCache's own registry (faster than consolidated_v3 schema)
    logger.info("Listing available factors...")
    avail = cache.list_available("2026-01-05", "2026-06-30")
    logger.info(f"Available: {len(avail)} factors")

    # 3. Batch IC eval — chunk to keep memory bounded
    out_dir = Path("data_cache/temp/evaluation/full_scan_20260708")
    out_dir.mkdir(parents=True, exist_ok=True)

    all_results = []
    panels: dict[str, pd.DataFrame] = {}
    CHUNK = 100  # load 100 factors, eval, drop, repeat

    for i, name in enumerate(avail):
        try:
            f = cache.get(name, "2026-01-05", "2026-06-30")
            if f is None or f.empty or f.notna().sum().sum() == 0:
                continue
            # Align to rets panel
            f = f.reindex(index=close.index, columns=close.columns)
            panels[name] = f
        except Exception as e:
            logger.debug(f"  {name}: load error {type(e).__name__}")

        # Eval chunk
        if len(panels) >= CHUNK or i == len(avail) - 1:
            if not panels:
                continue
            try:
                r = fast_ic_eval(panels, rets, min_dates=10, min_stocks=30)
                if not r.empty:
                    all_results.append(r)
                    logger.info(
                        f"  [{i+1}/{len(avail)}] evaluated {len(panels)} → kept {len(r)} "
                        f"({time.time()-t0:.0f}s total)"
                    )
            except Exception as e:
                logger.warning(f"  eval chunk failed: {e}")
            panels = {}
            gc.collect()

    # 4. Merge + save
    if not all_results:
        logger.error("No results!")
        return

    df = pd.concat(all_results, ignore_index=True)
    df = df.drop_duplicates(subset='factor').reset_index(drop=True)
    df = df.sort_values("score", ascending=False).reset_index(drop=True)

    df.to_csv(out_dir / "results_v3.csv", index=False)
    logger.info(f"Total: {len(df)} factors with valid IC")

    # 5. Top 50 by score
    top = df.head(50).copy()
    top.to_csv(out_dir / "top_factors.csv", index=False)

    # 6. Markdown report
    md = ["# Full Factor IC Scan (2026-01-05 ~ 2026-06-30)\n"]
    md.append(f"- Total factors evaluated: **{len(df)}**\n")
    md.append(f"- Time: {time.time()-t0:.0f}s\n")
    md.append(f"- Date range: 2026-01-05 ~ 2026-06-30\n\n")
    md.append("## Top 30 by Score\n\n")
    md.append("| Rank | Factor | IC Mean | IC IR | Score |\n")
    md.append("|------|--------|----------|--------|-------|\n")
    for i, row in top.head(30).iterrows():
        md.append(
            f"| {i+1} | {row['factor']} | {row['ic_mean']:.4f} | "
            f"{row['ic_ir']:.3f} | {row['score']:.1f} |\n"
        )

    (out_dir / "report.md").write_text("".join(md))
    logger.info(f"Report written to {out_dir / 'report.md'}")
    logger.info(f"=== Done: {time.time()-t0:.0f}s ===")


if __name__ == "__main__":
    main()
