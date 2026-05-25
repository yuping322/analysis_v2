#!/usr/bin/env python3
"""验证 DataLoader 全量加载 vs 分块加载的内存差异。

用法:
    python scripts/debug/verify_loader_memory.py
    python scripts/debug/verify_loader_memory.py --dates 500 --chunk-sizes 30 60 100

输出各方法在指定日期范围内的峰值 RSS 对比表。
"""

from __future__ import annotations

import argparse
import gc
import glob
import logging
import resource
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from analysis_v2.core.config import MARKET_DATA_DIR
from analysis_v2.evaluation.cli.loader import DataLoader

logger = logging.getLogger(__name__)

FACTOR_DIR = Path("data_cache/factors")


def _maxrss_kb() -> int:
    gc.collect()
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def run_close_panel_benchmark(
    loader: DataLoader,
    chunk_days: int | None = None,
) -> float:
    """Run a load method and return peak RSS delta in MB."""
    rss0 = _maxrss_kb()
    t0 = time.time()

    if chunk_days is None:
        _ = loader.load_close_panel()
    else:
        for _ in loader.load_close_panel_chunked(chunk_days=chunk_days):
            pass

    elapsed = time.time() - t0
    rss_peak = _maxrss_kb()
    delta_mb = (rss_peak - rss0) / 1024
    meth = "close_panel" if chunk_days is None else f"close_chunked({chunk_days})"
    print(f"  {meth:30s}  peak={delta_mb:>8.1f} MB  elapsed={elapsed:>6.1f}s")
    return delta_mb


def main():
    parser = argparse.ArgumentParser(description="Verify loader memory usage")
    parser.add_argument(
        "--dates", type=int, default=500, help="Number of trading dates to load"
    )
    parser.add_argument(
        "--chunk-sizes",
        type=int,
        nargs="+",
        default=[30, 60, 100, 200],
        help="Chunk sizes to test",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

    mdir = MARKET_DATA_DIR / "daily" / "stock_daily"
    if not mdir.exists():
        print(f"ERROR: market data dir not found: {mdir}")
        sys.exit(1)

    loader = DataLoader(factor_dir=FACTOR_DIR, market_dir=mdir)

    # Get actual date count
    files = sorted(glob.glob(str(mdir / "date=*" / "data*.parquet")))
    if not files:
        print(f"ERROR: no data files in {mdir}")
        sys.exit(1)
    actual_dates = len(files)

    print(
        f"\n=== Memory benchmark: {actual_dates} dates available, limiting to ~{args.dates} ==="
    )
    print(f"{'Method':30s}  {'Peak RSS':>12s}  {'Time':>10s}")
    print("-" * 56)

    # 1. Full load baseline
    print("\n[Full load]")
    run_close_panel_benchmark(loader, chunk_days=None)
    gc.collect()

    # 2. Chunked loads
    for cd in args.chunk_sizes:
        gc.collect()
        print(f"\n[Chunked chunk_days={cd}]")
        run_close_panel_benchmark(loader, chunk_days=cd)
        gc.collect()

    print("\nDone. Expect chunked variants to show significantly lower peak RSS.")


if __name__ == "__main__":
    main()
