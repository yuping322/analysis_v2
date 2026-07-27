"""定向 sync 验证 — 写到临时目录，不碰正式 cache。

usage:
  python3 scripts/debug/_bulk_sync_validate_temp.py
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stderr,
)

# ── 1. monkey-patch config 路径常量 ─────────────────────────────────
TEMP_CACHE = Path("/var/folders/j9/7zb3x9657rj5ptnfbbb6q1740000gn/T/opencode/bulk_test_v2/data_cache")
TEMP_MARKET = TEMP_CACHE / "market_data"
TEMP_MARKET.mkdir(parents=True, exist_ok=True)
(TEMP_MARKET / "daily").mkdir(parents=True, exist_ok=True)

import analysis_v2.core.config as cfg  # noqa: E402

cfg.CACHE_DIR = TEMP_CACHE
cfg.MARKET_DATA_DIR = TEMP_MARKET
cfg.INDEX_DATA_DIR = TEMP_MARKET / "daily" / "index_daily"
cfg.TEMP_DIR = TEMP_CACHE / "temp"
cfg.TEMP_DIR.mkdir(parents=True, exist_ok=True)

import analysis_v2.data_download.config as ddcfg  # noqa: E402

ddcfg.DEFAULT_BASE_DIR = str(TEMP_MARKET)

import analysis_v2.data_download.fetcher as fetcher_mod  # noqa: E402

fetcher_mod.DEFAULT_BASE_DIR = str(TEMP_MARKET)

# ── 2. 跑 sync ────────────────────────────────────────────────────
from analysis_v2.data_download import DataDownloader  # noqa: E402

TARGET_DATES = ("2026-07-23", "2026-07-24")
TARGET_TABLES = ["stock_daily", "daily_basic", "north_holdings", "index_valuation"]

downloader = DataDownloader()
for end_date in TARGET_DATES:
    print(f"\n{'='*60}\n=== sync {end_date} ===\n{'='*60}", file=sys.stderr)
    result = downloader.download(
        plan_name="daily",
        start_date=end_date,
        end_date=end_date,
        force=True,
        tables=TARGET_TABLES,
        workers=1,
    )
    print(f"  ok={result.get('ok', 0)} fail={result.get('fail', 0)}", file=sys.stderr)

# ── 3. 验证 ──────────────────────────────────────────────────────
import pyarrow.parquet as pq  # noqa: E402

print(f"\n{'='*60}\n=== Verification ===\n{'='*60}", file=sys.stderr)
for table in TARGET_TABLES:
    for d in TARGET_DATES:
        path = TEMP_MARKET / "daily" / table / f"date={d}" / "data.parquet"
        if path.exists():
            md = pq.ParquetFile(path).metadata
            print(f"  {table} {d}: rows={md.num_rows} cols={md.num_columns}")
        else:
            print(f"  {table} {d}: MISSING")
