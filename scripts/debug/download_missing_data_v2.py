"""Download missing stock_daily 2026-07-02 data from tushare.

Lean script - avoids heavy analysis_v2 imports.
"""
from __future__ import annotations

import json
import logging
import os
import sys
import time
from pathlib import Path

import dotenv; dotenv.load_dotenv()
os.environ["USE_PYARROW"] = "1"

import tushare as ts
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ts.set_token(os.environ["ANALYSIS_TUSHARE_TOKEN"])
pro = ts.pro_api(timeout=30)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
STOCK_DAILY_DIR = PROJECT_ROOT / "data_cache" / "market_data" / "daily" / "stock_daily"

# Read symbols
symbol_file = PROJECT_ROOT / "analysis_v2" / "core" / "all_symbols.txt"
all_symbols = [s.strip() for s in symbol_file.read_text().splitlines()
               if s.strip() and not s.startswith("#")]
a_share = [s for s in all_symbols if
           s.split(".")[0].startswith(("6", "0", "3")) and s.split(".")[-1] in ("SZ", "SH")]
logger.info("Total: %d, A-shares: %d", len(all_symbols), len(a_share))

missing_dates = ["20260702"]
results = {}

for date_str in missing_dates:
    date_disp = f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:]}"
    out_dir = STOCK_DAILY_DIR / f"date={date_disp}"
    out_file = out_dir / "data.parquet"

    if out_file.exists():
        existing = pq.ParquetFile(out_file).read().to_pandas()
        if len(existing) > 500:
            logger.info("  stock_daily %s already has %d rows (%d stocks), skipping",
                        date_disp, len(existing), existing["symbol"].nunique())
            continue
        logger.info("  Partial file exists (%d rows), re-downloading...", len(existing))
    else:
        logger.info("  Downloading stock_daily %s...", date_disp)

    out_dir.mkdir(parents=True, exist_ok=True)

    # Download in batches of 500
    all_rows = []
    batch_count = 0
    for i in range(0, len(a_share), 500):
        batch = a_share[i:i + 500]
        ts_codes = ",".join(s for s in batch)
        try:
            df = pro.daily(ts_code=ts_codes, start_date=date_str, end_date=date_str)
            if not df.empty:
                all_rows.append(df)
            time.sleep(0.35)
        except Exception as e:
            logger.warning("  Batch %d failed: %s", i // 500, e)
        batch_count += 1
        if batch_count % 10 == 0:
            logger.info("  Progress: %d/%d batches (%d rows so far)",
                        batch_count, len(a_share) // 500 + 1, sum(len(r) for r in all_rows))

    if not all_rows:
        logger.warning("  No data for %s", date_disp)
        results[date_str] = {"rows": 0, "status": "no_data"}
        continue

    data = pd.concat(all_rows, ignore_index=True)
    del all_rows

    col_map = {"ts_code": "symbol", "trade_date": "date", "pct_chg": "change_pct", "vol": "volume"}
    data.rename(columns=col_map, inplace=True)
    data["_source"] = "tushare"
    data["adjust"] = None
    data["amplitude"] = None
    data["turnover_rate"] = None
    data["date"] = pd.to_datetime(data["date"])

    std_cols = ["symbol", "date", "open", "high", "low", "close", "pre_close",
                "change", "change_pct", "amplitude", "volume", "amount",
                "turnover_rate", "adjust", "_source"]
    for c in std_cols:
        if c not in data.columns:
            data[c] = None
    for c in ["open", "high", "low", "close", "pre_close", "change", "change_pct", "volume", "amount"]:
        if c in data.columns:
            data[c] = pd.to_numeric(data[c], errors="coerce")

    data = data[std_cols]
    table = pa.Table.from_pandas(data, preserve_index=False)
    pq.write_table(table, out_file)

    n_stocks = data["symbol"].nunique()
    logger.info("  Downloaded stock_daily %s: %d rows, %d stocks", date_disp, len(data), n_stocks)
    results[date_str] = {"rows": len(data), "stocks": n_stocks}

out_path = PROJECT_ROOT / "data_cache" / "temp" / "download_results.json"
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2))
logger.info("Done! Results: %s", json.dumps(results))
