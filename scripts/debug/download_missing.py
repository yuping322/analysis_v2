#!/usr/bin/env python3
"""
Missing Data Download Script
Tries to download each of the 15 missing tables from available sources.
"""
from __future__ import annotations

import logging, os, sys, time, signal
from pathlib import Path

os.environ["ANALYSIS_LOG_LEVEL"] = "ERROR"
logging.basicConfig(level=logging.ERROR, format="%(message)s")
logger = logging.getLogger("download_missing")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from analysis_v2.data.router import AutoDataSource
from analysis_v2.core.schemas.base import TABLES
# StoreManager removed

# Tables to try downloading
MISSING_TABLES = [
    ("call_auction", lambda ds: ds.get_call_auction("000001.SZ", "2026-07-01")),
    ("dividend_detail", lambda ds: ds.get_dividend_detail("000001")),
    ("fina_indicator", lambda ds: ds.get_fina_indicator("000001")),
    ("index_minute", lambda ds: ds.get_index_minute("000001.SH", "2026-07-01")),
    ("interactive_qa", lambda ds: ds.get_interactive_qa("000001")),
    ("macro_series", lambda ds: ds.get_macro_series("M2")),
    ("news_flash", lambda ds: ds.get_news_flash("2026-07-01")),
    ("news_sources", lambda ds: ds.get_news_sources()),
    ("policy_news", lambda ds: ds.get_policy_news()),
    ("share_structure", lambda ds: ds.get_share_structure("000001")),
    ("stock_hot_rank", lambda ds: ds.get_stock_hot_rank("2026-07-01")),
    ("stock_news", lambda ds: ds.get_stock_news("000001")),
    ("stock_pledge_detail", lambda ds: ds.get_pledge_detail("000001")),
    ("theme_meta", lambda ds: ds.get_theme_list()),
    ("theme_stock", lambda ds: ds.get_theme_basket("区块链")),
]

RESULTS_FILE = PROJECT_ROOT / "data_cache" / "temp" / "reports" / "download_results.md"

ds = AutoDataSource()

results = []

for tbl_name, fetch_fn in MISSING_TABLES:
    print(f"[{tbl_name}] ", end="", flush=True)

    ct = TABLES.get(tbl_name)
    if ct is None:
        results.append((tbl_name, "SKIP", "Table not in registry"))
        print("SKIP (not in registry)")
        continue

    # Check if already has data
    target = PROJECT_ROOT / "data_cache" / "market_data" / ct.storage_layer / tbl_name
    if target.exists() and any(target.iterdir()):
        results.append((tbl_name, "EXISTS", "Already has data"))
        print("EXISTS")
        continue

    # Timeout handler
    class TimeoutError(Exception):
        pass

    def handler(signum, frame):
        raise TimeoutError("timed out")

    signal.signal(signal.SIGALRM, handler)
    signal.alarm(30)  # 30 second timeout per table

    try:
        result = fetch_fn(ds)
        signal.alarm(0)

        if result is not None:
            n = len(result) if hasattr(result, "__len__") else "?"
            status = "OK" if (hasattr(result, "empty") and not result.empty) else "EMPTY"
            results.append((tbl_name, status, f"{n} rows"))
            print(f"{status} ({n} rows)")
        else:
            results.append((tbl_name, "EMPTY", "None"))
            print("EMPTY (None)")
    except TimeoutError:
        results.append((tbl_name, "TIMEOUT", ">30s"))
        print("TIMEOUT (>30s)")
    except Exception as e:
        msg = str(e)[:100]
        results.append((tbl_name, "FAIL", msg))
        print(f"FAIL: {msg}")

    signal.alarm(0)
    time.sleep(0.3)

# Write results
report = ["# Missing Data Download Results\n"]
report.append(f"| Table | Status | Details |")
report.append(f"|-------|--------|---------|")
for tbl, status, detail in results:
    report.append(f"| {tbl} | {status} | {detail} |")

report.append(f"\n\n**Summary**: {sum(1 for _, s, _ in results if s == 'OK')} OK, "
      f"{sum(1 for _, s, _ in results if s == 'EXISTS')} EXISTS, "
      f"{sum(1 for _, s, _ in results if s == 'EMPTY')} EMPTY, "
      f"{sum(1 for _, s, _ in results if s in ('FAIL', 'TIMEOUT', 'SKIP'))} FAIL/TIMEOUT/SKIP")

RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
RESULTS_FILE.write_text("\n".join(report))
print(f"\nReport: {RESULTS_FILE}")
