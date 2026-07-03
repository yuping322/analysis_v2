"""Fix remaining issues: stock_daily null sources, daily_basic backfill,
stock_valuation gap check, fund_portfolio mapping check.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from pathlib import Path

import dotenv; dotenv.load_dotenv()
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
DAILY_DIR = PROJECT_ROOT / "data_cache" / "market_data" / "daily"
STOCK_DAILY_DIR = DAILY_DIR / "stock_daily"
DAILY_BASIC_DIR = DAILY_DIR / "daily_basic"
FUND_PORTFOLIO_DIR = DAILY_DIR / "fund_portfolio"

RESULTS: dict[str, object] = {}


def fix_stock_daily_null_source():
    logger.info("--- Fix: stock_daily null _source ---")
    fixed = 0
    files_changed = 0
    parts = sorted(p for p in STOCK_DAILY_DIR.iterdir() if p.is_dir())
    for idx, p in enumerate(parts):
        f = p / "data.parquet"
        if not f.exists():
            continue
        try:
            data = pq.ParquetFile(f).read().to_pandas()
        except Exception:
            continue
        if data.empty:
            continue
        mask = data["_source"].isna()
        if not mask.any():
            continue
        data.loc[mask, "_source"] = "tushare"
        fixed += int(mask.sum())
        files_changed += 1
        pq.write_table(pa.Table.from_pandas(data, preserve_index=False), f)
        if (idx + 1) % 500 == 0:
            logger.info("  Progress: %d/%d files, fixed %d rows", idx + 1, len(parts), fixed)
    RESULTS["fix_stock_daily_null_source"] = {"fixed_rows": fixed, "files_changed": files_changed}
    logger.info("  stock_daily: fixed %d null _source rows in %d files", fixed, files_changed)


def fix_daily_basic_backfill():
    """Download daily_basic 2013-2017 by YEAR (not by day) via tushare."""
    logger.info("--- Fix: daily_basic backfill 2013-2017 ---")
    import tushare as ts
    ts.set_token(os.environ["ANALYSIS_TUSHARE_TOKEN"])
    pro = ts.pro_api(timeout=30)

    sym_file = PROJECT_ROOT / "analysis_v2" / "core" / "all_symbols.txt"
    all_sym = [s.strip() for s in sym_file.read_text().splitlines() if s.strip() and not s.startswith("#")]
    a_share = [s for s in all_sym if s.split(".")[0].startswith(("6", "0", "3")) and s.split(".")[-1] in ("SZ", "SH")]

    # Already existing dates
    existing_dates = set()
    for p in DAILY_BASIC_DIR.iterdir():
        if p.is_dir():
            existing_dates.add(p.name.replace("date=", ""))
    min_existing = min(existing_dates) if existing_dates else "2099-12-31"
    logger.info("  daily_basic exists: %s to %s (%d dates)", min_existing,
                max(existing_dates) if existing_dates else "?", len(existing_dates))
    if min_existing <= "2013-12-31":
        logger.info("  Already covers 2013, skipping backfill")
        RESULTS["fix_daily_basic_backfill"] = {"status": "already_at_2013"}
        return

    years = ["2013", "2014", "2015", "2016", "2017"]
    keep_cols = ["symbol", "date", "close", "turnover_rate", "turnover_rate_f",
                 "volume_ratio", "pe", "pe_ttm", "pb", "ps", "ps_ttm",
                 "dv_ratio", "dv_ttm", "total_share", "float_share",
                 "free_share", "total_mv", "circ_mv"]
    total_rows = 0

    for year in years:
        year_rows = 0
        for batch_i in range(0, len(a_share), 500):
            batch = a_share[batch_i:batch_i + 500]
            ts_codes = ",".join(s for s in batch)
            try:
                df = pro.daily_basic(ts_code=ts_codes, start_date=f"{year}0101", end_date=f"{year}1231")
                time.sleep(0.3)
            except Exception as e:
                logger.warning("  %s batch %d/%d failed: %s", year, batch_i // 500,
                               len(a_share) // 500, e)
                time.sleep(1.0)
                continue
            if df.empty:
                continue
            df.rename(columns={"ts_code": "symbol", "trade_date": "date"}, inplace=True)
            df["date"] = pd.to_datetime(df["date"])
            for c in keep_cols:
                if c not in df.columns:
                    df[c] = None
            df["_source"] = "tushare"
            df = df[[c for c in keep_cols + ["_source"] if c in df.columns]]
            for date_val, group in df.groupby(df["date"].dt.date):
                date_str = date_val.strftime("%Y-%m-%d")
                out_dir = DAILY_BASIC_DIR / f"date={date_str}"
                out_file = out_dir / "data.parquet"
                if out_file.exists() and out_file.stat().st_size > 100:
                    continue
                out_dir.mkdir(parents=True, exist_ok=True)
                pq.write_table(pa.Table.from_pandas(group, preserve_index=False), out_file)
                year_rows += len(group)
        total_rows += year_rows
        logger.info("  daily_basic %s: got %d rows", year, year_rows)

    RESULTS["fix_daily_basic_backfill"] = {"rows_added": total_rows}
    logger.info("  daily_basic backfill: %d rows total", total_rows)


def check_fund_portfolio():
    logger.info("--- Check: fund_portfolio mapping issue ---")
    # Check existing columns
    parts = sorted(p for p in FUND_PORTFOLIO_DIR.iterdir() if p.is_dir())
    if not parts:
        logger.info("  No fund_portfolio data")
        RESULTS["check_fund_portfolio"] = {"status": "no_data"}
        return
    sample_file = parts[0] / "data.parquet"
    sample = pq.ParquetFile(sample_file).read().to_pandas()
    logger.info("  Columns: %s", list(sample.columns))
    logger.info("  weight null: %.1f%%, shares null: %.1f%%",
                sample["weight"].isna().mean() * 100, sample["shares"].isna().mean() * 100)
    logger.info("  market_value present: %s", sample["market_value"].notna().any())
    RESULTS["check_fund_portfolio"] = {
        "columns": list(sample.columns),
        "weight_null_pct": round(sample["weight"].isna().mean() * 100, 1),
        "shares_null_pct": round(sample["shares"].isna().mean() * 100, 1),
        "note": "Need downloader mapping fix: weight=stk_mkv_ratio, shares=amount"
    }


def check_stock_valuation_gap():
    logger.info("--- Check: stock_valuation gap ---")
    import duckdb
    con = duckdb.connect()
    src_dist = con.execute("""
        SELECT _source, count(*) as cnt
        FROM read_parquet('data_cache/market_data/daily/stock_valuation/**/*.parquet',
            hive_partitioning=true, union_by_name=true)
        GROUP BY _source ORDER BY cnt DESC
    """).fetchdf()
    logger.info("  Sources:\n%s", src_dist.to_string())

    RESULTS["check_stock_valuation_gap"] = {
        "source_distribution": {str(k): int(v) for k, v in src_dist.set_index("_source").to_dict()["cnt"].items()},
        "note": "tushare_backfill data (7.3M rows) lacks dv_ratio/dv_ttm. Need CLI bulk sync."
    }


def main():
    logger.info("=" * 60)
    logger.info("REMAINING FIXES BATCH")
    logger.info("=" * 60)

    fix_stock_daily_null_source()
    fix_daily_basic_backfill()
    check_fund_portfolio()
    check_stock_valuation_gap()

    out = PROJECT_ROOT / "data_cache" / "temp" / "remaining_fixes_results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(RESULTS, ensure_ascii=False, indent=2, default=str))
    logger.info("\nDone! Results: %s", json.dumps(RESULTS, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
