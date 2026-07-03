"""Fix all remaining data quality issues without heavy analysis_v2 imports.

Fixes:
  1. Compute amplitude for stock_daily
  2. Compute turnover_rate for stock_daily from daily_basic.turnover_rate_f
  3. Fix null-source rows in stock_valuation, money_flow, dragon_tiger, limit_data, shibor_rate
  4. Compute daily_return for fund_nav from nav
  5. Fix script_kit/cwl_portfolio columns (amount->shares if shares null)
"""

from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
os.chdir(str(PROJECT_ROOT))

DAILY_DIR = PROJECT_ROOT / "data_cache" / "market_data" / "daily"
STOCK_DAILY_DIR = DAILY_DIR / "stock_daily"
DAILY_BASIC_DIR = DAILY_DIR / "daily_basic"
STOCK_VALUATION_DIR = DAILY_DIR / "stock_valuation"
MONEY_FLOW_DIR = DAILY_DIR / "money_flow"
FUND_PORTFOLIO_DIR = DAILY_DIR / "fund_portfolio"
FUND_NAV_DIR = DAILY_DIR / "fund_nav"

RESULTS: dict[str, object] = {}


def _read_parts(table_dir: Path):
    """Generator yielding (file_path, dataframe) for each partition."""
    for p in sorted(table_dir.iterdir()):
        if not p.is_dir():
            continue
        f = p / "data.parquet"
        if not f.exists():
            continue
        try:
            df = pq.ParquetFile(f).read().to_pandas()
            if not df.empty:
                yield f, df
        except Exception as e:
            logger.warning("  Skip %s: %s", f, e)


def fix_amplitude():
    """Compute amplitude = (high - low) / pre_close * 100 where null."""
    logger.info("--- Fix: stock_daily amplitude ---")
    total = 0
    parts_count = 0
    for f, df in _read_parts(STOCK_DAILY_DIR):
        parts_count += 1
        mask = df["amplitude"].isna() & df["high"].notna() & df["low"].notna() & df["pre_close"].notna() & (df["pre_close"] != 0)
        if not mask.any():
            continue
        h = df.loc[mask, "high"].astype(float)
        l = df.loc[mask, "low"].astype(float)
        p = df.loc[mask, "pre_close"].astype(float)
        df.loc[mask, "amplitude"] = ((h - l) / p * 100).round(4)
        n = int(mask.sum())
        total += n
        pq.write_table(pa.Table.from_pandas(df, preserve_index=False), f)
        if parts_count % 500 == 0:
            logger.info("  Progress: %d files, fixed %d rows", parts_count, total)
    logger.info("  Amplitude fixed for %d rows across %d files", total, parts_count)
    RESULTS["fix_amplitude"] = {"fixed_rows": total, "files_processed": parts_count}


def fix_turnover_rate():
    """Compute turnover_rate for stock_daily from daily_basic.turnover_rate_f."""
    logger.info("--- Fix: stock_daily turnover_rate ---")

    # Build lookup from daily_basic
    logger.info("  Loading daily_basic turnover_rate_f...")
    lookup: dict[tuple[str, str], float] = {}
    db_count = 0
    for f, df in _read_parts(DAILY_BASIC_DIR):
        if "turnover_rate_f" not in df.columns or "symbol" not in df.columns:
            continue
        df_sub = df[df["turnover_rate_f"].notna() & (df["turnover_rate_f"] != 0)][["symbol", "date", "turnover_rate_f"]]
        df_sub["date"] = pd.to_datetime(df_sub["date"]).dt.normalize()
        for _, row in df_sub.iterrows():
            lookup[(str(row["symbol"]), row["date"].strftime("%Y-%m-%d"))] = float(row["turnover_rate_f"])
        db_count += 1
    logger.info("  daily_basic: %d files, %d lookup entries", db_count, len(lookup))

    fixed = 0
    files_changed = 0
    parts_count = 0
    for f, df in _read_parts(STOCK_DAILY_DIR):
        parts_count += 1
        mask = df["turnover_rate"].isna()
        if not mask.any():
            continue

        df["_date_norm"] = pd.to_datetime(df["date"]).dt.normalize()
        fix_indices: list[tuple[int, float]] = []
        for idx in df[mask].index:
            key = (str(df.at[idx, "symbol"]), df.at[idx, "_date_norm"].strftime("%Y-%m-%d"))
            val = lookup.get(key)
            if val is not None:
                fix_indices.append((idx, val))

        if fix_indices:
            for idx, val in fix_indices:
                df.at[idx, "turnover_rate"] = val
            fixed += len(fix_indices)
            files_changed += 1
            df.drop(columns=["_date_norm"], inplace=True)
            pq.write_table(pa.Table.from_pandas(df, preserve_index=False), f)

        if parts_count % 500 == 0:
            logger.info("  Progress: %d files, fixed %d rows", parts_count, fixed)

    logger.info("  Turnover_rate fixed for %d rows across %d files", fixed, files_changed)
    RESULTS["fix_turnover_rate"] = {"fixed_rows": fixed, "files_changed": files_changed}


def fix_null_sources():
    """Tag null _source rows in multiple tables."""
    tables_info = {
        "stock_valuation": (STOCK_VALUATION_DIR, "tushare_backfill"),
        "money_flow": (MONEY_FLOW_DIR, "tushare"),
        "dragon_tiger": (DAILY_DIR / "dragon_tiger", "tushare"),
        "limit_data": (DAILY_DIR / "limit_data", "tushare"),
        "shibor_rate": (DAILY_DIR / "shibor_rate", "tushare"),
    }
    logger.info("--- Fix: null sources in all tables ---")
    for table_name, (tbl_dir, tag_value) in tables_info.items():
        fixed = 0
        files_changed = 0
        parts_count = 0
        for f, df in _read_parts(tbl_dir):
            parts_count += 1
            if "_source" not in df.columns:
                continue
            mask = df["_source"].isna()
            if not mask.any():
                continue
            df.loc[mask, "_source"] = tag_value
            fixed += int(mask.sum())
            files_changed += 1
            pq.write_table(pa.Table.from_pandas(df, preserve_index=False), f)
        logger.info("  %s: fixed %d rows in %d/%d files", table_name, fixed, files_changed, parts_count)
        RESULTS.setdefault("fix_null_sources", {})[table_name] = {"fixed_rows": fixed, "files_changed": files_changed}


def fix_fund_nav():
    """Compute daily_return from nav."""
    logger.info("--- Fix: fund_nav daily_return ---")
    fixed = 0
    files_changed = 0
    for f, df in _read_parts(FUND_NAV_DIR):
        if "daily_return" not in df.columns or df["daily_return"].isna().sum() < len(df) * 0.5:
            continue
        df["date"] = pd.to_datetime(df["date"])
        df.sort_values(["fund_code", "date"], inplace=True)
        prev_nav = df.groupby("fund_code")["nav"].shift(1)
        mask = df["daily_return"].isna() & prev_nav.notna() & (prev_nav != 0)
        if not mask.any():
            continue
        df.loc[mask, "daily_return"] = ((df.loc[mask, "nav"] - prev_nav[mask]) / prev_nav[mask] * 100).round(4)
        fixed += int(mask.sum())
        files_changed += 1
        pq.write_table(pa.Table.from_pandas(df, preserve_index=False), f)
    logger.info("  Fund_nav: computed daily_return for %d rows in %d files", fixed, files_changed)
    RESULTS["fix_fund_nav"] = {"computed_from_nav": fixed, "files_changed": files_changed}


def fix_fund_portfolio():
    """Map amount->shares where shares is null."""
    logger.info("--- Fix: fund_portfolio amount->shares ---")
    fixed = 0
    files_changed = 0
    for f, df in _read_parts(FUND_PORTFOLIO_DIR):
        if "amount" not in df.columns or "shares" not in df.columns:
            continue
        mask = df["shares"].isna() & df["amount"].notna()
        if not mask.any():
            continue
        df.loc[mask, "shares"] = df.loc[mask, "amount"].astype(float) * 10000
        fixed += int(mask.sum())
        files_changed += 1
        pq.write_table(pa.Table.from_pandas(df, preserve_index=False), f)
    logger.info("  Fund_portfolio: filled shares from amount for %d rows in %d files", fixed, files_changed)
    RESULTS["fix_fund_portfolio"] = {"fixed_rows": fixed, "files_changed": files_changed}


def main():
    logger.info("=" * 60)
    logger.info("FIX ALL ISSUES V2 - lean script")
    logger.info("=" * 60)

    fix_null_sources()
    fix_amplitude()
    fix_turnover_rate()
    fix_fund_nav()
    fix_fund_portfolio()

    summary = PROJECT_ROOT / "data_cache" / "temp" / "fix_all_issues_v2_results.json"
    summary.parent.mkdir(parents=True, exist_ok=True)
    summary.write_text(json.dumps(RESULTS, ensure_ascii=False, indent=2, default=str))
    logger.info("\nDone! Results: %s", json.dumps(RESULTS, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
