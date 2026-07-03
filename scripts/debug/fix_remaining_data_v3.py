"""Unified fix script: stock_valuation dv_ratio, fund_portfolio weight/shares, index_valuation schema.

This script handles three major data quality issues:
1. stock_valuation: Fill dv_ratio/dv_ttm from tushare daily_basic API (per-partition read)
2. fund_portfolio: Re-download weight/shares from tushare fund_portfolio API (by fund code)
3. index_valuation: Fix 17 partitions with wrong schema

Important: Reads partitions one-at-a-time (not glob/DuckDB) to avoid schema mismatch.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import dotenv

dotenv.load_dotenv()

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# ── Config ──────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(os.getcwd())
DAILY_DIR = PROJECT_ROOT / "data_cache" / "market_data" / "daily"
RESULTS: dict[str, object] = {}

# Rate limit for tushare paid user: ~200 calls/min → 0.3s between calls
API_DELAY = 0.35
TUSHARE_TOKEN = os.environ.get("ANALYSIS_TUSHARE_TOKEN", "")


def _get_pro():
    """Get tushare pro API handle (lazy init)."""
    import tushare as ts
    ts.set_token(TUSHARE_TOKEN)
    return ts.pro_api(timeout=30)


def _read_parts(table_dir: Path):
    """Generator yielding (parquet_path, dataframe) for each partition."""
    for p in sorted(table_dir.iterdir()):
        if not p.is_dir():
            continue
        f = p / "data.parquet"
        if not f.exists():
            continue
        try:
            # Read ONE file at a time — avoids schema mismatch across partitions
            df = pq.ParquetFile(f).read().to_pandas()
            if not df.empty:
                yield f, df
        except Exception as e:
            logger.warning("    Skip %s: %s", f, e)


def norm_sym(s: str) -> str:
    """Normalize symbol: 000001.SZ -> sz000001"""
    s = str(s).strip()
    if "." in s:
        code, suffix = s.split(".", 1)
        code = code.zfill(6)
        suffix = suffix.upper()
        if suffix == "SZ":
            return f"sz{code}"
        elif suffix == "SH":
            return f"sh{code}"
        elif suffix == "BJ":
            return f"bj{code}"
    return s


# ══════════════════════════════════════════════════
# 1. FIX STOCK_VALUATION dv_ratio/dv_ttm
# ══════════════════════════════════════════════════

def fix_stock_valuation():
    """Fill dv_ratio/dv_ttm for stock_valuation from daily_basic API.

    Reads partitions one-at-a-time. For each date where dv_ratio is mostly null,
    downloads daily_basic(trade_date=...) and merges.
    """
    logger.info("=" * 60)
    logger.info("PHASE 1: Stock Valuation dv_ratio/dv_ttm")
    logger.info("=" * 60)

    sv_dir = DAILY_DIR / "stock_valuation"
    if not sv_dir.exists():
        logger.warning("  Directory not found, skipping")
        RESULTS["fix_stock_valuation"] = {"status": "no_dir"}
        return

    pro = _get_pro()

    # Get all partition directories
    parts = sorted(p for p in sv_dir.iterdir() if p.is_dir())
    logger.info("  stock_valuation partitions: %d", len(parts))

    # Only fix dates from 2018-01-01 onwards (older dates already have data from tushare original)
    fix_dates = [p.name.replace("date=", "") for p in parts if p.name.startswith("date=201")]
    fix_dates = [d for d in fix_dates if d >= "2018-01-01"]
    # Also include 2026-2027 dates
    fix_dates += [p.name.replace("date=", "") for p in parts if p.name.startswith("date=202")
                  and p.name.replace("date=", "") >= "2018-01-01"
                  and p.name.replace("date=", "") not in fix_dates]

    logger.info("  Dates to check (2018+): %d", len(fix_dates))

    total_fixed = 0
    total_api_calls = 0
    total_skipped_dates = 0
    total_partial_dates = 0
    total_full_dates = 0

    for i, date_str in enumerate(fix_dates):
        part_dir = sv_dir / f"date={date_str}"
        parquet_file = part_dir / "data.parquet"
        if not parquet_file.exists():
            continue

        try:
            existing = pq.ParquetFile(parquet_file).read().to_pandas()
        except Exception as e:
            logger.warning("  [%d/%d] %s: read error - %s", i + 1, len(fix_dates), date_str, e)
            continue

        if existing.empty:
            continue

        # Check if dv_ratio needs filling
        dv_null = existing["dv_ratio"].isna().sum()
        if dv_null == 0:
            total_full_dates += 1
            continue  # Already full - skip API call!

        if dv_null < len(existing) * 0.5:
            total_partial_dates += 1
            # Still try to fix remaining nulls, but skip if only a few left

        # Download daily_basic for this trade date
        ts_date = date_str.replace("-", "")
        try:
            df = pro.daily_basic(trade_date=ts_date)
            total_api_calls += 1
            time.sleep(API_DELAY)
        except Exception as e:
            logger.warning("  [%d/%d] %s: API error - %s", i + 1, len(fix_dates), date_str, e)
            time.sleep(2)
            continue

        if df.empty:
            total_skipped_dates += 1
            continue

        # Process API data: rename columns and normalize symbols
        df = df.rename(columns={"ts_code": "symbol", "trade_date": "date"})
        df["symbol"] = df["symbol"].apply(norm_sym)

        # Build lookup from API data
        db_lookup: dict[str, tuple[float | None, float | None]] = {}
        for _, row in df.iterrows():
            sym = row["symbol"]
            dv_r = row["dv_ratio"] if pd.notna(row["dv_ratio"]) else None
            dv_t = row["dv_ttm"] if pd.notna(row["dv_ttm"]) else None
            if dv_r is not None or dv_t is not None:
                db_lookup[sym] = (dv_r, dv_t)

        if not db_lookup:
            total_skipped_dates += 1
            continue

        # Merge into existing partition
        fixed_count = 0
        for idx in existing.index:
            sym = existing.at[idx, "symbol"]
            if sym not in db_lookup:
                continue
            db_dv_r, db_dv_t = db_lookup[sym]
            changed = False
            if db_dv_r is not None and pd.isna(existing.at[idx, "dv_ratio"]):
                existing.at[idx, "dv_ratio"] = db_dv_r
                changed = True
            if db_dv_t is not None and pd.isna(existing.at[idx, "dv_ttm"]):
                existing.at[idx, "dv_ttm"] = db_dv_t
                changed = True
            if changed:
                fixed_count += 1

        if fixed_count > 0:
            # Write back with normalized date type (fixes schema mismatch!)
            existing["date"] = pd.to_datetime(existing["date"])
            pq.write_table(
                pa.Table.from_pandas(existing, preserve_index=False),
                str(parquet_file),
            )
            total_fixed += fixed_count

        # Progress report
        if (i + 1) % 200 == 0 or i == len(fix_dates) - 1:
            eta_s = (len(fix_dates) - i - 1) * (API_DELAY + 0.05)
            logger.info(
                "  Progress: [%d/%d] %.0f%% | fixed=%d | API=%d | skip=%d | partial=%d | ETA=%ds",
                i + 1, len(fix_dates), (i + 1) / len(fix_dates) * 100,
                total_fixed, total_api_calls, total_skipped_dates,
                total_partial_dates, eta_s,
            )

    logger.info("")
    logger.info("  === Stock Valuation Fix Complete ===")
    logger.info("  Rows fixed: %d", total_fixed)
    logger.info("  API calls: %d", total_api_calls)
    logger.info("  Already-full dates: %d", total_full_dates)
    logger.info("  Skipped (no API data): %d", total_skipped_dates)
    logger.info("  Partially-filled dates processed: %d", total_partial_dates)

    RESULTS["fix_stock_valuation"] = {
        "rows_fixed": total_fixed,
        "api_calls": total_api_calls,
        "dates_total": len(fix_dates),
        "dates_already_full": total_full_dates,
        "dates_skipped_no_api_data": total_skipped_dates,
        "dates_partially_filled": total_partial_dates,
    }


# ══════════════════════════════════════════════════
# 2. FIX FUND_PORTFOLIO weight/shares
# ══════════════════════════════════════════════════

def fix_fund_portfolio():
    """Re-download fund_portfolio from tushare to fill weight (stk_mkv_ratio) and shares (amount).

    Approach: Download by fund code (ts_code=) which returns ALL historical holdings.
    Then merge into existing date partitions.

    Note: The normalizer was already fixed to map stk_mkv_ratio→weight, amount→shares,
    but existing data was downloaded with the OLD mapping (weight/shares = null).
    This script re-downloads and fills those columns.
    """
    logger.info("=" * 60)
    logger.info("PHASE 2: Fund Portfolio weight/shares")
    logger.info("=" * 60)

    fp_dir = DAILY_DIR / "fund_portfolio"
    if not fp_dir.exists():
        logger.warning("  Directory not found, skipping")
        RESULTS["fix_fund_portfolio"] = {"status": "no_dir"}
        return

    pro = _get_pro()

    # Step 1: Get all unique fund codes from existing partitions
    logger.info("  Step 1: Scanning existing partitions for fund codes...")
    fund_codes: set[str] = set()
    for f, df in _read_parts(fp_dir):
        if "fund_code" in df.columns:
            fund_codes.update(df["fund_code"].dropna().unique())
        if "ts_code" in df.columns:
            fund_codes.update(df["ts_code"].dropna().unique())

    fund_codes = {c.replace(".OF", "").replace(".SZ", "").replace(".SH", "") for c in fund_codes}
    fund_codes = {c for c in fund_codes if c.isdigit() and len(c) == 6}
    logger.info("  Found %d unique fund codes", len(fund_codes))

    if not fund_codes:
        # Also try from fund_list
        meta_dir = DAILY_DIR.parent / "meta" / "fund_list"
        if meta_dir.exists():
            for f in meta_dir.rglob("*.parquet"):
                try:
                    df = pq.ParquetFile(f).read().to_pandas()
                    if "fund_code" in df.columns:
                        fund_codes.update(df["fund_code"].dropna().unique())
                    elif "ts_code" in df.columns:
                        fund_codes.update(df["ts_code"].dropna().unique())
                except Exception:
                    continue
        fund_codes = {c.replace(".OF", "") for c in fund_codes}
        fund_codes = {c for c in fund_codes if c.isdigit()}
        logger.info("  After fallback: %d unique fund codes", len(fund_codes))

    if not fund_codes:
        logger.warning("  No fund codes found to process")
        RESULTS["fix_fund_portfolio"] = {"status": "no_codes"}
        return

    # Step 2: Download each fund code
    logger.info("  Step 2: Downloading %d fund codes from tushare...", len(fund_codes))
    fund_codes_sorted = sorted(fund_codes)
    total_rows = 0
    total_api_calls = 0
    api_errors = 0
    batch_log_interval = 50

    # For each fund code, download ALL historical holdings
    all_data: list[pd.DataFrame] = []

    for i, fc in enumerate(fund_codes_sorted):
        ts_symbol = f"{fc}.OF"
        try:
            df = pro.fund_portfolio(ts_code=ts_symbol)
            total_api_calls += 1
            time.sleep(API_DELAY)
        except Exception as e:
            api_errors += 1
            if api_errors > 10:
                logger.warning("  Too many API errors, pausing for 10s...")
                time.sleep(10)
                api_errors = 0
            continue

        if df.empty:
            continue

        # Map columns
        df = df.rename(columns={
            "ts_code": "fund_code",
            "ann_date": "ann_date",  # keep as is
            "end_date": "end_date",  # keep as is
            "stk_mkv_ratio": "weight",
            "amount": "shares",
            "mkv": "market_value",
        })

        # Normalize symbol
        df["symbol"] = df["symbol"].apply(norm_sym)
        df["_source"] = "tushare"

        all_data.append(df)
        total_rows += len(df)

        if (i + 1) % batch_log_interval == 0 or i == len(fund_codes_sorted) - 1:
            eta_s = (len(fund_codes_sorted) - i - 1) * API_DELAY
            logger.info(
                "  Download: [%d/%d] %.0f%% | rows=%d | API=%d | errors=%d | ETA=%ds",
                i + 1, len(fund_codes_sorted), (i + 1) / len(fund_codes_sorted) * 100,
                total_rows, total_api_calls, api_errors, eta_s,
            )

    if not all_data:
        logger.warning("  No data downloaded")
        RESULTS["fix_fund_portfolio"] = {"status": "no_data"}
        return

    # Step 3: Merge into existing partitions
    logger.info("  Step 3: Merging into partitions...")
    combined = pd.concat(all_data, ignore_index=True)
    combined["end_date"] = pd.to_datetime(combined["end_date"])

    files_updated = 0
    rows_updated = 0
    new_files = 0

    # Group by end_date (which maps to the 'date' column in existing data)
    for date_val, group in combined.groupby(combined["end_date"].dt.date):
        date_str = date_val.strftime("%Y-%m-%d")
        out_dir = fp_dir / f"date={date_str}"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / "data.parquet"

        # Prepare the group for write
        group_out = group.rename(columns={"end_date": "date", "ann_date": "announcement_date"}).copy()
        # Keep only schema columns
        schema_cols = ["fund_code", "date", "symbol", "weight", "shares", "market_value", "announcement_date", "_source"]
        for c in schema_cols:
            if c not in group_out.columns:
                group_out[c] = None
        group_out = group_out[[c for c in schema_cols if c in group_out.columns]]
        group_out["date"] = pd.to_datetime(group_out["date"])

        if out_file.exists():
            # Merge: update weight/shares for existing rows, add new rows
            existing = pq.ParquetFile(out_file).read().to_pandas()
            existing["date"] = pd.to_datetime(existing["date"])

            # Merge on (fund_code, date, symbol)
            merged = existing.merge(
                group_out[["fund_code", "date", "symbol", "weight", "shares", "market_value"]],
                on=["fund_code", "date", "symbol"],
                how="left",
                suffixes=("_old", "_new"),
            )

            # Update weight and shares from new data
            weight_updated = 0
            shares_updated = 0
            for _, row in merged.iterrows():
                if pd.notna(row.get("weight_new")) and pd.isna(row.get("weight_old")):
                    merged.at[_, "weight_old"] = row["weight_new"]
                    weight_updated += 1
                if pd.notna(row.get("shares_new")) and pd.isna(row.get("shares_old")):
                    merged.at[_, "shares_old"] = row["shares_new"]
                    shares_updated += 1

            # Merge new rows not in existing
            new_rows = group_out.merge(
                existing[["fund_code", "date", "symbol"]],
                on=["fund_code", "date", "symbol"],
                how="left",
                indicator=True,
            )
            new_rows = new_rows[new_rows["_merge"] == "left_only"].drop(columns=["_merge"])

            # Combine
            merged_out = merged.rename(columns={
                "weight_old": "weight", "shares_old": "shares",
                "market_value_old": "market_value",
            })
            merged_out = merged_out[schema_cols]
            merged_out["date"] = pd.to_datetime(merged_out["date"])

            if not new_rows.empty:
                combined_out = pd.concat([merged_out, new_rows], ignore_index=True)
            else:
                combined_out = merged_out

            # Remove duplicates
            combined_out = combined_out.drop_duplicates(
                subset=["fund_code", "date", "symbol"], keep="last")

            pq.write_table(pa.Table.from_pandas(combined_out, preserve_index=False), str(out_file))
            files_updated += 1
            rows_updated += len(combined_out) - len(existing)
        else:
            pq.write_table(pa.Table.from_pandas(group_out, preserve_index=False), str(out_file))
            new_files += 1
            rows_updated += len(group_out)

        if files_updated % 50 == 0:
            logger.info("  Merge: %d files updated, %d rows added", files_updated, rows_updated)

    logger.info("")
    logger.info("  === Fund Portfolio Fix Complete ===")
    logger.info("  API calls: %d", total_api_calls)
    logger.info("  Files updated: %d", files_updated)
    logger.info("  New files created: %d", new_files)
    logger.info("  Total rows processed: %d (download) / %d (merged)", total_rows, rows_updated)

    RESULTS["fix_fund_portfolio"] = {
        "api_calls": total_api_calls,
        "download_rows": total_rows,
        "files_updated": files_updated,
        "new_files": new_files,
        "rows_merged": rows_updated,
    }


# ══════════════════════════════════════════════════
# 3. FIX INDEX_VALUATION schema mismatch
# ══════════════════════════════════════════════════

def fix_index_valuation():
    """Fix 17 index_valuation partitions with wrong schema.

    Partitions 2026-06-09 to 2026-07-02 have new schema with extra columns
    (total_mv, float_mv, etc.) and are missing dividend_yield/index_code.
    Convert them to the old schema.
    """
    logger.info("=" * 60)
    logger.info("PHASE 3: Index Valuation schema mismatch")
    logger.info("=" * 60)

    iv_dir = DAILY_DIR / "index_valuation"
    if not iv_dir.exists():
        logger.warning("  Directory not found, skipping")
        RESULTS["fix_index_valuation"] = {"status": "no_dir"}
        return

    # Old schema columns (from correct partitions): index_code, date, pe, pb, dividend_yield, _source
    # New schema columns (from wrong partitions): date, total_mv, float_mv, ..., pe, pe_ttm, pb, _source, symbol
    # The new schema has 'symbol' instead of 'index_code', missing dividend_yield

    fixed_count = 0
    for p in sorted(iv_dir.iterdir()):
        if not p.is_dir():
            continue
        f = p / "data.parquet"
        if not f.exists():
            continue

        try:
            df = pq.ParquetFile(f).read().to_pandas()
        except Exception:
            continue

        if df.empty:
            continue

        cols = set(df.columns)

        # Check if this is a wrong-schema partition (has new columns, missing dividend_yield)
        has_new_cols = {"total_mv", "float_mv"}.intersection(cols)
        missing_idx = "index_code" not in cols
        has_symbol = "symbol" in cols and "index_code" not in cols

        if not has_new_cols and not (has_symbol and missing_idx):
            continue  # Already correct schema

        date_label = p.name.replace("date=", "")
        logger.info("  Fixing: %s (schema has extra: %s)", date_label, cols)

        # Convert to old schema
        new_df = pd.DataFrame()

        # index_code: from 'symbol' column (if exists), fall back to partition date
        if "symbol" in df.columns:
            new_df["index_code"] = df["symbol"].apply(norm_sym)
        else:
            new_df["index_code"] = None

        new_df["date"] = pd.to_datetime(df["date"]) if "date" in df.columns else pd.Timestamp(date_label)

        # pe and pb
        new_df["pe"] = df["pe"] if "pe" in df.columns else None
        new_df["pb"] = df["pb"] if "pb" in df.columns else None

        # dividend_yield - not in new schema, set to null (API limitation)
        new_df["dividend_yield"] = None

        # _source
        new_df["_source"] = df.get("_source", "tushare")

        # Ensure correct order
        new_df = new_df[["index_code", "date", "pe", "pb", "dividend_yield", "_source"]]

        # Drop rows with null index_code (can't identify)
        new_df = new_df.dropna(subset=["index_code"])

        # Write back
        pq.write_table(pa.Table.from_pandas(new_df, preserve_index=False), str(f))
        fixed_count += 1
        logger.info("  -> Converted %s: %d rows -> old schema", date_label, len(new_df))

    logger.info("")
    logger.info("  === Index Valuation Fix Complete ===")
    logger.info("  Partitions fixed: %d", fixed_count)
    RESULTS["fix_index_valuation"] = {"partitions_fixed": fixed_count}


# ══════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════

def main():
    logger.info("=" * 70)
    logger.info("DATA UNIFICATION V3 — stock_valuation + fund_portfolio + index_valuation")
    logger.info("=" * 70)

    start_time = time.time()

    # Phase 1
    fix_stock_valuation()

    # Phase 2
    fix_fund_portfolio()

    # Phase 3 (instant, no API calls)
    fix_index_valuation()

    elapsed = time.time() - start_time
    logger.info("")
    logger.info("=" * 70)
    logger.info("ALL PHASES COMPLETE")
    logger.info(f"Total time: {elapsed:.0f}s ({elapsed/60:.1f} min)")

    RESULTS["_meta"] = {
        "elapsed_seconds": elapsed,
        "elapsed_minutes": round(elapsed / 60, 1),
    }

    out_path = PROJECT_ROOT / "data_cache" / "temp" / "unify_v3_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(RESULTS, ensure_ascii=False, indent=2, default=str))
    logger.info("Results: %s", json.dumps(RESULTS, indent=2, default=str))
    logger.info("Saved to %s", out_path)


if __name__ == "__main__":
    # Ensure utf-8 for stdout
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    main()
