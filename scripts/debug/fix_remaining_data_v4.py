"""Unified fix script v4: stock_valuation dv_ratio, fund_portfolio weight/shares, index_valuation schema.

KEY FIX (vs v3): 
  - stock_valuation symbols use '002055.SZ' format (ts_code with dot), NOT sz002055
  - fund_portfolio symbols use '000002.sz' format (lowercase suffix)
  - Removed norm_sym() from stock_valuation (was converting to sz002055: no match!)
  - Lowercase suffix for fund_portfolio
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from pathlib import Path

import dotenv

dotenv.load_dotenv()

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(os.getcwd())
DAILY_DIR = PROJECT_ROOT / "data_cache" / "market_data" / "daily"
RESULTS: dict[str, object] = {}
API_DELAY = 0.35
TUSHARE_TOKEN = os.environ.get("ANALYSIS_TUSHARE_TOKEN", "")


def _get_pro():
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
            df = pq.ParquetFile(f).read().to_pandas()
            if not df.empty:
                yield f, df
        except Exception as e:
            logger.warning("    Skip %s: %s", f, e)


def norm_fund_symbol(s: str) -> str:
    """Normalize fund portfolio symbol: 002371.SZ -> 002371.sz"""
    s = str(s).strip()
    if "." in s:
        code, suffix = s.rsplit(".", 1)
        return f"{code.zfill(6)}.{suffix.lower()}"
    if s.isdigit():
        return s.zfill(6)
    return s


# ══════════════════════════════════════════════════
# 1. FIX STOCK_VALUATION dv_ratio/dv_ttm
# ══════════════════════════════════════════════════

def fix_stock_valuation():
    """Fill dv_ratio/dv_ttm for stock_valuation from daily_basic API.

    Existing symbols: '002055.SZ' (ts_code format)
    API symbols (after rename): '002055.SZ' (same format)
    NO normalization needed!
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

    # Filter to dates >= 2018-01-01
    fix_dates = []
    for p in parts:
        d = p.name.replace("date=", "")
        if d >= "2018-01-01":
            fix_dates.append(d)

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

        # KEY FIX: Keep symbols in ts_code format (002055.SZ), NO normalization!
        # This matches the existing data format exactly.
        df = df.rename(columns={"ts_code": "symbol", "trade_date": "date"})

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
                existing.at[idx, "dv_ratio"] = float(db_dv_r)
                changed = True
            if db_dv_t is not None and pd.isna(existing.at[idx, "dv_ttm"]):
                existing.at[idx, "dv_ttm"] = float(db_dv_t)
                changed = True
            if changed:
                fixed_count += 1

        if fixed_count > 0:
            existing["date"] = pd.to_datetime(existing["date"])
            pq.write_table(
                pa.Table.from_pandas(existing, preserve_index=False),
                str(parquet_file),
            )
            total_fixed += fixed_count

        if (i + 1) % 200 == 0 or i == len(fix_dates) - 1:
            eta_s = (len(fix_dates) - i - 1) * (API_DELAY + 0.05)
            logger.info(
                "  [%d/%d] %.0f%% | fixed=%d | API=%d | skip=%d | partial=%d | already_full=%d | ETA=%ds",
                i + 1, len(fix_dates), (i + 1) / len(fix_dates) * 100,
                total_fixed, total_api_calls, total_skipped_dates,
                total_partial_dates, total_full_dates, eta_s,
            )

    logger.info("")
    logger.info("  === Stock Valuation Fix Complete ===")
    logger.info("  Rows fixed: %d / API calls: %d", total_fixed, total_api_calls)
    logger.info("  Already-full: %d / Skip: %d / Partial: %d", total_full_dates, total_skipped_dates, total_partial_dates)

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
    """Re-download fund_portfolio from tushare to fill weight/shares.

    Existing symbols: '000002.sz' (lowercase suffix)
    API symbols: '002371.SZ' (uppercase suffix)
    Need to lowercase suffix for matching.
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

    # Get all unique fund codes
    logger.info("  Step 1: Scanning existing partitions for fund codes...")
    fund_codes: set[str] = set()
    for f, df in _read_parts(fp_dir):
        for col in ("fund_code", "ts_code"):
            if col in df.columns:
                vals = df[col].dropna().unique()
                fund_codes.update(v.replace(".OF", "") for v in vals)
    fund_codes = {c for c in fund_codes if c.isdigit() and len(c) == 6}
    logger.info("  Found %d unique fund codes", len(fund_codes))

    if not fund_codes:
        logger.warning("  No fund codes found")
        RESULTS["fix_fund_portfolio"] = {"status": "no_codes"}
        return

    # Download each fund code
    logger.info("  Step 2: Downloading %d fund codes from tushare...", len(fund_codes))
    fund_sorted = sorted(fund_codes)
    total_rows = 0
    total_api = 0
    api_errors = 0
    all_data: list[pd.DataFrame] = []

    for i, fc in enumerate(fund_sorted):
        try:
            df = pro.fund_portfolio(ts_code=f"{fc}.OF")
            total_api += 1
            time.sleep(API_DELAY)
        except Exception as e:
            api_errors += 1
            if api_errors > 10:
                time.sleep(10)
                api_errors = 0
            continue

        if df.empty:
            continue

        # Map columns
        df = df.rename(columns={
            "ts_code": "fund_code",
            "end_date": "date",
            "stk_mkv_ratio": "weight",
            "amount": "shares",
            "mkv": "market_value",
        })

        # KEY FIX: lowercase suffix: 002371.SZ -> 002371.sz
        df["symbol"] = df["symbol"].apply(norm_fund_symbol)
        df["_source"] = "tushare"

        all_data.append(df)
        total_rows += len(df)

        if (i + 1) % 100 == 0 or i == len(fund_sorted) - 1:
            eta_s = (len(fund_sorted) - i - 1) * API_DELAY
            logger.info(
                "  [%d/%d] %.0f%% | rows=%d | API=%d | err=%d | ETA=%ds",
                i + 1, len(fund_sorted), (i + 1) / len(fund_sorted) * 100,
                total_rows, total_api, api_errors, eta_s,
            )

    if not all_data:
        logger.warning("  No data downloaded")
        RESULTS["fix_fund_portfolio"] = {"status": "no_data"}
        return

    # Merge into partitions
    logger.info("  Step 3: Merging %d total rows into partitions...", total_rows)
    combined = pd.concat(all_data, ignore_index=True)
    combined["date"] = pd.to_datetime(combined["date"])

    files_updated = 0
    files_created = 0
    rows_filled = 0

    schema_cols = ["fund_code", "date", "symbol", "weight", "shares", "market_value", "announcement_date", "_source"]

    for date_val, group in combined.groupby(combined["date"].dt.date):
        date_str = date_val.strftime("%Y-%m-%d")
        out_dir = fp_dir / f"date={date_str}"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / "data.parquet"

        # Prepare group
        g = group.copy()
        g.rename(columns={"ann_date": "announcement_date"}, inplace=True, errors="ignore")
        for c in schema_cols:
            if c not in g.columns:
                g[c] = None

        # Handle announcement_date
        if "ann_date" in group.columns:
            g["announcement_date"] = g["ann_date"]
            g.drop(columns=["ann_date"], inplace=True, errors="ignore")

        g["date"] = pd.to_datetime(g["date"])
        g = g[[c for c in schema_cols if c in g.columns]]

        if out_file.exists():
            existing = pq.ParquetFile(out_file).read().to_pandas()
            existing["date"] = pd.to_datetime(existing["date"])

            # For each new row, check if already exists; if so, update weight/shares
            new = g.copy()
            for _, row in g.iterrows():
                mask = (
                    (existing["fund_code"] == row["fund_code"])
                    & (existing["date"] == row["date"])
                    & (existing["symbol"] == row["symbol"])
                )
                if mask.any():
                    # Update weight/shares if currently null
                    if "weight" in existing.columns and pd.isna(existing.loc[mask, "weight"].iloc[0]) and pd.notna(row["weight"]):
                        existing.loc[mask, "weight"] = row["weight"]
                        rows_filled += 1
                    if "shares" in existing.columns and pd.isna(existing.loc[mask, "shares"].iloc[0]) and pd.notna(row["shares"]):
                        existing.loc[mask, "shares"] = row["shares"]
                        rows_filled += 1
                    # Remove from new set
                    new = new[~((new["fund_code"] == row["fund_code"]) & (new["date"] == row["date"]) & (new["symbol"] == row["symbol"]))]

            # Add truly new rows
            if not new.empty:
                combined_out = pd.concat([existing, new], ignore_index=True)
            else:
                combined_out = existing

            combined_out = combined_out.drop_duplicates(
                subset=["fund_code", "date", "symbol"], keep="last")
            pq.write_table(pa.Table.from_pandas(combined_out, preserve_index=False), str(out_file))
            files_updated += 1
        else:
            pq.write_table(pa.Table.from_pandas(g, preserve_index=False), str(out_file))
            files_created += 1
            rows_filled += len(g)

        if (files_updated + files_created) % 50 == 0:
            logger.info("  Merge: +%d files, %d rows filled", files_updated + files_created, rows_filled)

    logger.info("")
    logger.info("  === Fund Portfolio Fix Complete ===")
    logger.info("  API: %d / Download rows: %d / Files: +%d new, %d updated / Rows filled: %d",
                 total_api, total_rows, files_created, files_updated, rows_filled)

    RESULTS["fix_fund_portfolio"] = {
        "api_calls": total_api,
        "download_rows": total_rows,
        "files_updated": files_updated,
        "files_created": files_created,
        "rows_filled": rows_filled,
    }


# ══════════════════════════════════════════════════
# 3. FIX INDEX_VALUATION schema mismatch
# ══════════════════════════════════════════════════

def fix_index_valuation():
    """Fix 17 partitions (2026-06-09+) with wrong schema (missing dividend_yield, extra cols)."""
    logger.info("=" * 60)
    logger.info("PHASE 3: Index Valuation schema mismatch")
    logger.info("=" * 60)

    iv_dir = DAILY_DIR / "index_valuation"
    if not iv_dir.exists():
        logger.warning("  Directory not found")
        RESULTS["fix_index_valuation"] = {"status": "no_dir"}
        return

    correct_cols = ["index_code", "date", "pe", "pb", "dividend_yield", "_source"]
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
        is_bad = {"total_mv", "float_mv"}.intersection(cols) or ("index_code" not in cols and "symbol" in cols)
        if not is_bad:
            continue

        date_label = p.name.replace("date=", "")
        logger.info("  Fixing: %s", date_label)

        new_df = pd.DataFrame()
        new_df["index_code"] = df.get("symbol", df.get("index_code", None))
        new_df["date"] = pd.to_datetime(df["date"]) if "date" in df.columns else pd.Timestamp(date_label)
        new_df["pe"] = df.get("pe", None)
        new_df["pb"] = df.get("pb", None)
        new_df["dividend_yield"] = None
        new_df["_source"] = df.get("_source", "tushare")

        # Normalize index_code: '000001.SH' -> 'sh000001'
        def norm_idx(s: str) -> str:
            s = str(s).strip()
            if "." in s:
                code, suffix = s.split(".", 1)
                return f"{suffix.lower()}{code.zfill(6)}"
            return s

        new_df["index_code"] = new_df["index_code"].apply(norm_idx)
        new_df = new_df[correct_cols].dropna(subset=["index_code"])

        pq.write_table(pa.Table.from_pandas(new_df, preserve_index=False), str(f))
        fixed_count += 1
        logger.info("  -> %d rows -> old schema", len(new_df))

    logger.info("  Fixed %d partitions", fixed_count)
    RESULTS["fix_index_valuation"] = {"partitions_fixed": fixed_count}


# ══════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════

def main():
    logger.info("=" * 70)
    logger.info("DATA UNIFICATION V4 — stock_valuation + fund_portfolio + index_valuation")
    logger.info("=" * 70)

    start = time.time()

    # Phase 1: stock_valuation dv_ratio (~10 min)
    fix_stock_valuation()

    # Phase 2: fund_portfolio weight/shares (~5.5 min)
    fix_fund_portfolio()

    # Phase 3: index_valuation schema (instant)
    fix_index_valuation()

    elapsed = time.time() - start
    logger.info("")
    logger.info("=" * 70)
    logger.info(f"ALL DONE in {elapsed:.0f}s ({elapsed/60:.1f} min)")

    RESULTS["_meta"] = {"elapsed_s": round(elapsed), "elapsed_min": round(elapsed / 60, 1)}

    out_path = PROJECT_ROOT / "data_cache" / "temp" / "unify_v4_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(RESULTS, ensure_ascii=False, indent=2, default=str))
    logger.info("Results: %s", json.dumps(RESULTS, indent=2, default=str))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    main()
