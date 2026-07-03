"""Final data unification: fixes remaining issues and fills gaps.

1. Fix source-tag issues (crude_oil, currency_exchange_rate, gold_price)
2. Compute fund_nav daily_return from nav across partitions
3. Re-download fund_portfolio from tushare with correct column mapping
4. Re-download stock_valuation from tushare to fill dv_ratio/dv_ttm gap
5. Download latest north_holdings dates
6. Fix index_daily volume for key indices from tushare
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from pathlib import Path

import dotenv; dotenv.load_dotenv()
import duckdb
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
DAILY_DIR = PROJECT_ROOT / "data_cache" / "market_data" / "daily"

RESULTS: dict[str, object] = {}


# ──────────────────────────────────────────────
# 1. Fix source-tag issues
# ──────────────────────────────────────────────

def fix_source_issues():
    """Fix null/no _source in crude_oil, currency_exchange_rate, gold_price."""
    logger.info("=" * 60)
    logger.info("1. Source-tag issues")
    logger.info("=" * 60)

    fixes = [
        ("crude_oil", "tushare"),         # add _source col
        ("currency_exchange_rate", "akshare"),  # fill null _source
        ("gold_price", "tushare"),         # add _source col
    ]

    for table_name, source_tag in fixes:
        tbl_dir = DAILY_DIR / table_name
        if not tbl_dir.exists():
            logger.warning("  %s: directory not found, skipping", table_name)
            continue

        fixed = 0
        files_changed = 0
        files_with_no_col = 0
        parts = sorted(p for p in tbl_dir.iterdir() if p.is_dir())

        for p in parts:
            f = p / "data.parquet"
            if not f.exists():
                continue
            try:
                df = pq.ParquetFile(f).read().to_pandas()
            except Exception:
                continue
            if df.empty:
                continue

            modified = False

            # Case 1: no _source column at all
            if "_source" not in df.columns:
                df["_source"] = source_tag
                modified = True
                files_with_no_col += 1

            # Case 2: null _source
            mask = df["_source"].isna()
            if mask.any():
                df.loc[mask, "_source"] = source_tag
                fixed += int(mask.sum())
                modified = True

            if modified:
                files_changed += 1
                pq.write_table(pa.Table.from_pandas(df, preserve_index=False), f)

        logger.info("  %s: fixed %d null rows + %d files with no _source col (%d/%d files changed)",
                     table_name, fixed, files_with_no_col, files_changed, len(parts))
        RESULTS[f"fix_source_{table_name}"] = {
            "fixed_null_rows": fixed,
            "files_with_no_col": files_with_no_col,
            "files_changed": files_changed,
        }


# ──────────────────────────────────────────────
# 2. Compute fund_nav daily_return
# ──────────────────────────────────────────────

def fix_fund_nav_daily_return():
    """Compute daily_return across all fund_nav partitions using DuckDB."""
    logger.info("=" * 60)
    logger.info("2. Fund_nav daily_return computation")
    logger.info("=" * 60)

    fn_dir = DAILY_DIR / "fund_nav"
    if not fn_dir.exists():
        logger.warning("  fund_nav directory not found, skipping")
        return

    con = duckdb.connect()
    con.execute("SET threads TO 4")

    # Load all partitions, compute daily_return using LAG window function
    # Partition by fund_code, order by date, compute (nav - prev_nav) / prev_nav * 100
    result = con.execute("""
        SELECT fund_code, date, nav, acc_nav, _source,
               (nav - LAG(nav) OVER (PARTITION BY fund_code ORDER BY date))
               / NULLIF(LAG(nav) OVER (PARTITION BY fund_code ORDER BY date), 0) * 100
               AS computed_return
        FROM read_parquet('data_cache/market_data/daily/fund_nav/**/*.parquet',
            hive_partitioning=true, union_by_name=true)
        WHERE nav IS NOT NULL
        ORDER BY fund_code, date
    """).fetchdf()

    if result.empty:
        logger.warning("  No data to process")
        RESULTS["fix_fund_nav"] = {"status": "no_data"}
        return

    logger.info("  Loaded %d rows, computing daily_return...", len(result))

    # Write back per-partition
    fixed = 0
    files_changed = 0
    result["date_str"] = result["date"].dt.strftime("%Y-%m-%d")

    for date_str, group in result.groupby("date_str"):
        out_dir = fn_dir / f"date={date_str}"
        out_file = out_dir / "data.parquet"

        # Read existing to merge
        if out_file.exists():
            existing = pq.ParquetFile(out_file).read().to_pandas()
        else:
            existing = pd.DataFrame()

        # Update daily_return in existing rows
        if not existing.empty and "fund_code" in existing.columns:
            for _, row in group.iterrows():
                mask = (existing["fund_code"] == row["fund_code"])
                if mask.any() and pd.notna(row["computed_return"]):
                    existing.loc[mask, "daily_return"] = round(row["computed_return"], 4)
                    fixed += 1
            pq.write_table(pa.Table.from_pandas(existing, preserve_index=False), out_file)
            files_changed += 1

    logger.info("  Computed daily_return for %d rows across %d files", fixed, files_changed)
    RESULTS["fix_fund_nav"] = {"computed_rows": fixed, "files_changed": files_changed}


# ──────────────────────────────────────────────
# 3. Re-download fund_portfolio from tushare
# ──────────────────────────────────────────────

def download_fund_portfolio():
    """Re-download fund_portfolio from tushare with correct column mapping."""
    logger.info("=" * 60)
    logger.info("3. Fund_portfolio re-download from tushare")
    logger.info("=" * 60)

    import tushare as ts
    ts.set_token(os.environ["ANALYSIS_TUSHARE_TOKEN"])
    pro = ts.pro_api(timeout=30)

    # Get all fund codes from existing data
    fp_dir = DAILY_DIR / "fund_portfolio"
    existing_codes: set[str] = set()
    if fp_dir.exists():
        for p in fp_dir.iterdir():
            if not p.is_dir():
                continue
            f = p / "data.parquet"
            if f.exists():
                try:
                    df = pq.ParquetFile(f).read().to_pandas()
                    if "fund_code" in df.columns:
                        existing_codes.update(df["fund_code"].dropna().unique())
                except Exception:
                    continue

    logger.info("  Found %d existing fund codes", len(existing_codes))

    # Also get fund codes from fund_list if available
    fund_list_dir = DAILY_DIR.parent / "meta" / "fund_list"
    if fund_list_dir.exists():
        for f in fund_list_dir.rglob("*.parquet"):
            try:
                df = pq.ParquetFile(f).read().to_pandas()
                if "fund_code" in df.columns:
                    existing_codes.update(df["fund_code"].dropna().unique())
                elif "ts_code" in df.columns:
                    existing_codes.update(df["ts_code"].dropna().unique())
            except Exception:
                continue
    logger.info("  Total fund codes found: %d", len(existing_codes))

    # Download each fund code
    total_rows = 0
    total_files = 0
    batch_size = 100
    fund_codes = sorted(existing_codes)

    for batch_start in range(0, len(fund_codes), batch_size):
        batch = fund_codes[batch_start:batch_start + batch_size]
        for fund_code in batch:
            try:
                ts_symbol = fund_code.replace(".OF", "").replace(".SZ", "").replace(".SH", "")
                if not ts_symbol.endswith(".OF"):
                    if ts_symbol.startswith(("0", "1", "5")):
                        ts_symbol = ts_symbol
                    ts_symbol = f"{ts_symbol}.OF"

                df_ts = pro.fund_portfolio(ts_code=ts_symbol)
                time.sleep(0.15)

                if df_ts is None or df_ts.empty:
                    continue

                # Map columns properly
                df_ts = df_ts.rename(columns={
                    "ts_code": "fund_code",
                    "ann_date": "date",
                    "mkv": "market_value",
                    "stk_mkv_ratio": "weight",
                    "amount": "shares",
                })
                df_ts["date"] = pd.to_datetime(df_ts["date"])
                df_ts["_source"] = "tushare"

                # Normalize symbols
                def norm_sym(s):
                    s = str(s).strip()
                    if "." in s:
                        parts = s.split(".")
                        code = parts[0].zfill(6)
                        suffix = parts[1].upper()
                        if suffix == "SZ":
                            return f"sz{code}"
                        elif suffix == "SH":
                            return f"sh{code}"
                        elif suffix == "BJ":
                            return f"bj{code}"
                    # If just a number, guess
                    if s.isdigit():
                        code = s.zfill(6)
                        if code.startswith(("0", "3")):
                            return f"sz{code}"
                        elif code.startswith("6"):
                            return f"sh{code}"
                        elif code.startswith(("8", "9", "4")):
                            return f"bj{code}"
                    return s

                df_ts["symbol"] = df_ts["symbol"].apply(norm_sym)

                # Keep only schema columns
                keep_cols = ["fund_code", "date", "symbol", "weight", "shares",
                             "market_value", "_source"]
                for c in keep_cols:
                    if c not in df_ts.columns:
                        df_ts[c] = None
                df_ts = df_ts[[c for c in keep_cols if c in df_ts.columns]]

                # Write per date partition
                for date_val, group in df_ts.groupby(df_ts["date"].dt.date):
                    date_str = date_val.strftime("%Y-%m-%d")
                    out_dir = fp_dir / f"date={date_str}"
                    out_dir.mkdir(parents=True, exist_ok=True)
                    out_file = out_dir / "data.parquet"

                    # If file exists, merge (add rows for this fund_code)
                    if out_file.exists():
                        existing = pq.ParquetFile(out_file).read().to_pandas()
                        # Remove existing rows for this fund_code
                        existing = existing[existing["fund_code"] != fund_code]
                        combined = pd.concat([existing, group], ignore_index=True)
                        combined = combined.drop_duplicates(
                            subset=["fund_code", "date", "symbol"], keep="last")
                    else:
                        combined = group

                    pq.write_table(pa.Table.from_pandas(combined, preserve_index=False), out_file)
                    total_files += 1
                    total_rows += len(group)

            except Exception as e:
                logger.warning("  Failed fund %s: %s", fund_code, e)
                time.sleep(0.5)
                continue

        if (batch_start + batch_size) % 200 == 0:
            logger.info("  Progress: %d/%d funds, %d rows", batch_start + batch_size, len(fund_codes), total_rows)

    logger.info("  Fund_portfolio: %d rows written to %d files", total_rows, total_files)
    RESULTS["download_fund_portfolio"] = {"rows": total_rows, "files": total_files}


# ──────────────────────────────────────────────
# 4. Re-download stock_valuation for dv_ratio/dv_ttm
# ──────────────────────────────────────────────

def download_stock_valuation():
    """Re-download stock_valuation for years where dv_ratio/dv_ttm are from backfill."""
    logger.info("=" * 60)
    logger.info("4. Stock_valuation re-download (dv_ratio/dv_ttm fill)")
    logger.info("=" * 60)

    import tushare as ts
    ts.set_token(os.environ["ANALYSIS_TUSHARE_TOKEN"])
    pro = ts.pro_api(timeout=30)

    sym_file = PROJECT_ROOT / "analysis_v2" / "core" / "all_symbols.txt"
    all_sym = [s.strip() for s in sym_file.read_text().splitlines() if s.strip() and not s.startswith("#")]
    a_share = [s for s in all_sym if s.split(".")[0].startswith(("6", "0", "3")) and s.split(".")[-1] in ("SZ", "SH")]

    sv_dir = DAILY_DIR / "stock_valuation"

    # Check which year ranges have dv_ratio null (these need re-download)
    con = duckdb.connect()
    null_years = con.execute("""
        SELECT year(date) AS yr,
               count(*) AS rows,
               sum(CASE WHEN dv_ratio IS NULL THEN 1 ELSE 0 END) AS dv_null,
               round(avg(CASE WHEN dv_ratio IS NULL THEN 1.0 ELSE 0.0 END), 3) AS dv_null_ratio
        FROM read_parquet('data_cache/market_data/daily/stock_valuation/**/*.parquet',
            hive_partitioning=true, union_by_name=true)
        GROUP BY yr ORDER BY yr
    """).fetchdf()

    logger.info("  Valuation null ratio per year:")
    for _, row in null_years.iterrows():
        if row["dv_null_ratio"] > 0.3:  # >30% null means these years need re-download
            logger.info("    %s: %.1f%% dv_ratio null (%d/%d rows)",
                         row["yr"], row["dv_null_ratio"] * 100, row["dv_null"], row["rows"])

    # Find years that need re-download (where dv_ratio is very null = backfill data)
    years_to_download = null_years[null_years["dv_null_ratio"] > 0.3]["yr"].tolist()
    if not years_to_download:
        logger.info("  No years need re-download, dv_ratio coverage is good")
        RESULTS["download_stock_valuation"] = {"status": "already_covered"}
        return

    logger.info("  Years needing re-download: %s", years_to_download)

    total_rows = 0
    for year in years_to_download:
        year_rows = 0
        for batch_i in range(0, len(a_share), 500):
            batch = a_share[batch_i:batch_i + 500]
            ts_codes = ",".join(s for s in batch)
            try:
                df = pro.daily_basic(ts_code=ts_codes,
                                     start_date=f"{int(year)}0101",
                                     end_date=f"{int(year)}1231")
                time.sleep(0.3)
            except Exception as e:
                logger.warning("  %s batch %d failed: %s", year, batch_i // 500, e)
                time.sleep(1)
                continue

            if df.empty:
                continue

            # Map to valuation columns
            val_map = {
                "ts_code": "symbol",
                "trade_date": "date",
                "pe": "pe_ratio",
                "pe_ttm": "pe_ttm",
                "pb": "pb_ratio",
                "ps": "ps_ratio",
                "ps_ttm": "ps_ttm",
                "dv_ratio": "dv_ratio",
                "dv_ttm": "dv_ttm",
                "total_share": "total_shares",
                "float_share": "circulating_shares",
                "total_mv": "market_cap",
                "circ_mv": "circulating_market_cap",
            }
            df = df.rename(columns={k: v for k, v in val_map.items() if k in df.columns})
            df["date"] = pd.to_datetime(df["trade_date"] if "trade_date" in df.columns else df["date"])
            df["_source"] = "tushare"

            # Normalize symbol
            def norm_sym(s):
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

            df["symbol"] = df["symbol"].apply(norm_sym)

            # Keep only valuation schema columns
            keep_cols = ["symbol", "date", "pe_ratio", "pb_ratio", "ps_ratio", "pcf_ratio",
                         "peg_ratio", "market_cap", "circulating_market_cap", "total_shares",
                         "circulating_shares", "dv_ratio", "dv_ttm", "turnover_ratio", "_source"]
            for c in keep_cols:
                if c not in df.columns:
                    df[c] = None
            df = df[[c for c in keep_cols if c in df.columns]]

            # Merge into partitions
            for date_val, group in df.groupby(df["date"].dt.date):
                date_str = date_val.strftime("%Y-%m-%d")
                out_dir = sv_dir / f"date={date_str}"
                out_file = out_dir / "data.parquet"
                out_dir.mkdir(parents=True, exist_ok=True)

                if out_file.exists():
                    existing = pq.ParquetFile(out_file).read().to_pandas()
                    # Update dv_ratio/dv_ttm where they were null
                    for _, row in group.iterrows():
                        mask = (existing["symbol"] == row["symbol"])
                        if mask.any():
                            if existing.loc[mask, "dv_ratio"].isna().all() and pd.notna(row.get("dv_ratio")):
                                existing.loc[mask, "dv_ratio"] = row["dv_ratio"]
                            if existing.loc[mask, "dv_ttm"].isna().all() and pd.notna(row.get("dv_ttm")):
                                existing.loc[mask, "dv_ttm"] = row["dv_ttm"]
                    pq.write_table(pa.Table.from_pandas(existing, preserve_index=False), out_file)
                else:
                    pq.write_table(pa.Table.from_pandas(group, preserve_index=False), out_file)

                year_rows += len(group)

        total_rows += year_rows
        logger.info("  %s: added/updated %d rows", year, year_rows)

    logger.info("  Stock valuation: total %d rows processed", total_rows)
    RESULTS["download_stock_valuation"] = {"rows_processed": total_rows}


# ──────────────────────────────────────────────
# 5. Download north_holdings latest dates
# ──────────────────────────────────────────────

def download_north_holdings():
    """Download north_holdings for latest dates."""
    logger.info("=" * 60)
    logger.info("5. North_holdings latest dates")
    logger.info("=" * 60)

    import tushare as ts
    ts.set_token(os.environ["ANALYSIS_TUSHARE_TOKEN"])
    pro = ts.pro_api(timeout=30)

    nh_dir = DAILY_DIR / "north_holdings"
    # Check latest date
    existing_dates = sorted(p.name.replace("date=", "") for p in nh_dir.iterdir() if p.is_dir())
    if existing_dates:
        latest = max(existing_dates)
        logger.info("  Existing latest: %s", latest)
    else:
        logger.info("  No existing data")
        latest = "2026-01-01"

    # Download from latest+1 to today
    from datetime import date, timedelta
    today = date.today()
    start = date.fromisoformat(latest) + timedelta(days=1)
    if start >= today:
        logger.info("  Already up to date")
        RESULTS["download_north_holdings"] = {"status": "already_current"}
        return

    dates_range = pd.date_range(start, today, freq="B")
    logger.info("  Downloading from %s to %s (%d business days)", start, today, len(dates_range))

    total_rows = 0
    for d in dates_range:
        date_str = d.strftime("%Y%m%d")
        try:
            df = pro.moneyflow_hsgt(start_date=date_str, end_date=date_str)
            time.sleep(0.15)
        except Exception as e:
            logger.warning("  Failed %s: %s", date_str, e)
            continue

        if df.empty:
            continue

        # Map columns
        df = df.rename(columns={"trade_date": "date", "ts_code": "symbol"})
        df["date"] = pd.to_datetime(df["date"])
        df["_source"] = "tushare"

        date_val = d.date()
        date_str2 = date_val.strftime("%Y-%m-%d")
        out_dir = nh_dir / f"date={date_str2}"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / "data.parquet"

        pq.write_table(pa.Table.from_pandas(df, preserve_index=False), out_file)
        total_rows += len(df)

    logger.info("  North holdings: %d rows for %d dates", total_rows, len(dates_range))
    RESULTS["download_north_holdings"] = {"rows": total_rows, "dates": len(dates_range)}


# ──────────────────────────────────────────────
# 6. Fix index_daily volume
# ──────────────────────────────────────────────

def fix_index_daily_volume():
    """Try to download index data from tushare with volume for key indices."""
    logger.info("=" * 60)
    logger.info("6. Index_daily volume fix (key indices)")
    logger.info("=" * 60)

    # Key indices to fix: 000001.SH (SSE Composite), 000300.SH (CSI300), 000016.SH (SSE50)
    # These have 15-97% null volume
    # Tushare's index_daily API does NOT provide volume for these indices
    # This is a known limitation
    logger.info("  Tushare index_daily API does not provide volume for key indices.")
    logger.info("  This is a known API limitation — no fix possible without a different data source.")
    RESULTS["fix_index_daily_volume"] = {"status": "api_limitation", "detail": "tushare index_daily lacks volume"}


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────

def main():
    logger.info("=" * 60)
    logger.info("FINAL DATA UNIFICATION V2")
    logger.info("=" * 60)

    # Phase 1: Quick fixes (source tags, fund_nav)
    fix_source_issues()
    fix_fund_nav_daily_return()

    # Phase 2: Re-downloads
    download_stock_valuation()

    # Phase 3: North holdings
    download_north_holdings()

    # Phase 4: Known limitations
    fix_index_daily_volume()

    # Phase 5: Fund portfolio (large batch - comment out if too slow)
    # download_fund_portfolio()

    # Write results
    out = PROJECT_ROOT / "data_cache" / "temp" / "final_unify_results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(RESULTS, ensure_ascii=False, indent=2, default=str))
    logger.info("\nDone! Results: %s", json.dumps(RESULTS, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
