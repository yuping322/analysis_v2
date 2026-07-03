"""Fix fund_portfolio weight/shares: re-download from tushare by fund code.

BUGFIX (from v4): fund codes use '159707.SZ' format, not '000001.OF'.
Also includes dollar_cost_average fund codes (no data - skip silently).
The tushare API accepts both .OF and .SZ/.SH suffixes.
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
API_DELAY = 0.35
TUSHARE_TOKEN = os.environ.get("ANALYSIS_TUSHARE_TOKEN", "")
RESULTS: dict[str, object] = {}


def _get_pro():
    import tushare as ts
    ts.set_token(TUSHARE_TOKEN)
    return ts.pro_api(timeout=30)


def norm_fund_symbol(s: str) -> str:
    """Normalize fund portfolio symbol: 002371.SZ -> 002371.sz"""
    s = str(s).strip()
    if "." in s:
        code, suffix = s.rsplit(".", 1)
        return f"{code.zfill(6)}.{suffix.lower()}"
    return s


def main():
    logger.info("=" * 60)
    logger.info("FUND PORTFOLIO Fix v2")
    logger.info("=" * 60)

    fp_dir = DAILY_DIR / "fund_portfolio"
    if not fp_dir.exists():
        logger.warning("  Directory not found")
        return

    pro = _get_pro()

    # Step 1: Get all unique fund codes (keep original format)
    logger.info("Step 1: Scanning existing partitions for fund codes...")
    fund_codes: set[str] = set()
    for p in sorted(fp_dir.iterdir()):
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
        for col in ("fund_code", "ts_code"):
            if col in df.columns:
                fund_codes.update(str(c) for c in df[col].dropna().unique())

    fund_codes = sorted(fund_codes)
    logger.info("  Found %d unique fund codes", len(fund_codes))
    logger.info("  Sample: %s", fund_codes[:5])

    if not fund_codes:
        logger.warning("  No fund codes found")
        return

    # Step 2: Download each fund code
    logger.info("Step 2: Downloading %d fund codes from tushare...", len(fund_codes))
    total_rows = 0
    total_api = 0
    api_errors = 0
    empty_codes = 0
    all_data: list[pd.DataFrame] = []

    for i, fc in enumerate(fund_codes):
        try:
            df = pro.fund_portfolio(ts_code=fc)
            total_api += 1
            time.sleep(API_DELAY)
        except Exception as e:
            api_errors += 1
            if api_errors > 10:
                logger.warning("  Pausing 10s after %d errors...", api_errors)
                time.sleep(10)
                api_errors = 0
            continue

        if df.empty:
            empty_codes += 1
            continue

        # Map columns: stk_mkv_ratio -> weight, amount -> shares, mkv -> market_value
        df = df.rename(columns={
            "ts_code": "fund_code",
            "end_date": "date",
            "ann_date": "announcement_date",
            "stk_mkv_ratio": "weight",
            "amount": "shares",
            "mkv": "market_value",
        })
        # Lowercase symbol suffix: 002371.SZ -> 002371.sz (match existing)
        df["symbol"] = df["symbol"].apply(norm_fund_symbol)
        df["_source"] = "tushare"

        all_data.append(df)
        total_rows += len(df)

        if (i + 1) % 100 == 0 or i == len(fund_codes) - 1:
            eta_s = (len(fund_codes) - i - 1) * API_DELAY
            logger.info(
                "  [%d/%d] %.0f%% | rows=%d | API=%d | empty=%d | errors=%d | ETA=%ds",
                i + 1, len(fund_codes), (i + 1) / len(fund_codes) * 100,
                total_rows, total_api, empty_codes, api_errors, eta_s,
            )

    logger.info("Step 3: Merging %d total rows into partitions...", total_rows)

    if not all_data:
        logger.warning("  No data downloaded")
        RESULTS["fix_fund_portfolio"] = {"status": "no_data"}
        return

    combined = pd.concat(all_data, ignore_index=True)
    combined["date"] = pd.to_datetime(combined["date"])

    files_updated = 0
    files_created = 0
    rows_filled = 0

    schema_cols = ["fund_code", "date", "symbol", "weight", "shares", "market_value",
                   "announcement_date", "_source"]

    for date_val, group in combined.groupby(combined["date"].dt.date):
        date_str = date_val.strftime("%Y-%m-%d")
        out_dir = fp_dir / f"date={date_str}"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / "data.parquet"

        g = group.copy()
        for c in schema_cols:
            if c not in g.columns:
                g[c] = None
        g["date"] = pd.to_datetime(g["date"])
        g = g[[c for c in schema_cols if c in g.columns]]
        g = g.drop_duplicates(subset=["fund_code", "date", "symbol"], keep="last")

        if out_file.exists():
            existing = pq.ParquetFile(out_file).read().to_pandas()
            existing["date"] = pd.to_datetime(existing["date"])

            # Update weight/shares in existing rows
            for _, row in g.iterrows():
                mask = (
                    (existing["fund_code"] == row["fund_code"])
                    & (existing["date"] == row["date"])
                    & (existing["symbol"] == row["symbol"])
                )
                if mask.any():
                    if pd.isna(existing.loc[mask, "weight"].iloc[0]) and pd.notna(row["weight"]):
                        existing.loc[mask, "weight"] = row["weight"]
                        rows_filled += 1
                    if pd.isna(existing.loc[mask, "shares"].iloc[0]) and pd.notna(row["shares"]):
                        existing.loc[mask, "shares"] = row["shares"]
                        rows_filled += 1

            # Add new rows (not in existing)
            keys_existing = set(zip(existing["fund_code"], existing["date"].dt.date, existing["symbol"]))
            new_rows = g[~g.apply(lambda r: (r["fund_code"], r["date"].date(), r["symbol"]) in keys_existing, axis=1)]

            if not new_rows.empty:
                combined_out = pd.concat([existing, new_rows], ignore_index=True)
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
            logger.info("  Merge: %d files (+%d new), %d rows filled",
                         files_updated + files_created, files_created, rows_filled)

    logger.info("")
    logger.info("  === Fund Portfolio Fix Complete ===")
    logger.info("  API calls: %d", total_api)
    logger.info("  Download rows: %d", total_rows)
    logger.info("  Files updated: %d / New: %d", files_updated, files_created)
    logger.info("  Rows fixed (weight/shares filled): %d", rows_filled)

    RESULTS["fix_fund_portfolio"] = {
        "api_calls": total_api,
        "download_rows": total_rows,
        "empty_codes": empty_codes,
        "files_updated": files_updated,
        "files_created": files_created,
        "rows_filled": rows_filled,
    }

    out_path = PROJECT_ROOT / "data_cache" / "temp" / "fix_fund_portfolio_v2_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(RESULTS, ensure_ascii=False, indent=2, default=str))
    logger.info("\nResults: %s", json.dumps(RESULTS, indent=2, default=str))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    main()
