#!/usr/bin/env python3
"""
下载缺失数据：concept_member + convert_bond_hist
通过 Tushare 下载（已验证付费可用）
"""
from __future__ import annotations

import logging
import os
from analysis_v2.core.config import TUSHARE_TOKEN
import shutil
import sys
import time
from datetime import date, datetime
from pathlib import Path

import dotenv; dotenv.load_dotenv()
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import tushare as ts

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("download_tushare")

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
MD = ROOT / "data_cache" / "market_data"

TUSHARE_TOKEN = os.environ.get("ANALYSIS_TUSHARE_TOKEN",
                               "4b33969578cd316eb788f60605711745360834aded78ac672f2a0537")
ts.set_token(TUSHARE_TOKEN)
pro = ts.pro_api(timeout=30)
SLEEP = 0.35
TODAY = date.today().isoformat()

STATS = {"concept_member": 0, "convert_bond_hist": 0}

def write_table(table_name, data, partition_col, partition_val, layer):
    """Write data in standard partitioned format."""
    if data.empty:
        return 0
    part_dir = MD / layer / table_name / f"{partition_col}={partition_val}"
    part_dir.mkdir(parents=True, exist_ok=True)
    tmp = part_dir / f".tmp_{os.urandom(4).hex()}.parquet"
    out = part_dir / "data.parquet"
    try:
        tbl = pa.Table.from_pandas(data, preserve_index=False)
        pq.write_table(tbl, str(tmp))
        if out.exists():
            out.unlink()
        shutil.move(str(tmp), str(out))
        return len(data)
    except Exception as e:
        logger.error("  write error: %s", e)
        if tmp.exists(): tmp.unlink()
        return 0


def download_concept_member():
    """Download concept members from Tushare ths_member API."""
    logger.info("=" * 60)
    logger.info("📦 Downloading concept_member (Tushare ths_member)")
    logger.info("=" * 60)

    # Get THS index list
    idx = pro.ths_index()
    time.sleep(SLEEP)
    if idx is None or idx.empty:
        logger.error("  ths_index returned empty!")
        return 0

    logger.info("  Got %d entries from Tushare", len(idx))
    logger.info("  Types: %s", dict(idx["type"].value_counts()))

    # Filter: prioritize N (concept) and I (industry) - 1489 codes
    # Skip regionals (R=33, S=126, BB=46, ST=21, TH=10)
    codes = idx[~idx["type"].isin(["R", "S", "BB", "ST", "TH"])]["ts_code"].dropna().tolist()
    logger.info("  Fetching members for %d concepts/industries", len(codes))

    all_members = []
    errors = 0
    fetch_date = TODAY

    for i, code in enumerate(codes):
        if not isinstance(code, str):
            continue
        try:
            time.sleep(SLEEP)
            members = pro.ths_member(ts_code=code)
            if members is not None and not members.empty:
                members["concept_code"] = code
                members["fetch_date"] = fetch_date
                all_members.append(members)

            if (i + 1) % 50 == 0:
                info = sum(len(m) for m in all_members)
                logger.info("  Progress: %d/%d, %d members found so far", i+1, len(codes), info)
        except Exception as e:
            errors += 1
            if errors > 10:
                logger.warning("  Too many errors, stopping")
                break

    if not all_members:
        logger.warning("  No data downloaded!")
        return 0

    combined = pd.concat(all_members, ignore_index=True)
    logger.info("  Downloaded %d members from %d concepts", len(combined), combined["concept_code"].nunique())

    # Map to schema: concept_code, symbol, include_date, fetch_date
    result = pd.DataFrame()
    result["concept_code"] = combined.get("ts_code", "")
    result["symbol"] = combined.get("con_code", "")
    result["include_date"] = pd.NaT
    result["fetch_date"] = pd.to_datetime(fetch_date)

    result = result.dropna(subset=["symbol"]).drop_duplicates(subset=["concept_code", "symbol"])
    logger.info("  After dedup: %d rows", len(result))

    written = write_table("concept_member", result, "fetch_date", fetch_date, "meta")
    if written:
        logger.info("  ✅ concept_member: %d rows saved", written)
        STATS["concept_member"] = written
    return written


def download_convert_bond_hist():
    """Download convertible bond daily data."""
    logger.info("\n" + "=" * 60)
    logger.info("📦 Downloading convert_bond_hist (Tushare cb_daily)")
    logger.info("=" * 60)

    # Get bond list
    try:
        cb_list = pro.cb_basic()
        time.sleep(SLEEP)
    except Exception as e:
        logger.error("  cb_basic failed: %s", e)
        return 0

    if cb_list is None or cb_list.empty:
        logger.warning("  No bonds found")
        return 0

    bonds = cb_list["ts_code"].dropna().unique().tolist()
    logger.info("  Got %d bonds in total", len(bonds))

    # Limit to first 100 for time
    MAX_BONDS = 100
    bonds = bonds[:MAX_BONDS]
    logger.info("  Downloading data for first %d bonds", len(bonds))

    all_data = []
    errors = 0

    for i, code in enumerate(bonds):
        try:
            time.sleep(SLEEP)
            df = pro.cb_daily(ts_code=code)
            if df is not None and not df.empty:
                df["symbol"] = code
                all_data.append(df)
        except Exception as e:
            errors += 1
            if errors > 20:
                logger.warning("  Too many errors, stopping")
                break

        if (i + 1) % 30 == 0:
            total = sum(len(d) for d in all_data)
            logger.info("  Progress: %d/%d, %d records so far", i+1, len(bonds), total)

    if not all_data:
        logger.warning("  No bond daily data downloaded")
        return 0

    combined = pd.concat(all_data, ignore_index=True)
    logger.info("  Download complete: %d rows from %d bonds", len(combined), combined["symbol"].nunique())

    # Map columns
    combined = combined.rename(columns={
        "trade_date": "date", "pct_chg": "change_pct", "vol": "volume"
    })
    if "symbol" not in combined.columns and "ts_code" in combined.columns:
        combined["symbol"] = combined["ts_code"]

    combined["date"] = pd.to_datetime(combined["date"], errors="coerce")

    # Keep schema columns
    schema_cols = ["symbol", "date", "open", "high", "low", "close",
                   "volume", "amount", "change", "change_pct", "pre_close"]
    keep = [c for c in schema_cols if c in combined.columns]
    result = combined[keep].dropna(subset=["symbol", "date"])
    result = result.drop_duplicates(subset=["symbol", "date"])

    # Write by date partitions
    total_written = 0
    date_groups = result.groupby(result["date"].dt.date)
    logger.info("  Writing %d date partitions...", len(date_groups))

    for date_val, group in date_groups:
        date_str = date_val.isoformat()
        written = write_table("convert_bond_hist", group, "date", date_str, "daily")
        total_written += written

    if total_written:
        logger.info("  ✅ convert_bond_hist: %d rows, %d bonds, %d dates",
                    total_written, result["symbol"].nunique(), len(date_groups))
        STATS["convert_bond_hist"] = total_written

    return total_written


if __name__ == "__main__":
    logger.info("🚀 Starting Tushare data downloads at %s", datetime.now().isoformat())

    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("all", "concept_member"):
        download_concept_member()
    if what in ("all", "convert_bond_hist"):
        download_convert_bond_hist()

    logger.info("\n" + "=" * 60)
    logger.info("📋 RESULTS")
    for k, v in STATS.items():
        logger.info("  %s: %d rows" if v else "  %s: ❌ FAILED (0 rows)", k, v)
    logger.info("🎉 Done at %s", datetime.now().isoformat())
