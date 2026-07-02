#!/usr/bin/env python3
"""
comprehensive_data_fix.py — Complete data fix & backfill

Phases:
  1. Fix remaining schema issues (industry_daily NaN industry_code, block_trade NaN symbol/broker)
  2. Backfill stock_daily 744 broken partitions from tushare
  3. Download critical missing tables (stock_info, trading_calendar, daily_basic, etc.)
  4. Validate data quality after fixes

Usage:
    python scripts/debug/comprehensive_data_fix.py [--phase 1|2|3|4|all]
"""

from __future__ import annotations

import logging
import shutil
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import tushare as ts

sys.path.insert(0, str(Path(__file__).parent.parent))

from analysis_v2.core.config import MARKET_DATA_DIR, TUSHARE_TOKEN
from analysis_v2.core.schemas import get_table_schema, list_tables

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("data_fix")

DATA_DIR = MARKET_DATA_DIR / "daily"

ts.set_token(TUSHARE_TOKEN)
_pro = ts.pro_api(timeout=30)

# ═══════════════════════════════════════════════════════════════════
# Phase 1: Fix remaining schema issues
# ═══════════════════════════════════════════════════════════════════


def fix_industry_daily():
    """Fix partitions where industry_code is stored as double instead of string."""
    ind_dir = DATA_DIR / "industry_daily"
    if not ind_dir.exists():
        logger.info("  industry_daily: no data dir")
        return 0

    partitions = sorted(ind_dir.glob("date=*/"))
    fixed = 0
    errors = 0

    for p in partitions:
        pfs = list(p.glob("*.parquet"))
        if not pfs:
            continue
        try:
            s = pq.read_schema(pfs[0])
            actual = {s[i].name: str(s[i].type) for i in range(len(s))}
        except Exception:
            errors += 1
            continue

        needs_fix = False
        if actual.get("industry_code") == "double":
            needs_fix = True
        if actual.get("volume") == "int64":
            needs_fix = True

        if not needs_fix:
            continue

        try:
            df = pd.read_parquet(pfs[0])
            if "industry_code" in df.columns and str(df["industry_code"].dtype) in ("float64", "object"):
                df["industry_code"] = df["industry_code"].apply(
                    lambda x: str(int(float(x))) if pd.notna(x) else ""
                )
                df["industry_code"] = df["industry_code"].astype(str)
            if "volume" in df.columns and str(df["volume"].dtype) == "int64":
                df["volume"] = df["volume"].astype(float)
            df.to_parquet(pfs[0], index=False)
            fixed += 1
            logger.info("    Fixed %s", p.name)
        except Exception as e:
            logger.warning("    Error fixing %s: %s", p.name, e)
            errors += 1

    logger.info("  industry_daily: fixed %d/%d partitions", fixed, len(partitions))
    return errors


def fix_block_trade():
    """Fix partitions where symbol/buyer_broker/seller_broker are double (NaN)."""
    bt_dir = DATA_DIR / "block_trade"
    if not bt_dir.exists():
        logger.info("  block_trade: no data dir")
        return 0

    partitions = sorted(bt_dir.glob("date=*/"))
    fixed = 0
    errors = 0

    for p in partitions:
        pfs = list(p.glob("*.parquet"))
        if not pfs:
            continue
        try:
            s = pq.read_schema(pfs[0])
            actual = {s[i].name: str(s[i].type) for i in range(len(s))}
        except Exception:
            errors += 1
            continue

        needs_fix = actual.get("symbol") != "string"
        if not needs_fix:
            continue

        try:
            df = pd.read_parquet(pfs[0])
            for col in ["symbol", "buyer_broker", "seller_broker"]:
                if col in df.columns and str(df[col].dtype) in ("float64", "object"):
                    df[col] = df[col].apply(
                        lambda x: str(int(float(x))) if pd.notna(x) else ""
                    )
                    df[col] = df[col].astype(str)
            df.to_parquet(pfs[0], index=False)
            fixed += 1
            logger.info("    Fixed %s", p.name)
        except Exception as e:
            logger.warning("    Error fixing %s: %s", p.name, e)
            errors += 1

    logger.info("  block_trade: fixed %d/%d partitions", fixed, len(partitions))
    return errors


def phase1():
    """Fix remaining schema issues."""
    logger.info("=" * 60)
    logger.info("Phase 1: Fix remaining schema issues")
    logger.info("=" * 60)

    e1 = fix_industry_daily()
    e2 = fix_block_trade()

    logger.info("Phase 1 done: %d errors", e1 + e2)
    return e1 + e2 == 0


# ═══════════════════════════════════════════════════════════════════
# Phase 2: Backfill stock_daily from tushare
# ═══════════════════════════════════════════════════════════════════


def load_bad_stock_daily_dates() -> list[str]:
    """Find all stock_daily partitions with broken data."""
    sd_dir = DATA_DIR / "stock_daily"
    if not sd_dir.exists():
        logger.warning("  stock_daily dir not found")
        return []

    partitions = sorted(sd_dir.glob("date=*/"))
    bad_dates = []
    good_count = 0

    for p in partitions:
        pfs = list(p.glob("*.parquet"))
        if not pfs:
            bad_dates.append(p.name[5:])
            continue
        try:
            s = pq.read_schema(pfs[0])
            actual = {s[i].name: str(s[i].type) for i in range(len(s))}
            rows = pq.ParquetFile(pfs[0]).metadata.num_rows
            if actual.get("_source") == "null" or rows < 500:
                bad_dates.append(p.name[5:])
            else:
                good_count += 1
        except Exception:
            bad_dates.append(p.name[5:])

    logger.info("  Found %d good + %d bad partitions", good_count, len(bad_dates))
    return sorted(bad_dates)


def _to_storage_symbol(ts_code: str) -> str:
    """Convert ts_code like '000001.SZ' to storage format '000001.sz'."""
    if not ts_code or "." not in ts_code:
        return ts_code
    code, suffix = ts_code.rsplit(".", 1)
    return f"{code}.{suffix.lower()}"


def backfill_stock_daily_for_date(date_str: str) -> bool:
    """Backfill a single stock_daily date from tushare.

    1. Delete old broken partition
    2. Download pro.daily(trade_date=date) for raw data
    3. Download pro.adj_factor for forward adjustment
    4. Write raw (adjust='none') and forward-adjusted (adjust='qfq') copies
    """
    sd_dir = DATA_DIR / "stock_daily"
    part_dir = sd_dir / f"date={date_str}"
    ts_date = date_str.replace("-", "")

    # 1. Delete old partition
    if part_dir.exists():
        shutil.rmtree(part_dir)

    # 2. Download raw data
    try:
        df = _pro.daily(trade_date=ts_date)
        if df is None or df.empty:
            logger.info("    No data for %s from tushare", date_str)
            return False
    except Exception as e:
        logger.warning("    FAILED: %s: %s", date_str, e)
        return False

    # 3. Map columns to storage schema
    df = df.rename(
        columns={
            "ts_code": "symbol",
            "trade_date": "date",
            "vol": "volume",
            "pct_chg": "change_pct",
        }
    )
    df["date"] = pd.to_datetime(df["date"]).dt.date
    df["symbol"] = df["symbol"].apply(_to_storage_symbol)

    # Tushare amount unit: 千元 -> standard: 元
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce") * 1000.0
    # Tushare volume unit: 手(100股) -> standard: 股
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce") * 100.0

    # Add missing columns (filled with None -> NaN in parquet)
    df["amplitude"] = None
    df["turnover_rate"] = None

    # Select and order columns to match schema
    base_cols = [
        "symbol", "date", "open", "high", "low", "close",
        "pre_close", "change", "change_pct",
        "amplitude", "volume", "amount", "turnover_rate",
    ]

    # Create raw copy (adjust="none")
    raw_df = df[base_cols].copy()
    raw_df["adjust"] = "none"
    raw_df["_source"] = "tushare"

    # Write raw copy
    table = pa.Table.from_pandas(raw_df, preserve_index=False)
    pq.write_to_dataset(
        table,
        root_path=str(DATA_DIR / "stock_daily"),
        partition_cols=["date"],
        existing_data_behavior="overwrite_or_ignore",
    )
    rows_raw = len(raw_df)

    # 4. Try forward-adjusted copy (adjust="qfq")
    rows_qfq = 0
    try:
        adj_df = _pro.adj_factor(trade_date=ts_date)
        if adj_df is not None and not adj_df.empty:
            adj_map = dict(
                zip(
                    adj_df["ts_code"].apply(_to_storage_symbol),
                    adj_df["adj_factor"].astype(float),
                )
            )
            latest_factor = adj_df["adj_factor"].max()

            qfq_df = df[base_cols].copy()
            qfq_df["_source"] = "tushare"

            # Apply forward adjustment per stock
            for idx, row in qfq_df.iterrows():
                symbol = row["symbol"]
                factor = adj_map.get(symbol)
                if factor is not None and factor > 0:
                    ratio = latest_factor / factor
                    for col in ["open", "high", "low", "close"]:
                        if pd.notna(row.get(col)):
                            qfq_df.at[idx, col] = row[col] * ratio
                    if pd.notna(row.get("pre_close")):
                        qfq_df.at[idx, "pre_close"] = row["pre_close"] * ratio

            qfq_df["close"] = qfq_df["close"].astype(float)
            qfq_df["pre_close"] = qfq_df["pre_close"].astype(float)
            qfq_df["change"] = qfq_df["close"] - qfq_df["pre_close"]
            qfq_df["change_pct"] = qfq_df["change"] / qfq_df["pre_close"].replace(0, float("nan")) * 100
            qfq_df["adjust"] = "qfq"

            table_qfq = pa.Table.from_pandas(qfq_df, preserve_index=False)
            pq.write_to_dataset(
                table_qfq,
                root_path=str(DATA_DIR / "stock_daily"),
                partition_cols=["date"],
                existing_data_behavior="overwrite_or_ignore",
            )
            rows_qfq = len(qfq_df)
    except Exception as e:
        logger.debug("    adj_factor for %s: %s (qfq skipped)", date_str, e)

    logger.info("    Backfilled %s: %d+%d rows", date_str, rows_raw, rows_qfq)
    return True


def phase2():
    """Backfill stock_daily broken partitions."""
    logger.info("=" * 60)
    logger.info("Phase 2: Backfill stock_daily from tushare")
    logger.info("=" * 60)

    bad_dates = load_bad_stock_daily_dates()
    logger.info("  Need to backfill %d dates", len(bad_dates))

    if not bad_dates:
        logger.info("  Nothing to backfill!")
        return True

    success = 0
    fail = 0
    total = len(bad_dates)

    for i, d in enumerate(bad_dates):
        logger.info("  [%d/%d] %s", i + 1, total, d)
        ok = backfill_stock_daily_for_date(d)
        if ok:
            success += 1
        else:
            fail += 1

        if i < total - 1:
            time.sleep(0.4)  # Tushare rate limit: ~150 calls/min safe

    logger.info("Phase 2 done: %d succeeded, %d failed", success, fail)
    return fail == 0


# ═══════════════════════════════════════════════════════════════════
# Phase 3: Download missing tables
# ═══════════════════════════════════════════════════════════════════


def download_stock_info():
    """Download stock_info from tushare."""
    try:
        df = _pro.stock_basic(list_status="L")
        if df is not None and not df.empty:
            info_dir = DATA_DIR / "stock_info"
            info_dir.mkdir(parents=True, exist_ok=True)
            df = df.rename(columns={"ts_code": "symbol", "cal_date": "date"})
            df["symbol"] = df["symbol"].apply(_to_storage_symbol)
            df["fetch_date"] = datetime.now().strftime("%Y-%m-%d")
            fd = info_dir / f"fetch_date={datetime.now().strftime('%Y-%m-%d')}"
            fd.mkdir(parents=True, exist_ok=True)
            df.to_parquet(fd / "data.parquet", index=False)
            logger.info("  stock_info: %d rows", len(df))
            return True
    except Exception as e:
        logger.warning("  stock_info failed: %s", e)
    return False


def download_trading_calendar():
    """Download trading calendar from tushare."""
    try:
        df = _pro.trade_cal(start_date="20000101", end_date="20261231")
        if df is not None and not df.empty:
            cal_dir = DATA_DIR / "trading_calendar"
            cal_dir.mkdir(parents=True, exist_ok=True)
            df = df.rename(columns={"cal_date": "date"})
            df["fetch_date"] = datetime.now().strftime("%Y-%m-%d")
            fd = cal_dir / f"fetch_date={datetime.now().strftime('%Y-%m-%d')}"
            fd.mkdir(parents=True, exist_ok=True)
            df.to_parquet(fd / "data.parquet", index=False)
            logger.info("  trading_calendar: %d rows", len(df))
            return True
    except Exception as e:
        logger.warning("  trading_calendar failed: %s", e)
    return False


def download_index_components():
    """Download index components via AutoDataSource."""
    from analysis_v2.data.router import AutoDataSource
    from analysis_v2.data_download.normalizers import _to_storage_symbol as norm_sym
    from analysis_v2.core.config import INDICES

    ds = AutoDataSource()
    comp_dir = DATA_DIR / "index_components"
    comp_dir.mkdir(parents=True, exist_ok=True)

    total = 0
    for idx in INDICES:
        try:
            df = ds.get_index_components(idx)
            if df is not None:
                if isinstance(df, list):
                    df = pd.DataFrame(
                        {"symbol": df, "date": datetime.now().strftime("%Y-%m-%d"), "index_code": idx}
                    )
                if not df.empty:
                    if "symbol" in df.columns:
                        df["symbol"] = df["symbol"].apply(norm_sym)
                    dv = datetime.now().strftime("%Y-%m-%d")
                    p_dir = comp_dir / f"date={dv}"
                    p_dir.mkdir(parents=True, exist_ok=True)
                    df.to_parquet(p_dir / "data.parquet", index=False)
                    total += len(df)
        except Exception as e:
            logger.debug("  index_components %s: %s", idx, e)
    logger.info("  index_components: %d total rows", total)
    return total > 0


def download_concept():
    """Download concept list + members from tushare."""
    try:
        df = _pro.concept()
        if df is not None and not df.empty:
            concept_dir = DATA_DIR / "concept_list"
            concept_dir.mkdir(parents=True, exist_ok=True)
            df["fetch_date"] = datetime.now().strftime("%Y-%m-%d")
            fd = concept_dir / f"fetch_date={datetime.now().strftime('%Y-%m-%d')}"
            fd.mkdir(parents=True, exist_ok=True)
            df.to_parquet(fd / "data.parquet", index=False)
            logger.info("  concept_list: %d concepts", len(df))

        if df is not None and not df.empty:
            mem_dir = DATA_DIR / "concept_member"
            mem_dir.mkdir(parents=True, exist_ok=True)
            total = 0
            for _, row in df.head(10).iterrows():
                code = row.get("code")
                if not code:
                    continue
                try:
                    mdf = _pro.concept_detail(id=code)
                    if mdf is not None and not mdf.empty:
                        mdf = mdf.rename(columns={"ts_code": "symbol"})
                        if "symbol" in mdf.columns:
                            mdf["symbol"] = mdf["symbol"].apply(_to_storage_symbol)
                        mdf["concept_code"] = code
                        mdf["concept_name"] = row.get("name", "")
                        mdf["fetch_date"] = datetime.now().strftime("%Y-%m-%d")
                        fd = mem_dir / f"fetch_date={datetime.now().strftime('%Y-%m-%d')}"
                        fd.mkdir(parents=True, exist_ok=True)
                        mdf.to_parquet(fd / f"concept_{code}.parquet", index=False)
                        total += len(mdf)
                        time.sleep(0.3)
                except Exception as e:
                    logger.debug("  concept_member %s: %s", code, e)
            logger.info("  concept_member: %d rows for 10 concepts", total)
        return True
    except Exception as e:
        logger.warning("  concept download failed: %s", e)
        return False


def download_daily_basic():
    """Download daily_basic from tushare for recent dates."""
    try:
        db_dir = DATA_DIR / "daily_basic"
        db_dir.mkdir(parents=True, exist_ok=True)

        today = datetime.now()
        for i in range(10):
            d = (today - timedelta(days=i)).strftime("%Y%m%d")
            try:
                df = _pro.daily_basic(trade_date=d)
                if df is not None and not df.empty:
                    col_map = {
                        "ts_code": "symbol",
                        "trade_date": "date",
                        "close": "close",
                        "turnover_rate": "turnover_rate",
                        "turnover_rate_f": "turnover_rate_f",
                        "volume_ratio": "volume_ratio",
                        "pe": "pe_ratio_static",
                        "pe_ttm": "pe_ratio",
                        "pb": "pb_ratio",
                        "ps": "ps_ratio_static",
                        "ps_ttm": "ps_ratio",
                        "dv_ratio": "dv_ratio",
                        "dv_ttm": "dv_ttm",
                        "total_mv": "market_cap",
                        "circ_mv": "circulating_market_cap",
                    }
                    df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
                    df["symbol"] = df["symbol"].apply(_to_storage_symbol)
                    df["date"] = pd.to_datetime(df["date"]).dt.date
                    part_date = pd.Timestamp(d).strftime("%Y-%m-%d")
                    p_dir = db_dir / f"date={part_date}"
                    p_dir.mkdir(parents=True, exist_ok=True)
                    df.to_parquet(p_dir / "data.parquet", index=False)
                    logger.info("    daily_basic %s: %d rows", part_date, len(df))
            except Exception as e:
                logger.debug("  daily_basic %s: %s", d, e)
        return True
    except Exception as e:
        logger.warning("  daily_basic failed: %s", e)
        return False


def download_etf_fund_lof_lists():
    """Download ETF/fund/LOF lists from tushare."""
    for name, api_func in [
        ("etf_list", lambda: _pro.fund_daily(market="E")),
        ("fund_list", lambda: _pro.fund_basic(market="O")),
        ("lof_list", lambda: _pro.fund_daily(market="L")),
    ]:
        try:
            df = api_func()
            if df is not None and not df.empty:
                tgt_dir = DATA_DIR / name
                tgt_dir.mkdir(parents=True, exist_ok=True)
                df["fetch_date"] = datetime.now().strftime("%Y-%m-%d")
                fd = tgt_dir / f"fetch_date={datetime.now().strftime('%Y-%m-%d')}"
                fd.mkdir(parents=True, exist_ok=True)
                df.to_parquet(fd / "data.parquet", index=False)
                logger.info("  %s: %d rows", name, len(df))
            else:
                logger.info("  %s: empty (API may not support this)", name)
            time.sleep(0.3)
        except Exception as e:
            logger.info("  %s: API error: %s", name, e)


def phase3():
    """Download missing critical tables."""
    logger.info("=" * 60)
    logger.info("Phase 3: Download missing tables")
    logger.info("=" * 60)

    logger.info("\n--- P1: Meta tables ---")
    meta_ok = download_stock_info()
    time.sleep(0.3)
    cal_ok = download_trading_calendar()
    time.sleep(0.3)

    logger.info("\n--- P2: More tables ---")
    download_index_components()
    time.sleep(0.3)
    download_concept()
    time.sleep(0.3)
    download_etf_fund_lof_lists()
    time.sleep(0.3)
    download_daily_basic()

    logger.info("Phase 3 done")


# ═══════════════════════════════════════════════════════════════════
# Phase 4: Validation
# ═══════════════════════════════════════════════════════════════════


def validate_stock_daily():
    """Validate stock_daily data quality."""
    sd_dir = DATA_DIR / "stock_daily"
    if not sd_dir.exists():
        return {"error": "no_data_dir"}

    partitions = sorted(sd_dir.glob("date=*/"))
    results = {"total": len(partitions), "good": 0, "bad": 0, "small": 0}

    for p in partitions:
        pfs = list(p.glob("*.parquet"))
        if not pfs:
            results["bad"] += 1
            continue
        try:
            s = pq.read_schema(pfs[0])
            actual = {s[i].name: str(s[i].type) for i in range(len(s))}
            rows = pq.ParquetFile(pfs[0]).metadata.num_rows
            src = actual.get("_source", "?")

            if src == "null" or src == "?":
                results["bad"] += 1
            elif rows < 500:
                results["small"] += 1
            else:
                results["good"] += 1
        except Exception:
            results["bad"] += 1

    return results


def validate_schema_consistency():
    """Check all daily tables for remaining schema issues."""
    issues = []
    for d in sorted(DATA_DIR.iterdir()):
        if not d.is_dir() or d.name.startswith("_"):
            continue
        partitions = sorted(d.glob("date=*/"))
        if not partitions:
            continue
        p = partitions[0]
        pfs = list(p.glob("*.parquet"))
        if not pfs:
            continue
        try:
            s = pq.read_schema(pfs[0])
            actual = {s[i].name: str(s[i].type) for i in range(len(s))}
            for col, typ in actual.items():
                allowed = {"string", "double", "float64", "int64", "date32[day]", "bool"}
                if typ not in allowed:
                    issues.append(f"{d.name}/{p.name}: {col}={typ}")
        except Exception:
            pass
    return issues


def phase4():
    """Validate data quality."""
    logger.info("=" * 60)
    logger.info("Phase 4: Validation")
    logger.info("=" * 60)

    logger.info("\n--- stock_daily quality ---")
    sd = validate_stock_daily()
    logger.info("  Total: %d, Good: %d, Bad: %d, Small: %d",
                sd.get("total", 0), sd.get("good", 0), sd.get("bad", 0), sd.get("small", 0))

    logger.info("\n--- Schema consistency ---")
    issues = validate_schema_consistency()
    if issues:
        logger.info("  Found %d schema issues:", len(issues))
        for iss in issues[:10]:
            logger.info("    %s", iss)
    else:
        logger.info("  All schemas clean!")

    logger.info("\n--- Still missing tables ---")
    all_tables = list_tables()
    existing = sorted([d.name for d in DATA_DIR.iterdir() if d.is_dir() and not d.name.startswith("_")])
    still_missing = [t for t in all_tables if t not in existing]
    logger.info("  %d tables still empty:", len(still_missing))
    for t in still_missing:
        logger.info("    %s", t)

    logger.info("Phase 4 done")


# ═══════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Comprehensive data fix")
    parser.add_argument(
        "--phase",
        type=str,
        default="all",
        choices=["1", "2", "3", "4", "all"],
        help="Which phase to run (default: all)",
    )
    args = parser.parse_args()

    phases = {
        "1": phase1,
        "2": phase2,
        "3": phase3,
        "4": phase4,
    }

    if args.phase == "all":
        for name in ("1", "2", "3", "4"):
            logger.info("")
            phases[name]()
    else:
        phases[args.phase]()

    logger.info("")
    logger.info("=" * 60)
    logger.info("All done!")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
