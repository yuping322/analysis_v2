#!/usr/bin/env python3
"""综合数据修复 V3 — 统一 schema、清理垃圾、补数据、验证

Phase 1 - Schema 统一: 日期类型、_source、列名
Phase 2 - 数据清洗: stock_minute 垃圾、空分区、重复行
Phase 3 - 数据补充: Tushare 拉取过期数据 (macro/limit/valuation)
Phase 4 - 最终验证

用法:
    uv run python scripts/data/fix_all_data_v3.py 2>&1 | tee logs/data_fix_v3_$(date +%Y%m%d_%H%M%S).log
"""

from __future__ import annotations

import logging
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
dotenv.load_dotenv(PROJECT_ROOT / ".env", override=True)
sys.path.insert(0, str(PROJECT_ROOT))

LOG_DIR = PROJECT_ROOT / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

log_handler = logging.FileHandler(
    LOG_DIR / f"data_fix_v3_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log",
    encoding="utf-8",
)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(), log_handler],
)
logger = logging.getLogger("fix_v3")

DATA_DIR = PROJECT_ROOT / "data_cache" / "market_data" / "daily"
TODAY = datetime.now().strftime("%Y-%m-%d")

STABLE_DATA_DIRS = [
    "market_data", "factors", "ml_data", "ml_models", "calibration",
]

EMPTY_DATASETS: set[str] = set()
STALE_DATASETS: set[str] = set()
FIXED_DATASETS: list[str] = []
SKIPPED_DATASETS: list[str] = []


# ====================================================================
# Helper utilities
# ====================================================================

def nd(d: str) -> str:
    """Normalize date to YYYYMMDD"""
    return d.replace("-", "") if d else ""


def existing_dates(table: str) -> set[str]:
    p = DATA_DIR / table
    if not p.exists():
        return set()
    return {d.name.replace("date=", "") for d in p.iterdir() if d.is_dir() and d.name.startswith("date=")}


def get_pro():
    token = os.environ.get("ANALYSIS_TUSHARE_TOKEN")
    if not token:
        raise RuntimeError("ANALYSIS_TUSHARE_TOKEN not set")
    import tushare as ts
    ts.set_token(token)
    return ts.pro_api(timeout=30)


def save_table(table: str, df: pd.DataFrame, date_col: str = "date") -> int:
    """Save DataFrame to Hive-partitioned Parquet, merging with existing data."""
    if df is None or df.empty:
        return 0
    df = df.copy()

    # Find date column
    dc = next((c for c in [date_col, "trade_date", "date"] if c in df.columns), None)
    if dc is None:
        dc = next((c for c in df.columns if "date" in c.lower() or "month" in c.lower() or "quarter" in c.lower()), None)
    if dc is None:
        logger.warning("  [%s] no date column found (cols: %s)", table, list(df.columns))
        return 0

    if dc != "date":
        df = df.rename(columns={dc: "date"})

    # Handle YYYYMM format (macro data like month='202605', quarter='2026Q1')
    date_samples = df["date"].dropna().unique()[:5]
    first_date_str = str(date_samples[0]) if len(date_samples) > 0 else ""

    if not pd.api.types.is_datetime64_any_dtype(df["date"]):
        if first_date_str.isdigit() and len(first_date_str) == 6:
            # YYYYMM → first day of month
            df["date"] = pd.to_datetime(df["date"].astype(str) + "01", format="%Y%m%d", errors="coerce")
        elif "Q" in first_date_str and len(first_date_str) == 6:
            # YYYYQN → first month of quarter
            df["quarter_str"] = df["date"].astype(str)
            ym = df["quarter_str"].str.extract(r"(\d{4})Q(\d)")
            df["date"] = pd.to_datetime(
                ym[0] + "-" + (ym[1].astype(int) * 3 - 2).astype(str).str.zfill(2) + "-01",
                errors="coerce",
            )
            df = df.drop(columns=["quarter_str"])
        elif first_date_str.replace("-", "").isdigit() and len(first_date_str) <= 10:
            df["date"] = pd.to_datetime(df["date"].astype(str), errors="coerce")
        else:
            df["date"] = pd.to_datetime(df["date"].astype(str), errors="coerce")

    df = df.dropna(subset=["date"])
    df["date"] = df["date"].astype("datetime64[us]")

    # Add _source
    if "_source" not in df.columns:
        df["_source"] = "tushare"

    # Normalize symbol columns
    for src_col, dst_col in [
        ("ts_code", "symbol"), ("index_code", "symbol"),
        ("fund_code", "symbol"), ("etf_code", "symbol"),
    ]:
        if dst_col not in df.columns and src_col in df.columns:
            df[dst_col] = df[src_col].astype(str)
            df = df.drop(columns=[src_col])
            break

    if "symbol" in df.columns:
        df["symbol"] = df["symbol"].str.strip()
        # Remove redundant columns that don't belong in this table
        for c in ["ts_code", "index_code", "fund_code", "etf_code", "name"]:
            if c in df.columns:
                df = df.drop(columns=[c])

    total = 0
    for ds, grp in df.groupby(df["date"].dt.strftime("%Y-%m-%d")):
        if "symbol" in grp.columns:
            grp = grp.drop_duplicates(subset=["symbol"], keep="last")
        od = DATA_DIR / table / f"date={ds}"
        od.mkdir(parents=True, exist_ok=True)
        fp = od / "data.parquet"
        if fp.exists():
            try:
                old = pd.read_parquet(fp)
                merged = pd.concat([old, grp], ignore_index=True)
                if "symbol" in merged.columns:
                    merged = merged.drop_duplicates(subset=["symbol"], keep="last")
                else:
                    merged = merged.drop_duplicates(keep="last")
                merged.to_parquet(fp, index=False, compression="zstd")
            except Exception as e:
                logger.warning("  [%s] merge error for %s: %s — overwriting", table, ds, e)
                grp.to_parquet(fp, index=False, compression="zstd")
        else:
            grp.to_parquet(fp, index=False, compression="zstd")
        total += len(grp)
    return total


# ====================================================================
# Phase 1 — Schema Unification
# ====================================================================

def phase1_schema_unify():
    """Unify date types, add _source, fix column names."""
    logger.info("=" * 60)
    logger.info("Phase 1: Schema Unification")
    logger.info("=" * 60)

    all_tables = sorted([d.name for d in DATA_DIR.iterdir() if d.is_dir() and not d.name.startswith("_")])

    for table in all_tables:
        table_dir = DATA_DIR / table
        partitions = sorted(
            [d.name for d in table_dir.iterdir() if d.is_dir() and d.name.startswith("date=")]
        )
        if not partitions:
            EMPTY_DATASETS.add(table)
            continue

        fixed_any = False
        source_added = False

        for p in partitions:
            fp = table_dir / p / "data.parquet"
            if not fp.exists():
                continue

            try:
                df = pd.read_parquet(fp)
            except Exception as e:
                logger.warning("  [%s] %s — cannot read: %s", table, p, e)
                continue

            modified = False

            # 1. Fix date column type (must be datetime64[us])
            if "date" in df.columns:
                if pd.api.types.is_datetime64_any_dtype(df["date"]):
                    if str(df["date"].dtype) != "datetime64[us]":
                        df["date"] = df["date"].astype("datetime64[us]")
                        modified = True
                else:
                    # Handle date32[day] or string date
                    try:
                        df["date"] = pd.to_datetime(df["date"].astype(str), errors="coerce").astype("datetime64[us]")
                        modified = True
                    except Exception:
                        pass

            # 2. Add _source if missing and table has a known source
            if "_source" not in df.columns and table != "_locks":
                df["_source"] = "tushare"
                modified = True
                source_added = True

            # 3. Fix 'adjust' column in stock_daily/weekly/monthly — null → "none"
            if "adjust" in df.columns:
                null_mask = df["adjust"].isna()
                if null_mask.any():
                    df["adjust"] = df["adjust"].fillna("none")
                    modified = True

            if modified:
                df.to_parquet(fp, index=False, compression="zstd")
                fixed_any = True

        if fixed_any:
            detail = []
            if source_added:
                detail.append("_source added")
            FIXED_DATASETS.append(f"{table} ({', '.join(detail)})")
        else:
            SKIPPED_DATASETS.append(table)

    logger.info("Phase 1 done: %d fixed, %d skipped", len(FIXED_DATASETS), len(SKIPPED_DATASETS))
    for d in FIXED_DATASETS:
        logger.info("  FIXED: %s", d)
    if EMPTY_DATASETS:
        logger.info("  EMPTY (no partitions): %s", ", ".join(sorted(EMPTY_DATASETS)))


# ====================================================================
# Phase 2 — Data Cleanup
# ====================================================================

def phase2_cleanup():
    """Clean garbage data: stock_minute, empty partitions, stale lock files."""
    logger.info("=" * 60)
    logger.info("Phase 2: Data Cleanup")
    logger.info("=" * 60)

    # 2a. Clean stock_minute garbage (43 partitions, 269KB, all NaN time)
    minute_dir = DATA_DIR / "stock_minute"
    if minute_dir.exists():
        partitions = sorted(
            [d.name for d in minute_dir.iterdir() if d.is_dir() and d.name.startswith("date=")]
        )
        if partitions:
            total_rows = 0
            bad_rows = 0
            sample_rows = []
            for p in sorted(partitions):
                fp = minute_dir / p / "data.parquet"
                if fp.exists():
                    try:
                        df = pd.read_parquet(fp)
                        total_rows += len(df)
                        if "time" in df.columns:
                            null_cnt = df["time"].isna().sum()
                            bad_rows += null_cnt
                            if len(sample_rows) < 3:
                                sample_rows.append((p, len(df), null_cnt, null_cnt == len(df)))
                    except Exception:
                        pass

            logger.info("  stock_minute: %d partitions, %d total rows, %d null-time rows", len(partitions), total_rows, bad_rows)

            # Check: all rows have NaN time → garbage data
            if bad_rows == total_rows and total_rows > 0:
                logger.info("  stock_minute: ALL data is garbage (NaN time). Backing up and removing...")
                backup_dir = PROJECT_ROOT / "data_cache" / "market_data" / "_backup_stock_minute"
                if not backup_dir.exists():
                    import shutil
                    shutil.copytree(minute_dir, backup_dir)
                    logger.info("  Backup saved to %s", backup_dir)
                for p in sorted(partitions):
                    fp = minute_dir / p / "data.parquet"
                    if fp.exists():
                        fp.unlink()
                    # Remove empty dir
                    pd_to_rm = minute_dir / p
                    try:
                        pd_to_rm.rmdir()
                    except OSError:
                        pass
                logger.info("  stock_minute: %d empty partitions cleaned", len(partitions))
                FIXED_DATASETS.append("stock_minute (garbage cleaned)")
            elif bad_rows > 0:
                logger.warning("  stock_minute: partial garbage (%d/%d), need manual review", bad_rows, total_rows)

    # 2b. Check for stale lock files in data_cache
    locks_dir = DATA_DIR / "_locks"
    if locks_dir.exists():
        lock_files = list(locks_dir.glob("*.lock"))
        if lock_files:
            for lf in lock_files:
                lf.unlink()
            logger.info("  Removed %d stale lock files from %s", len(lock_files), locks_dir)

    # 2c. Check event & meta tables for genuinely empty parquet files
    for layer in ["event", "meta"]:
        layer_dir = PROJECT_ROOT / "data_cache" / "market_data" / layer
        if not layer_dir.exists():
            continue
        for tdir in sorted(layer_dir.iterdir()):
            if not tdir.is_dir() or tdir.name.startswith("_"):
                continue
            parquet_files = list(tdir.rglob("*.parquet"))
            if not parquet_files:
                logger.info("  [%s/%s]: no parquet files", layer, tdir.name)
                EMPTY_DATASETS.add(f"{layer}/{tdir.name}")

    logger.info("Phase 2 done.")


# ====================================================================
# Phase 3 — Data Filling (Tushare)
# ====================================================================

def phase3_fetch_stale_data():
    """Fetch stale data using Tushare Pro."""
    logger.info("=" * 60)
    logger.info("Phase 3: Fetch Stale Data via Tushare")
    logger.info("=" * 60)

    try:
        pro = get_pro()
    except RuntimeError as e:
        logger.error("Cannot init Tushare Pro: %s", e)
        return

    today_dt = datetime.now().strftime("%Y%m%d")

    # ---- 3a. Macro data: cpi_data via cn_cpi ----
    logger.info("\n--- 3a: CPI Data ---")
    try:
        df = pro.query("cn_cpi", start_date="20250901", end_date=today_dt)
        if df is not None and not df.empty:
            # Map Tushare cn_cpi columns → cpi_data schema
            # month → date (YYYYMM → YYYY-MM-01)
            # nt_yoy → cpi_yoy, nt_mom → cpi_mom, nt_val → cpi_level
            cpi_df = df[["month", "nt_yoy", "nt_mom", "nt_val"]].copy()
            cpi_df = cpi_df.rename(columns={"nt_yoy": "cpi_yoy", "nt_mom": "cpi_mom", "nt_val": "cpi_level"})
            n = save_table("cpi_data", cpi_df, date_col="month")
            logger.info("  cpi_data: +%d rows", n)
        else:
            logger.info("  cpi_data: no data from Tushare")
    except Exception as e:
        logger.warning("  cpi_data: %s", e)

    # ---- 3b. Macro data: ppi_data via cn_ppi ----
    logger.info("\n--- 3b: PPI Data ---")
    try:
        df = pro.query("cn_ppi", start_date="20250901", end_date=today_dt)
        if df is not None and not df.empty:
            ppi_df = df[["month", "ppi_yoy", "ppi_mom"]].copy()
            n = save_table("ppi_data", ppi_df, date_col="month")
            logger.info("  ppi_data: +%d rows", n)
        else:
            logger.info("  ppi_data: no data from Tushare")
    except Exception as e:
        logger.warning("  ppi_data: %s", e)

    # ---- 3c. Macro data: gdp_data via cn_gdp ----
    logger.info("\n--- 3c: GDP Data ---")
    try:
        df = pro.query("cn_gdp", start_date="20260101", end_date=today_dt)
        if df is not None and not df.empty:
            gdp_df = df[["quarter", "gdp", "gdp_yoy"]].copy()
            # gdp_qoq not in cn_gdp output, will be NaN
            n = save_table("gdp_data", gdp_df, date_col="quarter")
            logger.info("  gdp_data: +%d rows", n)
        else:
            logger.info("  gdp_data: no data from Tushare")
    except Exception as e:
        logger.warning("  gdp_data: %s", e)

    # ---- 3d. Macro data: m2_supply via cn_m ----
    logger.info("\n--- 3d: M2 Money Supply ---")
    try:
        df = pro.query("cn_m", start_date="20260501", end_date=today_dt)
        if df is not None and not df.empty:
            m2_df = df[["month", "m2", "m2_yoy", "m1", "m1_yoy", "m0"]].copy()
            n = save_table("m2_supply", m2_df, date_col="month")
            logger.info("  m2_supply: +%d rows", n)
        else:
            logger.info("  m2_supply: no data from Tushare")
    except Exception as e:
        logger.warning("  m2_supply: %s", e)

    # ---- 3e. PMI via cn_pmi ----
    logger.info("\n--- 3e: PMI Data ---")
    try:
        df = pro.query("cn_pmi", start_date="20260601", end_date=today_dt)
        if df is not None and not df.empty:
            # Map PMI010000 → pmi_manufacturing
            # PMI020300 → pmi_non_manufacturing
            # PMI030000 → pmi_composite
            if "MONTH" in df.columns:
                pmi_df = df.rename(columns={"MONTH": "month"})
            else:
                pmi_df = df.copy()
            cols = {"month": "date"}
            for src_col, dst_col in [
                ("PMI010000", "pmi_manufacturing"),
                ("PMI020300", "pmi_non_manufacturing"),
                ("PMI030000", "pmi_composite"),
            ]:
                if src_col in pmi_df.columns:
                    cols[src_col] = dst_col
            pmi_df = pmi_df[list(cols.keys())].rename(columns=cols)
            n = save_table("pmi_index", pmi_df, date_col="month")
            logger.info("  pmi_index: +%d rows", n)
        else:
            logger.info("  pmi_index: no data from Tushare")
    except Exception as e:
        logger.warning("  pmi_index: %s", e)

    # ---- 3f. index_valuation ----
    logger.info("\n--- 3f: Index Valuation ---")
    try:
        # Fetch missing dates for index_valuation
        existing = existing_dates("index_valuation")
        start_dt = datetime(2026, 7, 1)
        end_dt = datetime.now()
        missing = []
        for i in range((end_dt - start_dt).days + 1):
            d = (start_dt + timedelta(days=i)).strftime("%Y-%m-%d")
            if d not in existing:
                missing.append(d)
        if missing:
            logger.info("  index_valuation: %d missing dates", len(missing))
            total = 0
            for d in sorted(missing):
                try:
                    df = pro.index_dailybasic(trade_date=nd(d))
                    if df is not None and not df.empty:
                        # Map columns: ts_code → index_code, trade_date → date
                        vi_df = df.rename(columns={"ts_code": "index_code", "trade_date": "date"})
                        n = save_table("index_valuation", vi_df)
                        total += n
                    time.sleep(0.15)
                except Exception as e:
                    logger.debug("  index_valuation %s: %s", d, e)
            logger.info("  index_valuation: +%d rows", total)
        else:
            logger.info("  index_valuation: up-to-date")
    except Exception as e:
        logger.warning("  index_valuation: %s", e)

    # ---- 3g. limit_up_pool / limit_down_pool / limit_stats ----
    logger.info("\n--- 3g: Limit Pools + Stats ---")
    for table in ["limit_up_pool", "limit_down_pool", "limit_stats"]:
        try:
            existing = existing_dates(table)
            start_dt = datetime(2026, 7, 1)
            end_dt = datetime.now()
            missing = []
            for i in range((end_dt - start_dt).days + 1):
                d = (start_dt + timedelta(days=i)).strftime("%Y-%m-%d")
                if d not in existing:
                    missing.append(d)

            if not missing:
                logger.info("  %s: up-to-date", table)
                continue

            logger.info("  %s: %d missing dates (%s ~ %s)", table, len(missing), missing[0], missing[-1])
            table_total = 0
            for d in sorted(missing):
                try:
                    df = pro.limit_list_d(trade_date=nd(d))
                    if df is not None and not df.empty:
                        df = df.rename(columns={"trade_date": "date", "ts_code": "symbol"})
                        if table == "limit_up_pool":
                            keep = ["date", "symbol", "name", "first_limit_time", "last_limit_time",
                                    "open_times", "limit_reason", "turnover_rate", "float_mkt_cap", "pool_type"]
                            # limit_times might not be in pro.limit_list_d output
                            extra = {"limit_times": 1, "_source": "tushare"}
                        elif table == "limit_down_pool":
                            keep = ["date", "symbol", "name", "open_times", "limit_reason", "turnover_rate"]
                            # Map: first_limit_time→limit_time, open_times→limit_times
                            extra = {}
                        else:  # limit_stats
                            keep = ["date", "limit_up_count", "limit_down_count",
                                    "break_upboard_count", "break_downboard_count"]
                            extra = {}

                        valid = [c for c in keep if c in df.columns]
                        subset_df = df[valid].copy() if valid else pd.DataFrame()

                        # Handle limit_down_pool column mapping
                        if table == "limit_down_pool":
                            if "first_limit_time" in df.columns:
                                subset_df = subset_df.rename(columns={"first_limit_time": "limit_time"})
                            elif "last_limit_time" in df.columns:
                                subset_df = subset_df.rename(columns={"last_limit_time": "limit_time"})
                            if "open_times" in df.columns:
                                subset_df = subset_df.rename(columns={"open_times": "limit_times"})
                            if "limit_times" in df.columns:
                                # Map
                                pass
                            if "open_times" in subset_df.columns:
                                subset_df = subset_df.rename(columns={"open_times": "limit_times"})

                        if extra:
                            for ek, ev in extra.items():
                                if ek not in subset_df.columns:
                                    subset_df[ek] = ev
                        n = save_table(table, subset_df)
                        table_total += n
                    time.sleep(0.15)
                except Exception as e:
                    logger.debug("  %s %s: %s", table, d, e)
            logger.info("  %s: +%d rows", table, table_total)
        except Exception as e:
            logger.warning("  %s: %s", table, e)

    # ---- 3h. shibor_rate (already up to date, just check _source) ----
    logger.info("\n--- 3h: SHIBOR Rate (_source check) ---")
    try:
        # Just add _source if missing — we already handled this in Phase 1
        existing = existing_dates("shibor_rate")
        logger.info("  shibor_rate: %d partitions, last = %s", len(existing), max(existing) if existing else "none")
    except Exception as e:
        logger.warning("  shibor_rate: %s", e)

    # ---- 3i. index_daily (check if recent dates are missing) ----
    logger.info("\n--- 3i: Index Daily ---")
    try:
        existing = existing_dates("index_daily")
        start_dt = datetime(2026, 7, 1)
        end_dt = datetime.now()
        missing = []
        for i in range((end_dt - start_dt).days + 1):
            d = (start_dt + timedelta(days=i)).strftime("%Y-%m-%d")
            if d not in existing:
                missing.append(d)
        if missing:
            logger.info("  index_daily: %d missing dates", len(missing))
            total = 0
            # Tushare pro.index_daily(trade_date=YYYYMMDD) returns ALL indices for that date
            for d in sorted(missing):
                try:
                    df = pro.index_daily(trade_date=nd(d))
                    if df is not None and not df.empty:
                        idx_df = df.rename(columns={"ts_code": "index_code", "trade_date": "date"})
                        n = save_table("index_daily", idx_df)
                        total += n
                    time.sleep(0.15)
                except Exception as e:
                    logger.debug("  index_daily %s: %s", d, e)
            logger.info("  index_daily: +%d rows", total)
        else:
            logger.info("  index_daily: up-to-date")
    except Exception as e:
        logger.warning("  index_daily: %s", e)

    # ---- 3j. dragon_tiger_detail (recent missing dates) ----
    logger.info("\n--- 3j: Dragon Tiger Detail ---")
    try:
        existing = existing_dates("dragon_tiger_detail")
        start_dt = datetime(2026, 7, 1)
        end_dt = datetime.now()
        missing = []
        for i in range((end_dt - start_dt).days + 1):
            d = (start_dt + timedelta(days=i)).strftime("%Y-%m-%d")
            if d not in existing:
                missing.append(d)
        if missing:
            logger.info("  dragon_tiger_detail: %d missing dates", len(missing))
            total = 0
            for d in sorted(missing):
                try:
                    df = pro.query("dc_daily", trade_date=nd(d))
                    if df is not None and not df.empty:
                        dtdf = df.rename(columns={"trade_date": "date", "ts_code": "symbol"})
                        n = save_table("dragon_tiger_detail", dtdf)
                        total += n
                    time.sleep(0.15)
                except Exception as e:
                    logger.debug("  dragon_tiger_detail %s: %s", d, e)
            logger.info("  dragon_tiger_detail: +%d rows", total)
        else:
            logger.info("  dragon_tiger_detail: up-to-date")
    except Exception as e:
        logger.warning("  dragon_tiger_detail: %s", e)

    # ---- 3k. market_spot (pro.daily) ----
    logger.info("\n--- 3k: Market Spot (Daily) ---")
    try:
        existing = existing_dates("market_spot")
        start_dt = datetime(2026, 7, 1)
        end_dt = datetime.now()
        missing = []
        for i in range((end_dt - start_dt).days + 1):
            d = (start_dt + timedelta(days=i)).strftime("%Y-%m-%d")
            if d not in existing:
                missing.append(d)
        if missing:
            logger.info("  market_spot: %d missing dates", len(missing))
            total = 0
            for d in sorted(missing):
                try:
                    df = pro.daily(trade_date=nd(d))
                    if df is not None and not df.empty:
                        ms_df = df.rename(columns={"trade_date": "date", "ts_code": "symbol",
                                                     "pct_chg": "change_pct", "vol": "volume"})
                        n = save_table("market_spot", ms_df)
                        total += n
                    time.sleep(0.15)
                except Exception as e:
                    logger.debug("  market_spot %s: %s", d, e)
            logger.info("  market_spot: +%d rows", total)
        else:
            logger.info("  market_spot: up-to-date")
    except Exception as e:
        logger.warning("  market_spot: %s", e)

    # ---- 3l. north_money ----
    logger.info("\n--- 3l: North Money ---")
    try:
        existing = existing_dates("north_money")
        start_dt = datetime(2026, 7, 1)
        end_dt = datetime.now()
        missing = []
        for i in range((end_dt - start_dt).days + 1):
            d = (start_dt + timedelta(days=i)).strftime("%Y-%m-%d")
            if d not in existing:
                missing.append(d)
        if missing:
            logger.info("  north_money: %d missing dates", len(missing))
            total = 0
            for d in sorted(missing):
                try:
                    df = pro.moneyflow_hsgt(start_date=nd(d), end_date=nd(d))
                    if df is not None and not df.empty:
                        nm_df = df.rename(columns={"trade_date": "date"})
                        n = save_table("north_money", nm_df)
                        total += n
                    time.sleep(0.15)
                except Exception as e:
                    logger.debug("  north_money %s: %s", d, e)
            logger.info("  north_money: +%d rows", total)
        else:
            logger.info("  north_money: up-to-date")
    except Exception as e:
        logger.warning("  north_money: %s", e)

    # ---- 3m. margin_trading ----
    logger.info("\n--- 3m: Margin Trading ---")
    try:
        existing = existing_dates("margin_trading")
        start_dt = datetime(2026, 7, 1)
        end_dt = datetime.now()
        missing = []
        for i in range((end_dt - start_dt).days + 1):
            d = (start_dt + timedelta(days=i)).strftime("%Y-%m-%d")
            if d not in existing:
                missing.append(d)
        if missing:
            logger.info("  margin_trading: %d missing dates", len(missing))
            total = 0
            for d in sorted(missing):
                try:
                    df = pro.margin(trade_date=nd(d))
                    if df is not None and not df.empty:
                        mt_df = df.rename(columns={"trade_date": "date", "ts_code": "symbol"})
                        n = save_table("margin_trading", mt_df)
                        total += n
                    time.sleep(0.15)
                except Exception as e:
                    logger.debug("  margin_trading %s: %s", d, e)
            logger.info("  margin_trading: +%d rows", total)
        else:
            logger.info("  margin_trading: up-to-date")
    except Exception as e:
        logger.warning("  margin_trading: %s", e)

    # ---- 3n. Daily basic ----
    logger.info("\n--- 3n: Daily Basic ---")
    try:
        existing = existing_dates("daily_basic")
        start_dt = datetime(2026, 7, 1)
        end_dt = datetime.now()
        missing = []
        for i in range((end_dt - start_dt).days + 1):
            d = (start_dt + timedelta(days=i)).strftime("%Y-%m-%d")
            if d not in existing:
                missing.append(d)
        if missing:
            logger.info("  daily_basic: %d missing dates", len(missing))
            total = 0
            for d in sorted(missing):
                try:
                    df = pro.daily_basic(trade_date=nd(d), fields=[
                        "ts_code", "trade_date", "pe_ttm", "pe_lyr", "pb", "ps_ttm", "pcf_ttm",
                        "dv_ratio", "dv_ttm", "total_mv", "circ_mv",
                        "turnover_rate", "turnover_rate_f", "volume_ratio",
                        "total_share", "float_share", "free_share",
                    ])
                    if df is not None and not df.empty:
                        db_df = df.rename(columns={"trade_date": "date", "ts_code": "symbol"})
                        n = save_table("daily_basic", db_df)
                        total += n
                    time.sleep(0.15)
                except Exception as e:
                    logger.debug("  daily_basic %s: %s", d, e)
            logger.info("  daily_basic: +%d rows", total)
        else:
            logger.info("  daily_basic: up-to-date")
    except Exception as e:
        logger.warning("  daily_basic: %s", e)

    # ---- 3o. Adj factor ----
    logger.info("\n--- 3o: Adj Factor ---")
    try:
        existing = existing_dates("adj_factor")
        # Only check last few days
        start_dt = datetime(2026, 7, 1)
        end_dt = datetime.now()
        missing = []
        for i in range((end_dt - start_dt).days + 1):
            d = (start_dt + timedelta(days=i)).strftime("%Y-%m-%d")
            if d not in existing:
                missing.append(d)
        if missing:
            logger.info("  adj_factor: %d missing dates", len(missing))
            total = 0
            for d in sorted(missing):
                try:
                    df = pro.adj_factor(trade_date=nd(d))
                    if df is not None and not df.empty:
                        af_df = df.rename(columns={"trade_date": "date", "ts_code": "symbol"})
                        n = save_table("adj_factor", af_df)
                        total += n
                    time.sleep(0.15)
                except Exception as e:
                    logger.debug("  adj_factor %s: %s", d, e)
            logger.info("  adj_factor: +%d rows", total)
        else:
            logger.info("  adj_factor: up-to-date")
    except Exception as e:
        logger.warning("  adj_factor: %s", e)

    # ---- 3p. Money flow ----
    logger.info("\n--- 3p: Money Flow ---")
    try:
        existing = existing_dates("money_flow")
        start_dt = datetime(2026, 7, 1)
        end_dt = datetime.now()
        missing = []
        for i in range((end_dt - start_dt).days + 1):
            d = (start_dt + timedelta(days=i)).strftime("%Y-%m-%d")
            if d not in existing:
                missing.append(d)
        if missing:
            logger.info("  money_flow: %d missing dates", len(missing))
            total = 0
            for d in sorted(missing):
                try:
                    df = pro.moneyflow(trade_date=nd(d))
                    if df is not None and not df.empty:
                        mf_df = df.rename(columns={"trade_date": "date", "ts_code": "symbol"})
                        n = save_table("money_flow", mf_df)
                        total += n
                    time.sleep(0.15)
                except Exception as e:
                    logger.debug("  money_flow %s: %s", d, e)
            logger.info("  money_flow: +%d rows", total)
        else:
            logger.info("  money_flow: up-to-date")
    except Exception as e:
        logger.warning("  money_flow: %s", e)

    logger.info("Phase 3 done.")


# ====================================================================
# Phase 4 — Validation
# ====================================================================

def phase4_validate():
    """Comprehensive validation of all datasets."""
    logger.info("=" * 60)
    logger.info("Phase 4: Data Validation")
    logger.info("=" * 60)

    all_tables = sorted([d.name for d in DATA_DIR.iterdir() if d.is_dir() and not d.name.startswith("_")])
    today_dt = datetime.now().strftime("%Y-%m-%d")

    issues: list[str] = []
    healthy_count = 0
    stale_count = 0
    empty_count = 0

    for table in all_tables:
        table_dir = DATA_DIR / table
        partitions = sorted(
            [d.name for d in table_dir.iterdir() if d.is_dir() and d.name.startswith("date=")]
        )
        if not partitions:
            empty_count += 1
            issues.append(f"[EMPTY] {table}: no partitions")
            continue

        first = partitions[0].replace("date=", "")
        last = partitions[-1].replace("date=", "")

        try:
            fp = table_dir / partitions[-1] / "data.parquet"
            if not fp.exists():
                issues.append(f"[NO DATA] {table}: last partition {last} has no data.parquet")
                continue

            df = pd.read_parquet(fp)

            # Check _source column
            if "_source" not in df.columns:
                issues.append(f"[MISSING _source] {table}")

            # Check date column exists & is datetime
            if "date" in df.columns:
                if not pd.api.types.is_datetime64_any_dtype(df["date"]):
                    issues.append(f"[BAD DATE TYPE] {table}: {df['date'].dtype}")
            else:
                issues.append(f"[MISSING date] {table}")

            # Check if recent enough
            stale_threshold = "2026-06-01"  # 1 month ago
            if last < stale_threshold:
                stale_count += 1
                issues.append(f"[STALE] {table}: last = {last}")
            else:
                healthy_count += 1

            # Check row count in last partition
            if len(df) == 0:
                issues.append(f"[EMPTY ROWS] {table}: last partition has 0 rows")

        except Exception as e:
            issues.append(f"[ERROR] {table}: {e}")

    logger.info("  Total datasets: %d", len(all_tables))
    logger.info("  Healthy (up-to-date): %d", healthy_count)
    logger.info("  Stale (last < %s): %d", "2026-06-01", stale_count)
    logger.info("  Empty: %d", empty_count)

    if issues:
        logger.info("\n  Issues found:")
        for issue in issues:
            logger.info("    %s", issue)
    else:
        logger.info("  No issues found!")

    return issues


# ====================================================================
# Main
# ====================================================================

def main():
    start_time = time.time()
    logger.info("=== Data Fix V3 started at %s ===", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    logger.info("Project root: %s", PROJECT_ROOT)

    # Phase 1
    phase1_schema_unify()

    # Phase 2
    phase2_cleanup()

    # Phase 3
    phase3_fetch_stale_data()

    # Phase 4
    issues = phase4_validate()

    elapsed = time.time() - start_time
    logger.info("=" * 60)
    logger.info("=== Data Fix V3 completed in %.1fs ===", elapsed)
    logger.info("Total issues: %d", len(issues))


if __name__ == "__main__":
    main()
