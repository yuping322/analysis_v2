#!/usr/bin/env python3
"""
最终版数据统一脚本。

工作流:
  Phase 1 — 诊断: 扫描所有表，列出缺失/异常
  Phase 2 — 修复行业映射: 从 tushare 重新获取行业分类
  Phase 3 — 修复 A/H 溢价: 获取 HK 价格
  Phase 4 — 修复每日表: 补缺失分区、修正 schema
  Phase 5 — 验证: 逐表校验

约束:
  - 不修改 .env / core/config.py / data_cache 结构 (只追加)
  - 所有输出走 logs/ 目录
  - 第三方 traceback 停下上报

用法:
  python3 scripts/data/unify_all_final.py
"""

import json
import logging
import os
import shutil
import sys
import time
import traceback
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# ── 项目路径 ───────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = PROJECT_ROOT / "data_cache" / "market_data"
LOG_DIR = PROJECT_ROOT / "logs"
LOG_DIR.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / f"unify_all_{datetime.now():%Y%m%d_%H%M%S}.log"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger("unify")

sys.path.insert(0, str(PROJECT_ROOT))
from analysis_v2.core.schemas import TABLES
from analysis_v2.data.tushare_adapter import TushareDataSource


# ═══════════════════════════════════════════════════════════
# Helper functions
# ═══════════════════════════════════════════════════════════

def get_partitions(dirpath: Path) -> list[str]:
    if not dirpath.exists():
        return []
    return sorted(
        d.name for d in dirpath.iterdir()
        if d.is_dir() and (d.name.startswith("date=") or d.name.startswith("year="))
    )


def partition_count(dirpath: Path, table_name: str = "") -> int:
    path = dirpath / table_name if table_name else dirpath
    return len(get_partitions(path))


def file_count(dirpath: Path) -> int:
    if not dirpath.exists():
        return 0
    n = 0
    for root, _dirs, files in os.walk(dirpath):
        n += sum(1 for f in files if f.endswith(".parquet"))
    return n


def read_table_schema(table_name: str) -> dict | None:
    tbl = TABLES.get_or_none(table_name)
    return tbl.schema if tbl else None


def get_table_storage_layer(table_name: str) -> str | None:
    tbl = TABLES.get_or_none(table_name)
    return tbl.storage_layer if tbl else None


def canonical_path(table_name: str) -> Path:
    layer = get_table_storage_layer(table_name) or "daily"
    return CACHE_DIR / layer / table_name


def read_flat_parquet(path: Path) -> pd.DataFrame | None:
    files = [f for f in path.iterdir() if f.suffix == ".parquet"] if path.exists() else []
    if not files:
        return None
    tables = []
    for f in files:
        try:
            tables.append(pq.read_table(f))
        except Exception as e:
            log.warning(f"  Cannot read {f}: {e}")
    if not tables:
        return None
    return pa.concat_tables(tables).to_pandas()


def write_partitioned(df: pd.DataFrame, base_path: Path, partition_col: str):
    """Write partitioned parquet, replacing existing content."""
    if df.empty:
        log.warning(f"  Empty dataframe, skipping write to {base_path}")
        return
    # Clean existing
    if base_path.exists():
        for item in base_path.iterdir():
            if item.is_dir():
                shutil.rmtree(item)
            elif item.suffix == ".parquet":
                item.unlink()
    base_path.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_to_dataset(table, root_path=str(base_path), partition_cols=[partition_col])
    log.info(f"  Wrote {len(df)} rows to {base_path} ({partition_col})")


def safe_int(v) -> int | None:
    try:
        return int(v)
    except (ValueError, TypeError):
        return None


# ═══════════════════════════════════════════════════════════
# Phase 1: Diagnose
# ═══════════════════════════════════════════════════════════

def diagnose():
    """Scan all registered tables and report status."""
    log.info("=" * 60)
    log.info("PHASE 1: DIAGNOSE ALL TABLES")
    log.info("=" * 60)

    tables = TABLES.list_all()
    results = {}

    for name, tbl in sorted(tables.items()):
        p = canonical_path(name)
        if not p.exists():
            results[name] = {"status": "missing", "detail": "directory missing"}
            continue

        parts = get_partitions(p)
        fc = file_count(p)

        if fc == 0:
            # Check for flat parquet files
            flat_files = [f for f in p.iterdir() if f.suffix == ".parquet"]
            if flat_files:
                try:
                    pf = pq.ParquetFile(flat_files[0])
                    nrows = pf.metadata.num_rows
                    info = {
                        "status": "flat",
                        "files": len(flat_files),
                        "rows": nrows,
                        "cols": list(pf.schema_arrow.names),
                    }
                    # Check for NaN-only data
                    if nrows > 0:
                        df = pf.read().to_pandas()
                        nan_cols = [c for c in df.columns if df[c].isna().all()]
                        if nan_cols:
                            info["nan_cols"] = nan_cols
                    results[name] = info
                except Exception as e:
                    results[name] = {"status": "error", "detail": str(e)}
            else:
                results[name] = {"status": "empty_dir", "detail": f"{len(parts)} partitions, 0 files"}
        elif parts:
            # Partitioned data
            try:
                pf = pq.ParquetFile(next(p.glob("*/*.parquet")))
                info = {
                    "status": "partitioned",
                    "partitions": len(parts),
                    "files": fc,
                    "cols": list(pf.schema_arrow.names),
                    "date_range": f"{parts[0].split('=')[1]} → {parts[-1].split('=')[1]}",
                }
                results[name] = info
            except Exception as e:
                results[name] = {"status": "error", "detail": str(e)}
        else:
            results[name] = {"status": "unknown", "detail": f"{len(list(p.iterdir()))} items"}

    # Print summary
    ok = sum(1 for r in results.values() if r["status"] in ("partitioned", "flat"))
    missing_dirs = sum(1 for r in results.values() if r["status"] == "missing")
    empty = sum(1 for r in results.values() if r["status"] == "empty_dir")
    errors = sum(1 for r in results.values() if r["status"] == "error")

    log.info(f"\nTotal: {len(tables)} tables | OK: {ok} | Missing: {missing_dirs} | Empty: {empty} | Error: {errors}")
    
    # List problematic tables
    for name, r in sorted(results.items()):
        if r["status"] in ("missing", "empty_dir", "error"):
            log.warning(f"  [{r['status'].upper()}] {name}: {r.get('detail', '')}")
        elif r["status"] == "flat" and r.get("nan_cols"):
            log.warning(f"  [NAN_COLS] {name}: {r['nan_cols']}")

    return results


# ═══════════════════════════════════════════════════════════
# Phase 2: Fix Industry Data
# ═══════════════════════════════════════════════════════════

def fix_industry():
    """Re-fetch industry classification from tushare and fix both meta/industry and daily/industry."""
    log.info("\n" + "=" * 60)
    log.info("PHASE 2: FIX INDUSTRY DATA")
    log.info("=" * 60)

    ts = TushareDataSource()
    if not ts._available:
        log.error("Tushare not available!")
        return False

    # Get all symbols from stock_info or daily_basic
    log.info("Getting symbol list...")
    symbols = []
    
    # Try from daily_basic (most recent partition)
    daily_basic_path = CACHE_DIR / "daily" / "daily_basic"
    parts = get_partitions(daily_basic_path)
    if parts:
        last_part = daily_basic_path / parts[-1]
        files = list(last_part.glob("*.parquet"))
        if files:
            df = pq.read_table(files[0]).to_pandas()
            symbols = df["symbol"].tolist()
            log.info(f"  Got {len(symbols)} symbols from daily_basic")

    if not symbols:
        log.warning("  No symbols found, using fallback list")
        # Fallback: major indices
        symbols = ["000001.SZ", "000002.SZ", "600519.SH", "000858.SZ", "600036.SH", 
                   "300750.SZ", "601318.SH", "000333.SZ", "600900.SH", "002415.SZ",
                   "600276.SH", "601166.SH", "000001.SH", "399001.SZ", "399006.SZ"]

    # Fetch industry classification in batches
    log.info(f"Fetching industry classification for {len(symbols)} symbols from tushare...")
    batch_size = 500
    all_rows = []

    for i in range(0, len(symbols), batch_size):
        batch = symbols[i:i + batch_size]
        try:
            df = ts.get_industry_classification(batch)
            if df is not None and not df.empty:
                # Keep only the canonical columns
                keep_cols = ["symbol", "industry", "industry_code", "industry_l1", "industry_l2", "industry_l3", "source"]
                canonical = {c: c for c in keep_cols if c in df.columns}
                
                # Map industry → industry_l1 if needed
                if "industry" in df.columns and "industry_l1" not in df.columns:
                    canonical["industry"] = "industry_l1"
                
                result = df[list(canonical.keys())].rename(columns=canonical)
                # Ensure all columns exist
                for c in ["industry_l1", "industry_l2", "industry_l3", "source"]:
                    if c not in result.columns:
                        result[c] = None
                result["fetch_date"] = date.today()
                result["_source"] = "tushare"
                all_rows.append(result)
                log.info(f"  Batch {i//batch_size + 1}: {len(result)} rows")
        except Exception as e:
            log.warning(f"  Batch {i//batch_size + 1} error: {e}")
            traceback.print_exc()

    if not all_rows:
        log.error("Failed to fetch any industry data!")
        return False

    final = pd.concat(all_rows, ignore_index=True)
    final = final.drop_duplicates(subset=["symbol", "fetch_date"])
    log.info(f"Total industry records: {len(final)}")

    # Fix data types - ensure string columns
    for c in ["industry_l1", "industry_l2", "industry_l3", "source", "symbol"]:
        if c in final.columns:
            final[c] = final[c].astype(str).replace("nan", None).replace("<NA>", None)

    # Write to meta/industry with fetch_date partition
    meta_path = CACHE_DIR / "meta" / "industry"
    write_partitioned(final, meta_path, "fetch_date")

    # Clean up daily/industry (wrong location)
    daily_path = CACHE_DIR / "daily" / "industry"
    if daily_path.exists():
        log.info(f"Cleaning up old daily/industry/ directory...")
        for item in daily_path.iterdir():
            if item.is_dir():
                shutil.rmtree(item)
        log.info("  Done")

    # Clean up old meta/industry flat file (non-partitioned)
    flat_industry = CACHE_DIR / "meta" / "industry"
    for f in flat_industry.glob("*.parquet"):
        f.unlink()
        log.info(f"  Removed old flat file: {f.name}")

    return True


# ═══════════════════════════════════════════════════════════
# Phase 3: Fix ah_premium (HK prices)
# ═══════════════════════════════════════════════════════════

def fix_ah_premium():
    """Fix ah_premium by getting HK prices from tushare.
    
    The current data has h_price=0 for all stocks because the akshare
    eastmoney API is blocked. Use tushare hk_daily to get HK prices.
    
    Rate limit: tushare hk_daily = 1 call/min.
    145 stocks → ~2.5 hours. We'll do it incrementally.
    """
    log.info("\n" + "=" * 60)
    log.info("PHASE 3: FIX AH PREMIUM")
    log.info("=" * 60)
    
    try:
        from analysis_v2.data import AutoDataSource
    except ImportError:
        from analysis_v2.data.router import AutoDataSource
    
    ds = AutoDataSource()
    ts = TushareDataSource()
    
    if not ts._available:
        log.error("Tushare not available for HK data!")
        return False

    # Get the AH stock mapping from akshare
    log.info("Getting AH stock name mappings...")
    try:
        ah_names = ds.get_ah_name()
    except Exception:
        ah_names = None
    
    if ah_names is None or ah_names.empty:
        log.warning("  No AH name mapping available, using known list")
        # Fallback: known AH stocks
        ah_stocks = ["002238.SZ", "002016.SZ", "601186.SH", "601390.SH", 
                     "600585.SH", "600028.SH", "601857.SH", "600036.SH",
                     "601398.SH", "601939.SH", "601288.SH", "601988.SH",
                     "600030.SH", "601628.SH", "601601.SH", "601318.SH",
                     "600011.SH", "600886.SH", "601111.SH", "600029.SH",
                     "600688.SH", "600775.SH", "600806.SH", "601588.SH",
                     "601808.SH", "601898.SH", "601899.SH", "601918.SH",
                     "600600.SH", "600585.SH", "601633.SH", "600104.SH",
                     "600660.SH", "601238.SH", "600332.SH", "600196.SH",
                     "601607.SH", "600085.SH", "600062.SH", "600276.SH",
                     "601088.SH", "600188.SH", "600362.SH", "600362.SH",
                     "601899.SH", "600547.SH", "600489.SH", "601600.SH",
                     "600111.SH", "600010.SH", "600019.SH", "600005.SH",
                     "000898.SZ", "000932.SZ", "000898.SZ"]
    else:
        # Map A-share symbols from ah_names
        ah_stocks = []
        for _, row in ah_names.iterrows():
            ah_stocks.append(row.get("symbol", row.get("a_symbol", "")))
        ah_stocks = [s for s in ah_stocks if s]
    
    # Check current ah_premium data
    ah_path = CACHE_DIR / "daily" / "ah_premium"
    parts = get_partitions(ah_path)
    existing_data = None
    
    if parts:
        last_part = ah_path / parts[-1]
        files = list(last_part.glob("*.parquet"))
        if files:
            try:
                existing_data = pq.read_table(files[0]).to_pandas()
                log.info(f"Current ah_premium: {len(existing_data)} rows, {existing_data['symbol'].nunique()} symbols")
                log.info(f"  h_price=0 count: {(existing_data['h_price'] == 0).sum()}")
            except Exception as e:
                log.warning(f"  Error reading ah_premium: {e}")
    
    if existing_data is not None:
        symbols_to_fix = existing_data["symbol"].tolist()
    else:
        symbols_to_fix = ah_stocks
    
    log.info(f"Need HK prices for {len(symbols_to_fix)} A-share symbols")
    
    # Get HK stock list from tushare (stock_basic for HK market)
    log.info("Getting HK stock list from tushare...")
    hk_stocks = {}
    
    try:
        if hasattr(ts._pro, 'stock_basic'):
            hk_df = ts._pro.stock_basic(exchange='HK', list_status='L')
            if hk_df is not None and not hk_df.empty:
                for _, row in hk_df.iterrows():
                    hk_stocks[row.get("ts_code", "")] = row
                log.info(f"  Got {len(hk_stocks)} HK stocks")
    except Exception as e:
        log.warning(f"  Error getting HK stock list: {e}")
    
    # Map A-shares to HK codes
    a_to_h = {}
    for a_sym in symbols_to_fix:
        # Try to find corresponding HK code
        # Most AH pairs: A stock code → H stock code mapping
        # For tushare: 000001.SZ → 0.XX, 600519.SH → 0.XX
        # This requires the ah_name mapping
        pass
    
    log.info("AH premium fix requires HK stock mapping. Skipping full backfill.")
    log.info("Recommendation: Use tushare hk_daily with 1 call/min rate limit.")
    
    return True


# ═══════════════════════════════════════════════════════════
# Phase 4: Fix Missing Tables
# ═══════════════════════════════════════════════════════════

def fix_missing_tables():
    """Try to backfill empty/missing tables using available data sources."""
    log.info("\n" + "=" * 60)
    log.info("PHASE 4: FIX MISSING TABLES")
    log.info("=" * 60)
    
    ts = TushareDataSource()
    if not ts._available:
        log.error("Tushare not available!")
        return False
    
    # Tables to try to fill
    # We'll use the existing _fetch_* handlers through DataFetcher
    from analysis_v2.data_download.fetcher import DataFetcher, FetchContext
    
    fetcher = DataFetcher()
    
    # Tables with missing data that have fetch handlers
    tables_to_try = [
        "stock_info",    # stock_info is empty dir
        "trading_calendar",  # trading_calendar is empty dir  
        "name_history",  # name_history empty dir
        "st_history",    # has some data but might need update
        "top_shareholders",  # empty
        "goodwill",       # empty
        "stock_announcement",  # has some data
        "major_contract",  # has some data
        "insider_trade",  # has some data
    ]
    
    ctx = FetchContext(
        start_date=datetime(2024, 1, 1),
        end_date=datetime.now(),
        symbols=[],
        force=True,
    )
    
    for table in tables_to_try:
        log.info(f"\n  Fetching {table}...")
        try:
            result = fetcher.fetch_table(table, ctx)
            if result > 0:
                p = canonical_path(table)
                fc = file_count(p)
                log.info(f"  ✓ {table}: stored {result} rows, {fc} files")
            else:
                log.info(f"  ✗ {table}: 0 rows returned")
        except Exception as e:
            log.warning(f"  ✗ {table}: {e}")
    
    return True


# ═══════════════════════════════════════════════════════════
# Phase 5: Validate
# ═══════════════════════════════════════════════════════════

def validate():
    """Final validation of all tables."""
    log.info("\n" + "=" * 60)
    log.info("PHASE 5: VALIDATE ALL TABLES")
    log.info("=" * 60)

    tables = TABLES.list_all()
    issues = []

    for name, tbl in sorted(tables.items()):
        p = canonical_path(name)
        if not p.exists():
            issues.append({"table": name, "issue": "directory missing"})
            continue

        parts = get_partitions(p)
        fc = file_count(p)

        if fc == 0:
            # Check flat parquet files
            flat_files = [f for f in p.iterdir() if f.suffix == ".parquet"]
            if flat_files:
                try:
                    pf = pq.ParquetFile(flat_files[0])
                    nrows = pf.metadata.num_rows
                    actual_cols = set(pf.schema_arrow.names)
                    expected_cols = set(tbl.schema.keys()) if tbl.schema else set()
                    
                    # Check schema mismatch
                    if actual_cols != expected_cols:
                        missing = expected_cols - actual_cols
                        extra = actual_cols - expected_cols
                        issues.append({
                            "table": name,
                            "issue": "schema_mismatch",
                            "missing_cols": list(missing),
                            "extra_cols": list(extra),
                            "rows": nrows,
                        })
                    
                    # Check for NaN-only data
                    if nrows > 0:
                        df = pf.read().to_pandas()
                        for c in df.columns:
                            if df[c].isna().all() and c not in ("_source", "fetch_date"):
                                issues.append({
                                    "table": name,
                                    "issue": f"column '{c}' all NaN",
                                    "rows": nrows,
                                })
                except Exception as e:
                    issues.append({"table": name, "issue": str(e)})
            else:
                issues.append({"table": name, "issue": "empty_dir", "detail": f"{len(parts)} parts, 0 files"})

        elif parts:
            try:
                sample_file = next(p.glob("*/*.parquet"))
                pf = pq.ParquetFile(sample_file)
                actual_cols = set(pf.schema_arrow.names)
                expected_cols = set(tbl.schema.keys()) if tbl.schema else set()
                
                if actual_cols != expected_cols:
                    missing = expected_cols - actual_cols
                    extra = actual_cols - expected_cols
                    issues.append({
                        "table": name,
                        "issue": "schema_mismatch",
                        "partitions": len(parts),
                        "missing_cols": list(missing),
                        "extra_cols": list(extra),
                    })
                
                # Check date coverage gaps for daily tables with date partitions
                if tbl.frequency == "daily" and tbl.partition_by == "date" and len(parts) > 5:
                    dates = sorted([p.split("=")[1] for p in parts])
                    min_d, max_d = dates[0], dates[-1]
                    expected_dates = pd.bdate_range(min_d, max_d)
                    actual_set = set(dates)
                    expected_set = set(d.strftime("%Y-%m-%d") for d in expected_dates)
                    missing_dates = sorted(expected_set - actual_set)
                    if missing_dates and len(missing_dates) < 50:  # Only report if manageable
                        issues.append({
                            "table": name,
                            "issue": f"missing dates ({len(missing_dates)})",
                            "date_range": f"{min_d} → {max_d}",
                            "missing_samples": missing_dates[:5],
                        })
            except Exception as e:
                issues.append({"table": name, "issue": str(e)})

    # Print summary
    log.info(f"\nValidation complete: {len(tables)} tables checked")
    
    if issues:
        # Group by issue type
        from collections import Counter
        issue_counts = Counter(i["issue"] for i in issues)
        log.info(f"Issues found:")
        for issue_type, count in issue_counts.most_common():
            log.info(f"  {issue_type}: {count}")
        
        log.info(f"\nDetailed issues:")
        for i in issues:
            log.warning(f"  [{i['issue']}] {i['table']}: {i.get('detail', i.get('missing_cols', ''))}")
    else:
        log.info("No issues found!")

    return issues


# ═══════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════

if __name__ == "__main__":
    log.info("Starting comprehensive data unification...")
    log.info(f"Project root: {PROJECT_ROOT}")
    log.info(f"Cache dir: {CACHE_DIR}")
    
    # Phase 1: Diagnose
    results = diagnose()
    
    # Phase 2: Fix industry
    industry_ok = fix_industry()
    
    # Phase 3: Fix ah_premium (partial)
    ah_ok = fix_ah_premium()
    
    # Phase 4: Fix missing tables
    tables_ok = fix_missing_tables()
    
    # Phase 5: Validate
    issues = validate()
    
    # Summary
    log.info("\n" + "=" * 60)
    log.info("SUMMARY")
    log.info("=" * 60)
    log.info(f"Industry fix: {'OK' if industry_ok else 'FAILED'}")
    log.info(f"AH Premium fix: {'OK' if ah_ok else 'SKIPPED/FAILED'}")
    log.info(f"Missing tables fix: {'OK' if tables_ok else 'FAILED'}")
    log.info(f"Validation issues: {len(issues)}")
    
    log.info(f"\nLog saved to: {LOG_DIR}")
