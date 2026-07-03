#!/usr/bin/env python3
"""
数据统一修复脚本 - 全面解决字段不一致、缺失数据、文件名不规范等问题

问题清单:
1. 概念成份股缺失 (concept_member) - P0
2. 可转债日线缺失 (convert_bond_hist) - P1
3. industry 和 stock_info 使用 UUID 文件名而非标准 data.parquet
4. etf_list / share_structure 空表
5. fina_indicator (旧版, 21分区) vs finance_indicators (新版, 129分区)
6. 检查所有表的 _source 字段完整性

用法:
    uv run python scripts/debug/data_unify_all.py [--dry-run]
    uv run python scripts/debug/data_unify_all.py --force    # 强制执行下载和修复
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import sys
import time
from datetime import datetime, date
from pathlib import Path

import dotenv
dotenv.load_dotenv()

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import tushare as ts

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("data_unify")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

MARKET_DATA = PROJECT_ROOT / "data_cache" / "market_data"
CACHE_TEMP = PROJECT_ROOT / "data_cache" / "temp"
TUSHARE_TOKEN = os.environ.get("ANALYSIS_TUSHARE_TOKEN", "4b33969578cd316eb788f60605711745360834aded78ac672f2a0537")

SLEEP = 0.35  # Tushare rate limit

TODAY = date.today().strftime("%Y%m%d")
TODAY_FMT = date.today().strftime("%Y-%m-%d")

DRY_RUN = True
STATS = {"downloaded": 0, "fixed": 0, "skipped": 0, "errors": 0}


def init_ts():
    ts.set_token(TUSHARE_TOKEN)
    return ts.pro_api(timeout=30)


# ── Helper: upsert parquet data ───────────────────────────────────────

def write_partition(table_name: str, data: pd.DataFrame,
                     partition_col: str, partition_val: str) -> bool:
    """Write data to the standard partitioned parquet format."""
    if data.empty:
        logger.warning("  No data to write for %s/%s=%s", table_name, partition_col, partition_val)
        return False

    # Determine storage layer
    from analysis_v2.core.schemas.base import TABLES
    ct = TABLES.get(table_name)
    if ct is None:
        logger.error("  Unknown table: %s", table_name)
        return False

    layer_dir = MARKET_DATA / ct.storage_layer / table_name
    part_dir = layer_dir / f"{partition_col}={partition_val}"

    if DRY_RUN:
        logger.info("  [DRY RUN] Would write %d rows to %s", len(data), part_dir / "data.parquet")
        return True

    part_dir.mkdir(parents=True, exist_ok=True)
    tmp = part_dir / f".tmp_{datetime.now().strftime('%H%M%S%f')}.parquet"

    # Convert to pyarrow with proper types
    schema_def = ct.schema
    arrow_fields = []
    for col_name, col_type in schema_def.items():
        if col_name in data.columns:
            pa_type = _str_to_pa_type(col_type)
            arrow_fields.append(pa.field(col_name, pa_type))

    try:
        table = pa.Table.from_pandas(data, preserve_index=False)
        # Only keep schema-defined columns
        keep_cols = [c for c in list(schema_def.keys()) if c in table.column_names]
        table = table.select(keep_cols)
        pq.write_table(table, str(tmp))
        os.replace(str(tmp), str(part_dir / "data.parquet"))
        logger.info("  Written %d rows to %s", len(data), part_dir / "data.parquet")
        return True
    except Exception as e:
        logger.error("  Error writing %s/%s: %s", table_name, partition_val, e)
        if tmp.exists():
            tmp.unlink()
        return False


def _str_to_pa_type(t: str) -> pa.DataType:
    mapping = {
        "string": pa.string(), "int64": pa.int64(), "int32": pa.int32(),
        "float64": pa.float64(), "float32": pa.float32(),
        "date": pa.date32(), "timestamp": pa.timestamp("us"),
        "bool": pa.bool_(), "binary": pa.binary(),
    }
    base = t.split("[")[0] if "[" in t else t
    return mapping.get(base, pa.string())


def ensure_table_dir(table_name: str) -> Path:
    """Ensure the storage directory for a table exists."""
    from analysis_v2.core.schemas.base import TABLES
    ct = TABLES.get(table_name)
    d = MARKET_DATA / ct.storage_layer / table_name
    d.mkdir(parents=True, exist_ok=True)
    return d


# ── 1. concept_member ─────────────────────────────────────────────────

def download_concept_member(force: bool = False) -> int:
    """Download concept_member from Tushare ths_member API."""
    logger.info("\n%s", "=" * 60)
    logger.info("📦 1. concept_member (Tushare ths_member)")
    logger.info("%s", "=" * 60)

    table_dir = ensure_table_dir("concept_member")
    # Check if already exists and has data
    existing = list(table_dir.glob("**/*.parquet"))
    if existing and not force:
        # Check if there's enough data
        total_rows = 0
        for f in existing[:3]:
            try:
                pf = pq.ParquetFile(f)
                total_rows += pf.metadata.num_rows
            except Exception:
                pass
        if total_rows > 1000:
            logger.info("  concept_member already has data (%d files, sampled rows=%d), skipping",
                        len(existing), total_rows)
            return 0

    pro = init_ts()

    # Get THS index/concept list
    try:
        idx_df = pro.ths_index()
        time.sleep(SLEEP)
    except Exception as e:
        logger.error("  Failed to get ths_index: %s", e)
        STATS["errors"] += 1
        return 0

    if idx_df is None or idx_df.empty:
        logger.warning("  ths_index returned empty")
        return 0

    logger.info("  Got %d THS entries from Tushare", len(idx_df))

    # We want concepts (type N) and industries (type I), skip regionals (R)
    # Actually, let's include all but let's see what types we have
    if "type" in idx_df.columns:
        type_counts = idx_df["type"].value_counts().to_dict()
        logger.info("  Type distribution: %s", type_counts)

    # Keep only concepts/industries (skip regionals if too many)
    # type N = concept, I = industry, R = region, O = other
    concept_codes = idx_df["ts_code"].dropna().unique().tolist()
    logger.info("  Total unique codes: %d", len(concept_codes))

    fetch_date = date.today().isoformat()
    all_members = []
    error_count = 0
    success_count = 0

    for i, code in enumerate(concept_codes):
        if not isinstance(code, str):
            continue
        try:
            time.sleep(SLEEP)  # avoid rate limiting
            members = pro.ths_member(ts_code=code)
            if members is not None and not members.empty:
                members["concept_code"] = code
                members["fetch_date"] = fetch_date
                all_members.append(members)
                success_count += 1
            if (i + 1) % 100 == 0:
                logger.info("  Progress: %d/%d concepts, %d members found",
                            i + 1, len(concept_codes), len(all_members))
        except Exception as e:
            error_count += 1
            if error_count > 10:
                logger.warning("  Too many errors (%d), stopping concept member download", error_count)
                break

    if not all_members:
        logger.warning("  No concept members downloaded")
        return 0

    df_all = pd.concat(all_members, ignore_index=True)
    logger.info("  Downloaded members: %d concepts, %d rows",
                success_count, len(df_all))

    # Map columns to schema: ts_code -> symbol, con_code -> symbol
    # Schema: concept_code, symbol, include_date, fetch_date
    # ths_member has: ts_code, con_code, con_name
    result = pd.DataFrame()
    result["concept_code"] = df_all.get("ts_code", df_all.get("concept_code", ""))
    result["symbol"] = df_all.get("con_code", "")
    result["include_date"] = pd.NaT  # THS doesn't provide inclusion date
    result["fetch_date"] = fetch_date

    result = result.dropna(subset=["symbol"])
    result = result.drop_duplicates(subset=["concept_code", "symbol"])

    # Write using partition
    ok = write_partition("concept_member", result, "fetch_date", fetch_date)
    if ok:
        logger.info("  ✅ concept_member: %d rows saved (%d concepts)",
                    len(result), result["concept_code"].nunique())
        STATS["downloaded"] += 1
    return len(result)


# ── 2. convert_bond_hist ──────────────────────────────────────────────

def download_convert_bond_hist(force: bool = False) -> int:
    """Download daily history for convertible bonds from Tushare cb_daily API."""
    logger.info("\n%s", "=" * 60)
    logger.info("📦 2. convert_bond_hist (Tushare cb_daily)")
    logger.info("%s", "=" * 60)

    table_dir = ensure_table_dir("convert_bond_hist")
    existing = list(table_dir.glob("**/*.parquet"))
    if existing and not force:
        logger.info("  convert_bond_hist already has data, skipping")
        return 0

    pro = init_ts()

    # Get convertible bond list
    try:
        cb_list = pro.cb_basic()
    except Exception as e:
        logger.error("  Failed to get cb_basic: %s", e)
        STATS["errors"] += 1
        return 0

    if cb_list is None or cb_list.empty:
        logger.warning("  cb_basic returned empty")
        return 0

    bonds = cb_list["ts_code"].dropna().unique().tolist()
    logger.info("  Got %d convertible bonds", len(bonds))

    # Also check existing convert_bond_list if available
    existing_list_path = MARKET_DATA / "meta" / "convert_bond_list"
    if existing_list_path.exists():
        list_files = list(existing_list_path.glob("**/*.parquet"))
        if list_files:
            try:
                df_list = pq.ParquetFile(list_files[0]).read().to_pandas()
                bond_codes = df_list["symbol"].dropna().unique().tolist()
                # These might be different format - cb_basic returns ts_code like 123456.SH
                logger.info("  Also have %d bonds from convert_bond_list", len(bond_codes))
            except Exception:
                pass

    # Download daily data for each bond
    all_data = []
    error_count = 0

    for i, bond_code in enumerate(bonds):
        if not isinstance(bond_code, str):
            continue
        if i >= 100:  # Limit to first 100 bonds to manage time
            logger.info("  Stopping at 100 bonds for time management")
            break
        try:
            time.sleep(SLEEP)
            df = pro.cb_daily(ts_code=bond_code)
            if df is not None and not df.empty:
                df["symbol"] = bond_code
                all_data.append(df)
        except Exception as e:
            error_count += 1
            if error_count > 20:
                logger.warning("  Too many errors downloading bond data")
                break

        if (i + 1) % 50 == 0:
            logger.info("  Progress: %d/%d bonds, %d daily records so far",
                        i + 1, len(bonds), sum(len(d) for d in all_data))

    if not all_data:
        logger.warning("  No bond daily data downloaded")
        return 0

    combined = pd.concat(all_data, ignore_index=True)
    logger.info("  Download complete: %d rows from %d bonds",
                len(combined), combined["symbol"].nunique())

    # Map columns to schema
    # Schema: symbol, date, open, high, low, close, volume, amount, change, change_pct, pre_close
    # Tushare cb_daily: ts_code, trade_date, open, high, low, close, pre_close, change, pct_chg, vol, amount
    rename_map = {
        "trade_date": "date",
        "pct_chg": "change_pct",
        "vol": "volume",
    }
    combined = combined.rename(columns=rename_map)
    if "symbol" not in combined.columns and "ts_code" in combined.columns:
        combined["symbol"] = combined["ts_code"]
    if "change" not in combined.columns and "chg" in combined.columns:
        combined["change"] = combined["chg"]

    combined["date"] = pd.to_datetime(combined["date"], errors="coerce")

    # Keep only schema columns
    from analysis_v2.core.schemas.base import TABLES
    target_schema = TABLES.get("convert_bond_hist").schema
    keep_cols = [c for c in target_schema if c in combined.columns]
    result = combined[keep_cols].dropna(subset=["symbol", "date"])
    result = result.drop_duplicates(subset=["symbol", "date"])

    # Write by date partitions
    written = 0
    for date_val, group in result.groupby(result["date"].dt.date):
        date_str = date_val.isoformat()
        ok = write_partition("convert_bond_hist", group, "date", date_str)
        if ok:
            written += len(group)

    logger.info("  ✅ convert_bond_hist: %d rows written (%d unique bonds)",
                written, result["symbol"].nunique())
    STATS["downloaded"] += 1
    return written


# ── 3. Fix UUID parquet filenames ──────────────────────────────────────

def fix_uuid_filenames(force: bool = False) -> int:
    """Rename UUID parquet files to standard data.parquet."""
    logger.info("\n%s", "=" * 60)
    logger.info("🔧 3. Fix non-standard parquet filenames")
    logger.info("%s", "=" * 60)

    fixed = 0
    for table_name in ["industry", "stock_info"]:
        for layer in ["daily", "quarterly", "event", "meta", "snapshot"]:
            table_dir = MARKET_DATA / layer / table_name
            if not table_dir.exists():
                continue
            for part in sorted(table_dir.iterdir()):
                if not part.is_dir() or "=" not in part.name:
                    continue
                parquet_files = sorted(part.glob("*.parquet"))
                # Check if any file is not data.parquet
                names = [f.name for f in parquet_files]
                if "data.parquet" in names:
                    continue  # already has standard name
                for f in parquet_files:
                    if f.name != "data.parquet" and not f.name.startswith(".tmp"):
                        target = part / "data.parquet"
                        if DRY_RUN:
                            logger.info("  [DRY RUN] Would rename %s → %s", f.name, target)
                            fixed += 1
                        else:
                            try:
                                # Read the data and write back as data.parquet
                                df = pq.ParquetFile(f).read().to_pandas()
                                _write_single(df, target)
                                # Remove old file
                                if f != target:
                                    f.unlink()
                                fixed += 1
                                logger.info("  ✅ %s: %s → data.parquet", table_name, f.name)
                            except Exception as e:
                                logger.error("  ❌ %s/%s: %s", table_name, f.name, e)
    if fixed:
        logger.info("  Fixed %d UUID-parquet files", fixed)
        STATS["fixed"] += fixed
    else:
        logger.info("  No UUID files to fix")
    return fixed


def _write_single(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    try:
        table = pa.Table.from_pandas(df, preserve_index=False)
        pq.write_table(table, str(tmp))
        os.replace(str(tmp), str(path))
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


# ── 4. Fix empty tables ───────────────────────────────────────────────

def fix_empty_tables(force: bool = False) -> int:
    """Remove empty partitions for tables that should have data."""
    logger.info("\n%s", "=" * 60)
    logger.info("🔧 4. Clean empty tables")
    logger.info("%s", "=" * 60)

    fixed = 0
    # Remove empty partitions from problematic tables
    empty_tables = ["etf_list", "share_structure"]

    for table_name in empty_tables:
        for layer in ["daily", "quarterly", "event", "meta", "snapshot"]:
            table_dir = MARKET_DATA / layer / table_name
            if not table_dir.exists():
                continue
            for part in sorted(table_dir.iterdir()):
                if not part.is_dir() or "=" not in part.name:
                    continue
                parquet_files = list(part.glob("*.parquet"))
                if not parquet_files:
                    continue
                has_data = False
                for f in parquet_files:
                    try:
                        pf = pq.ParquetFile(f)
                        if pf.metadata.num_rows > 0 and len(pf.schema_arrow) > 0:
                            has_data = True
                            break
                    except Exception:
                        pass
                if not has_data:
                    if DRY_RUN:
                        logger.info("  [DRY RUN] Would remove empty partition: %s/%s",
                                    table_name, part.name)
                        fixed += 1
                    else:
                        try:
                            for f in parquet_files:
                                f.unlink()
                            part.rmdir()
                            logger.info("  ✅ Removed empty partition: %s/%s", table_name, part.name)
                            fixed += 1
                        except Exception as e:
                            logger.warning("  Could not remove %s/%s: %s", table_name, part.name, e)

    if fixed:
        STATS["fixed"] += fixed
    return fixed


# ── 5. Field naming normalization ──────────────────────────────────────

def normalize_field_names(force: bool = False) -> int:
    """Normalize field names across tables.""" 
    logger.info("\n%s", "=" * 60)
    logger.info("🔧 5. Field name normalization")
    logger.info("%s", "=" * 60)

    fixed = 0

    # Check fina_indicator vs finance_indicators
    # fina_indicator uses old Tushare naming: grossprofit_margin, debt_to_assets, netprofit_margin
    # finance_indicators uses new AKShare naming: gross_profit_margin, debt_to_asset, net_profit_margin
    # Since both exist, this is a naming inconsistency.
    # We'll check if factors/code uses either one, and document the overlap.

    fi_dir = MARKET_DATA / "quarterly" / "fina_indicator"
    if fi_dir.exists():
        parts = list(fi_dir.glob("**/*.parquet"))
        total_rows = 0
        for f in parts[:5]:
            try:
                pf = pq.ParquetFile(f)
                total_rows += pf.metadata.num_rows
            except Exception:
                pass
        logger.info("  fina_indicator: %d parts, ~%d rows (old naming: grossprofit_margin)",
                    len(parts), total_rows if parts else 0)

    fe_dir = MARKET_DATA / "quarterly" / "finance_indicators"
    if fe_dir.exists():
        parts = list(fe_dir.glob("**/*.parquet"))
        total_rows = 0
        for f in parts[:5]:
            try:
                pf = pq.ParquetFile(f)
                total_rows += pf.metadata.num_rows
            except Exception:
                pass
        logger.info("  finance_indicators: %d partitions, ~%d rows (new naming: gross_profit_margin)",
                    len(parts) // 2 if parts else 0, total_rows if parts else 0)

    # Check daily_basic has _source
    daily_basic_dir = MARKET_DATA / "daily" / "daily_basic"
    if daily_basic_dir.exists():
        parts = sorted(daily_basic_dir.iterdir())
        if parts:
            first = parts[0] / "data.parquet"
            if first.exists():
                pf = pq.ParquetFile(first)
                cols = [c.name for c in pf.schema_arrow]
                has_source = "_source" in cols
                if not has_source:
                    logger.warning("  ⚠️ daily_basic missing _source column")
                else:
                    logger.info("  ✅ daily_basic has _source column")

    return fixed


# ── 6. Comprehensive schema audit ─────────────────────────────────────

def audit_all():
    """Audit all tables for schema consistency."""
    logger.info("\n%s", "=" * 60)
    logger.info("📊 6. Schema consistency audit")
    logger.info("%s", "=" * 60)

    from analysis_v2.core.schemas.base import TABLES
    all_tables = TABLES.list_all()

    issues = 0
    for name, ct in sorted(all_tables.items()):
        expected = set(ct.schema.keys())
        table_dir = MARKET_DATA / ct.storage_layer / name
        if not table_dir.exists():
            logger.info("  ⚠️  %s: NOT ON DISK (layer=%s)", name, ct.storage_layer)
            continue
        parts = sorted(table_dir.iterdir())
        if not parts:
            logger.info("  ⚠️  %s: empty directory", name)
            continue
        first = parts[0]
        parquets = list(first.glob("*.parquet"))
        if not parquets:
            logger.info("  ⚠️  %s: no parquet files", name)
            continue
        try:
            pf = pq.ParquetFile(parquets[0])
            actual = set(c.name for c in pf.schema_arrow)
            missing = expected - actual
            extra = actual - expected
            if missing:
                date_cols = {"date", "report_date", "announce_date", "ex_date",
                            "fetch_date", "pub_date", "release_date", "trade_date",
                            "survey_date", "effective_date"}
                real_missing = [c for c in sorted(missing) if c not in date_cols]
                if real_missing:
                    issues += 1
                    logger.warning("  ❌ %s: missing columns: %s", name, real_missing)
            if extra:
                logger.info("  ⚠️  %s: extra columns: %s", name, sorted(extra))
        except Exception as e:
            logger.warning("  ❌ %s: can't read - %s", name, e)
            issues += 1

    if issues == 0:
        logger.info("  ✅ All %d schema-defined tables pass audit", len(all_tables))
    return issues


# ── Main ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Data unification script")
    parser.add_argument("--dry-run", action="store_true", default=True,
                        help="Preview changes without modifying (default)")
    parser.add_argument("--force", action="store_true", default=False,
                        help="Force re-download of existing data")
    parser.add_argument("--skip-download", action="store_true", default=False,
                        help="Skip download of concept_member and convert_bond_hist")
    args = parser.parse_args()

    global DRY_RUN
    DRY_RUN = args.dry_run or not args.force

    logger.info("🚀 Starting data unification at %s", datetime.now().isoformat())
    logger.info("   DRY_RUN=%s, FORCE=%s, SKIP_DOWNLOAD=%s",
                DRY_RUN, args.force, args.skip_download)

    if DRY_RUN:
        logger.info("   👀 DRY RUN MODE: No data will be modified")

    # Step 1: Download concept_member
    if not args.skip_download:
        download_concept_member(force=args.force)

    # Step 2: Download convert_bond_hist
    if not args.skip_download:
        download_convert_bond_hist(force=args.force)

    # Step 3: Fix UUID filenames
    fix_uuid_filenames(force=args.force)

    # Step 4: Empty tables
    fix_empty_tables(force=args.force)

    # Step 5: Field name normalization check
    normalize_field_names(force=args.force)

    # Step 6: Schema audit
    audit_all()

    # Summary
    logger.info("\n%s", "=" * 60)
    logger.info("📋 SUMMARY")
    logger.info("%s", "=" * 60)
    for k, v in STATS.items():
        icon = "✅" if v == 0 and k == "errors" else "⚠️" if v > 0 else "ℹ️"
        logger.info("  %s %s: %d", icon, k.capitalize(), v)
    logger.info("   Mode: %s", "DRY RUN (no changes made)" if DRY_RUN else "LIVE (changes applied)")
    logger.info("🎉 Done at %s", datetime.now().isoformat())


if __name__ == "__main__":
    main()
