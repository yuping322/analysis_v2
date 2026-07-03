#!/usr/bin/env python3
"""
数据统一化脚本 — 修复数据一致性、补齐缺失字段、标准化格式.

发现的问题（来源于 audit_all_data.py）：
1. finance_indicators: 仅 19/31 列 (缺 ebit, ebitda, equity_multiplier 等 12 列)
2. financial_balance: 仅 24/49 列 (缺 accounts_payable, goodwill 等 25 列)
3. financial_cashflow: 仅 10/22 列 (缺 capex, free_cash_flow 等 12 列)
4. 部分表存在多格式 symbol (digit_only, dot_sh, dot_sz, prefix_na 混合使用)
5. _source 列值含有 'None'/'nan' 字符串而非 null
6. 缺少 25 张关键数据表 (daily_basic, stk_limit_price 等)
7. 部分数据集过薄 (< 100 行)

使用方法:
    # 全部修复 (不含 tushare 下载)
    python3 scripts/debug/data_unify.py

    # 仅补齐财务表字段 (需要 tushare, ~40 分钟)
    python3 scripts/debug/data_unify.py --phase financial

    # 仅补下载缺失表
    python3 scripts/debug/data_unify.py --phase missing_tables

    # 仅修复 symbol 格式
    python3 scripts/debug/data_unify.py --phase symbols

    # 仅修复 _source 列
    python3 scripts/debug/data_unify.py --phase source_col

    # 全部
    python3 scripts/debug/data_unify.py --phase all
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import sys
import time
from datetime import datetime, date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pyarrow.dataset as ds

# Set up project root
_PROJECT_ROOT = Path(__file__).parent.parent.parent
os.chdir(str(_PROJECT_ROOT))
sys.path.insert(0, str(_PROJECT_ROOT))

from analysis_v2.core.config import (
    MARKET_DATA_DIR,
    TUSHARE_TOKEN,
    ALL_SYMBOLS_FILE,
)
from analysis_v2.core.schemas import get_table_schema, list_tables, TABLES
from analysis_v2.data_download.normalizers import DataNormalizer, _to_storage_symbol

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("data_unify")

BACKUP_DIR = _PROJECT_ROOT / "data_cache" / "data_unify_backup"
MARKET_DATA = MARKET_DATA_DIR

# ======================================================================
# Phase 0: Helper functions
# ======================================================================

def _backup_path(abspath: str) -> Path:
    rel = Path(abspath).relative_to(_PROJECT_ROOT)
    return BACKUP_DIR / str(rel).replace("/", "_")


def _backup_dir(table_dir: str | Path) -> None:
    """Backup entire table directory as tar."""
    table_dir = Path(table_dir)
    if not table_dir.exists():
        return
    bak = _backup_path(str(table_dir))
    if bak.with_suffix(".tar").exists():
        return
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    tar_path = bak.with_suffix(".tar")
    import tarfile
    with tarfile.open(tar_path, "w") as tar:
        tar.add(table_dir, arcname=table_dir.name)
    logger.info("  Backed up %s -> %s", table_dir.name, tar_path)


def _type_mapping(t: str) -> pa.DataType:
    mapping = {
        "string": pa.string(),
        "date": pa.date32(),
        "float64": pa.float64(),
        "int64": pa.int64(),
        "bool": pa.bool_(),
        "timestamp[ns]": pa.timestamp("ns"),
        "timestamp[us]": pa.timestamp("us"),
        "timestamp[ms]": pa.timestamp("ms"),
    }
    return mapping.get(t, pa.string())


def _load_full_symbol_set() -> list[str]:
    """Load full stock symbol list from stock_info or symbols file."""
    # Try from stock_info parquet
    stock_info_dir = MARKET_DATA / "meta" / "stock_info"
    if stock_info_dir.exists():
        try:
            d = ds.dataset(str(stock_info_dir), format="parquet")
            df = d.to_table().to_pandas()
            if "symbol" in df.columns:
                symbols = sorted(df["symbol"].dropna().unique())
                if len(symbols) > 1000:
                    logger.info("  Loaded %d symbols from stock_info", len(symbols))
                    return symbols
        except Exception as e:
            logger.debug("stock_info load failed: %s", e)
    # Fallback: scan symbols file
    if ALL_SYMBOLS_FILE.exists():
        symbols = [s.strip() for s in ALL_SYMBOLS_FILE.read_text().splitlines() if s.strip()]
        if symbols:
            logger.info("  Loaded %d symbols from ALL_SYMBOLS_FILE", len(symbols))
            return symbols
    # Fallback: scan market_data for distinct symbols
    logger.warning("  No symbol list found, will use default A-share list")
    return []


def _count_rows(path: str | Path) -> int:
    """Fast row count for parquet dataset."""
    try:
        d = ds.dataset(str(path), format="parquet")
        return d.count_rows()
    except Exception:
        return -1


def _read_all(table_name: str, storage_layer: str) -> pd.DataFrame | None:
    """Read entire table into DataFrame."""
    table_dir = MARKET_DATA / storage_layer / table_name
    if not table_dir.exists():
        return None
    try:
        d = ds.dataset(str(table_dir), format="parquet")
        return d.to_table().to_pandas()
    except Exception:
        return None


def _delete_partition(table_name: str, storage_layer: str, partition_col: str, part_value: str) -> bool:
    """Delete a single partition directory."""
    part_dir = MARKET_DATA / storage_layer / table_name / f"{partition_col}={part_value}"
    if not part_dir.exists():
        return False
    shutil.rmtree(part_dir)
    return True


# ======================================================================
# Phase 1: Re-download financial tables with FULL columns from tushare
# ======================================================================

FINANCIAL_TABLES = [
    ("finance_indicators", "quarterly"),
    ("financial_balance", "quarterly"),
    ("financial_cashflow", "quarterly"),
]


def _get_existing_symbols(table_name: str, storage_layer: str) -> set[str]:
    """Get distinct symbols from existing parquet data."""
    table_dir = MARKET_DATA / storage_layer / table_name
    if not table_dir.exists():
        return set()
    try:
        d = ds.dataset(str(table_dir), format="parquet")
        df = d.to_table(columns=["symbol"]).to_pandas()
        return set(df["symbol"].dropna().unique())
    except Exception:
        return set()


def _get_tushare_pro():
    import tushare as ts
    ts.set_token(TUSHARE_TOKEN)
    return ts.pro_api(timeout=30)


def _ts_normalize(sym: str) -> str:
    """Normalize any symbol format for tushare API (e.g., '000001.sz' -> '000001.SZ')."""
    sym = str(sym).strip()
    if "." in sym:
        code, suffix = sym.rsplit(".", 1)
        return f"{code.zfill(6)}.{suffix.upper()}"
    # Prefix format: sz000001, SZ000001
    if sym.upper().startswith(("SZ", "SH", "BJ")):
        code = sym[2:].zfill(6)
        suffix = sym[:2].upper()
        return f"{code}.{suffix}"
    # Pure digit: 000001
    if sym.isdigit():
        code = sym.zfill(6)
        if code.startswith(("0", "3")):
            return f"{code}.SZ"
        if code.startswith("6"):
            return f"{code}.SH"
        if code.startswith(("4", "8", "9")):
            return f"{code}.BJ"
        return f"{code}.SZ"
    return sym.upper()


_ts_rate_last: float = 0.0

def _ts_rate_limit(interval: float = 0.35):
    global _ts_rate_last
    now = time.time()
    wait = interval - (now - _ts_rate_last)
    if wait > 0:
        time.sleep(wait)
    _ts_rate_last = time.time()


def phase1_financial_backfill(financial_tables: list[tuple[str, str]] | None = None,
                              min_symbols: int = 50) -> int:
    """Re-download financial tables with full columns.

    Strategy: For each table, read existing symbols, then call tushare per-symbol.
    Uses StoreManager.upsert_write which properly merges new data (with full columns)
    into existing partitions via dedup with keep='last'.

    Returns total new rows written.
    """
    if financial_tables is None:
        financial_tables = FINANCIAL_TABLES

    from analysis_v2.data_download.fetcher import DataFetcher
    from analysis_v2.data_download.normalizers import DataNormalizer
    from analysis_v2.core.store import StoreManager

    normalizer = DataNormalizer()
    store = StoreManager(str(MARKET_DATA), table_registry=TABLES)

    symbols = _load_full_symbol_set()
    if not symbols:
        logger.error("No symbol list available!")
        return 0

    total_rows = 0
    pro = _get_tushare_pro()

    for table_name, storage_layer in financial_tables:
        ct = get_table_schema(table_name)
        if ct is None:
            logger.warning("  No schema for %s, skipping", table_name)
            continue

        # Get existing symbols to minimize API calls
        existing_symbols = _get_existing_symbols(table_name, storage_layer)
        # Normalize both symbol sets to dot format for intersection
        normalized_symbols = set()
        for s in symbols:
            ns = _norm_sym_to_dot(s)
            if ns:
                normalized_symbols.add(ns)
        normalized_existing = set()
        for s in existing_symbols:
            ns = _norm_sym_to_dot(s)
            if ns:
                normalized_existing.add(ns)
        if existing_symbols and normalized_symbols:
            # Only re-download symbols that exist (they need the additional columns)
            match = normalized_existing & normalized_symbols
            target_symbols = sorted(match)
            logger.info("  %s: %d existing -> %d normalized -> %d matched (of %d in symbol set)",
                       table_name, len(existing_symbols), len(normalized_existing), len(match), len(normalized_symbols))
            need_fresh = len(existing_symbols) - len(match)
            if need_fresh > 0:
                logger.info("  %s: %d symbols without stock_info record (skipped)", table_name, need_fresh)
        else:
            # No existing symbols or empty normalized sets
            if not existing_symbols:
                # No existing data - download all available symbols (first time)
                target_symbols = sorted(normalized_symbols) if normalized_symbols else symbols
                logger.info("  %s: %d symbols (fresh download)", table_name, len(target_symbols))
            else:
                target_symbols = []
                logger.info("  %s: all %d symbols have no stock_info match (skipped)", table_name, len(existing_symbols))

        if not target_symbols:
            logger.info("  %s: no symbols to download", table_name)
            continue

        # Batch accumulation: collect data per partition, write once at end
        # This avoids 288K individual I/O operations (per-symbol, per-partition)
        written = 0
        errors = 0
        total_symbols = len(target_symbols)
        batch_size = 200  # Print progress every N symbols
        partition_data: dict[str, pd.DataFrame] = {}  # pv -> accumulated dataframe

        for i, sym in enumerate(target_symbols):
            _ts_rate_limit(0.3)
            
            try:
                ts_sym = _ts_normalize(sym)

                if table_name == "finance_indicators":
                    raw = pro.fina_indicator(ts_code=ts_sym)
                elif table_name == "financial_balance":
                    raw = pro.balancesheet(ts_code=ts_sym)
                elif table_name == "financial_cashflow":
                    raw = pro.cashflow(ts_code=ts_sym)
                elif table_name == "financial_income":
                    raw = pro.income(ts_code=ts_sym)
                else:
                    logger.warning("  Unknown financial table: %s", table_name)
                    continue

                if raw is None or raw.empty:
                    continue

                normalized = normalizer.normalize(table_name, raw, {"symbol": sym})
                if normalized.empty:
                    continue

                # Accumulate per partition
                if ct.partition_by and ct.partition_by in normalized.columns:
                    for pv in normalized[ct.partition_by].unique():
                        if pd.isna(pv):
                            continue
                        str_pv = pv.strftime("%Y-%m-%d") if isinstance(pv, (datetime, pd.Timestamp)) else str(pv)
                        part_data = normalized[normalized[ct.partition_by] == pv]
                        if str_pv in partition_data:
                            partition_data[str_pv] = pd.concat([partition_data[str_pv], part_data], ignore_index=True)
                        else:
                            partition_data[str_pv] = part_data.copy()
                        written += len(part_data)
                else:
                    logger.debug("  Non-partitioned write for %s symbol=%s not batched", table_name, sym)
                    try:
                        store.upsert_write_meta(table_name, normalized)
                        written += len(normalized)
                    except Exception as e:
                        logger.debug("  upsert_write_meta failed for %s: %s", sym, e)
                        errors += 1

            except Exception as e:
                errors += 1
                if errors <= 5:
                    logger.debug("  %s symbol=%s: %s", table_name, sym, e)

            if (i + 1) % batch_size == 0:
                logger.info("  %s: [%d/%d] done, accumulated=%d, errors=%d",
                           table_name, i + 1, total_symbols, written, errors)

        # Write accumulated data per partition (single write per partition)
        logger.info("  Writing %d partitions for %s...", len(partition_data), table_name)
        write_errors = 0
        for str_pv, accumulated in sorted(partition_data.items()):
            try:
                result = store.upsert_write(table_name, accumulated, partition_value=str_pv)
                logger.debug("    Partition %s: %d rows", str_pv, result)
            except Exception as e:
                write_errors += 1
                logger.warning("  upsert_write failed for partition=%s: %s", str_pv, e)
        if write_errors:
            logger.warning("  %d write errors for %s", write_errors, table_name)

        logger.info("  %s: completed, total written=%d rows, errors=%d",
                   table_name, written, errors)
        total_rows += written

    return total_rows


# ======================================================================
# Phase 2: Fix symbol format inconsistencies
# ======================================================================

def _norm_sym_to_dot(sym: Any) -> str | None:
    """Normalize any symbol format to 'XXXXXX.sz' or 'XXXXXX.sh' format."""
    if sym is None or pd.isna(sym):
        return None
    sym = str(sym).strip().upper()
    
    # Already in dot format: 000001.SZ
    if "." in sym and len(sym) >= 9:
        code, suffix = sym.split(".", 1)
        return f"{code.zfill(6)}.{suffix.lower()}"
    
    # Prefix format: SZ000001, SH600000
    if sym.startswith(("SZ", "SH", "BJ")):
        prefix = sym[:2].lower()
        code = sym[2:]
        return f"{code.zfill(6)}.{prefix}"
    
    # Pure digit: 000001 or 1 -> need to determine exchange
    if sym.isdigit():
        code = sym.zfill(6)
        if code.startswith(("0", "3")):
            return f"{code}.sz"
        if code.startswith("6"):
            return f"{code}.sh"
        if code.startswith(("4", "8", "9")):
            return f"{code}.bj"
        return f"{code}.sz"
    
    return sym.lower()


def _get_symbol_exchange_map() -> dict[str, str]:
    """Build a map from digit_code -> exchange suffix (sz/sh/bj) using stock_info."""
    exchange_map = {}
    try:
        table_dir = MARKET_DATA / "meta" / "stock_info"
        if table_dir.exists():
            d = ds.dataset(str(table_dir), format="parquet")
            df = d.to_table().to_pandas()
            for _, row in df.iterrows():
                sym = str(row.get("symbol", ""))
                if "." in sym:
                    code, suffix = sym.rsplit(".", 1)
                    exchange_map[code.zfill(6)] = suffix.lower()
    except Exception:
        pass
    return exchange_map


def _normalize_symbol_column(df: pd.DataFrame, col: str = "symbol",
                              exchange_map: dict[str, str] | None = None) -> pd.DataFrame:
    """Normalize all symbols in a column to 'XXXXXX.sz' format."""
    if col not in df.columns:
        return df
    
    exchange_map = exchange_map or {}
    result = df.copy()
    
    for idx in result.index:
        sym = result.at[idx, col]
        if sym is None or pd.isna(sym):
            continue
        sym = str(sym).strip()
        
        # Check if already in dot format
        if "." in sym and len(sym) >= 9:
            parts = sym.rsplit(".", 1)
            result.at[idx, col] = parts[0].zfill(6) + "." + parts[1].lower()
            continue
        
        # Try exchange map for digit-only symbols
        if sym.isdigit():
            code = sym.zfill(6)
            suffix = exchange_map.get(code, "")
            if suffix in ("sz", "sh", "bj"):
                result.at[idx, col] = f"{code}.{suffix}"
                continue
            # Guess from prefix
            if code.startswith(("0", "3")):
                result.at[idx, col] = f"{code}.sz"
            elif code.startswith("6"):
                result.at[idx, col] = f"{code}.sh"
            elif code.startswith(("4", "8", "9")):
                result.at[idx, col] = f"{code}.bj"
            continue
        
        # Prefix format: SZ000001, sz000001
        if sym.upper().startswith(("SZ", "SH", "BJ")):
            prefix = sym[:2].lower()
            code = sym[2:].zfill(6)
            result.at[idx, col] = f"{code}.{prefix}"
    
    return result


def phase2_fix_symbol_formats() -> dict[str, dict]:
    """Fix symbol format inconsistencies across all tables.

    Converts digit_only and prefix_na symbols to dot_sz/dot_sh format.
    Uses stock_info as exchange reference.
    """
    logger.info("=" * 60)
    logger.info("Phase 2: Fix symbol format inconsistencies")
    logger.info("=" * 60)

    exchange_map = _get_symbol_exchange_map()
    logger.info("  Built exchange map for %d symbols", len(exchange_map))

    normalizer = DataNormalizer()
    results: dict[str, dict] = {}
    
    # Tables known to have mixed symbol formats from audit
    target_tables = [
        ("daily", "dragon_tiger"),
        ("daily", "fund_portfolio"),
        ("daily", "index_weight"),
        ("daily", "limit_data"),
        ("daily", "limit_down_pool"),
        ("daily", "limit_up_pool"),
        ("daily", "margin_trading"),
        ("daily", "market_spot"),
        ("daily", "money_flow"),
        ("daily", "news_sentiment_daily"),
        ("daily", "north_holdings"),
        ("daily", "stock_daily"),
        ("daily", "ah_premium"),
        ("event", "insider_trade"),
        ("event", "management_holdings"),
    ]

    for storage_layer, table_name in target_tables:
        table_dir = MARKET_DATA / storage_layer / table_name
        if not table_dir.exists():
            results[table_name] = {"status": "skipped", "reason": "no_dir"}
            continue

        # Check if table has symbol column
        ct = get_table_schema(table_name)
        if ct is None or "symbol" not in ct.schema:
            results[table_name] = {"status": "skipped", "reason": "no_symbol_col"}
            continue

        # Read existing data and check for non-standard symbols
        try:
            d = ds.dataset(str(table_dir), format="parquet")
            df = d.to_table(columns=["symbol"]).to_pandas()
            if df.empty:
                results[table_name] = {"status": "skipped", "reason": "empty"}
                continue
            
            raw_symbols = df["symbol"].dropna().unique()
            non_standard = [s for s in raw_symbols if not (isinstance(s, str) and "." in s and len(s) >= 9)]
            
            if not non_standard:
                results[table_name] = {"status": "clean", "count": len(raw_symbols)}
                continue

            results[table_name] = {
                "status": "mixed_format",
                "total": len(raw_symbols),
                "non_standard": len(non_standard),
                "sample": non_standard[:5],
            }
        except Exception as e:
            results[table_name] = {"status": "error", "error": str(e)}

    # Summary
    mixed_tables = {k: v for k, v in results.items() if v.get("status") == "mixed_format"}
    
    # Fix tables with mixed formats
    if mixed_tables and exchange_map:
        logger.info("  Fixing %d tables with mixed symbol formats...", len(mixed_tables))
        for storage_layer, table_name in target_tables:
            key = table_name
            if key in results and results[key].get("status") == "mixed_format":
                logger.info("    Fixing symbols for %s/%s...", storage_layer, table_name)
                fix_result = _fix_table_symbols(storage_layer, table_name, exchange_map)
                results[key]["fixed"] = True
                results[key]["fixed_result"] = fix_result
        logger.info("")
        
        # Re-scan after fixes
        for storage_layer, table_name in target_tables:
            table_dir = MARKET_DATA / storage_layer / table_name
            if not table_dir.exists():
                continue
            ct_res = get_table_schema(table_name)
            if ct_res is None or "symbol" not in ct_res.schema:
                continue
            try:
                d = ds.dataset(str(table_dir), format="parquet")
                df = d.to_table(columns=["symbol"]).to_pandas()
                if df.empty:
                    continue
                raw = df["symbol"].dropna().unique()
                non_std = [s for s in raw if not (isinstance(s, str) and "." in s and len(s) >= 9)]
                if key in results:
                    results[key]["after_fix_non_standard"] = len(non_std)
                    if not non_std:
                        results[key]["status"] = "fixed"
            except Exception:
                pass
    
    mixed_remaining = {k: v for k, v in results.items() if v.get("status") == "mixed_format"}
    if mixed_remaining:
        logger.info("  Tables STILL with mixed symbol formats:")
        for name, info in sorted(mixed_remaining.items()):
            logger.info("    %s: %d/%d non-standard (e.g., %s)", 
                       name, info["non_standard"], info["total"], info["sample"])
    elif mixed_tables:
        logger.info("  All symbol format issues resolved!")
    else:
        logger.info("  All tables have clean symbol formats")

    return results


def _fix_table_symbols(storage_layer: str, table_name: str,
                       exchange_map: dict[str, str]) -> dict:
    """Fix symbol formats in a single table using partition-by-partition approach."""
    table_dir = MARKET_DATA / storage_layer / table_name
    if not table_dir.exists():
        return {"status": "skipped", "reason": "no_dir"}

    ct = get_table_schema(table_name)
    if ct is None or "symbol" not in ct.schema:
        return {"status": "skipped", "reason": "no_symbol_col"}

    from analysis_v2.core.store import StoreManager
    store = StoreManager(str(MARKET_DATA), table_registry=TABLES)

    fixed = 0
    errors = 0
    total_rows = 0

    if ct.partition_by and ct.partition_by != "__none__":
        # Partitioned table: fix each partition
        part_prefix = f"{ct.partition_by}="
        partitions = sorted([d.name for d in table_dir.iterdir() 
                            if d.is_dir() and d.name.startswith(part_prefix)])
        
        for part_name in partitions:
            part_value = part_name[len(part_prefix):]
            try:
                existing = store.read(table_name, where={ct.partition_by: part_value})
                if existing is None or existing.empty:
                    continue
                
                from analysis_v2.core.store import StoreManager as StoreManager2
                store_read = StoreManager2(str(MARKET_DATA))
                original_data = store_read.read(table_name, where={ct.partition_by: part_value}) if ct.partition_by and ct.partition_by != '__none__' else store_read.read(table_name)
                original_syms = original_data["symbol"].copy() if original_data is not None and "symbol" in original_data.columns else None
                existing = _normalize_symbol_column(existing, "symbol", exchange_map)
                
                changed_count = 0
                if original_syms is not None and "symbol" in existing.columns:
                    changed_idx = existing["symbol"] != original_syms[:len(existing)]
                    changed_count = int(changed_idx.sum())
                
                # Write back
                store.upsert_write(table_name, existing, partition_value=part_value)
                total_rows += len(existing)
                fixed += changed_count
                
            except Exception as e:
                errors += 1
                if errors <= 3:
                    logger.debug("    Error fixing %s/%s: %s", table_name, part_name, e)
    else:
        # Non-partitioned table
        try:
            existing = store.read(table_name)
            if existing is not None and not existing.empty:
                original_len = len(existing)
                existing = _normalize_symbol_column(existing, "symbol", exchange_map)
                store.upsert_write_meta(table_name, existing)
                total_rows += len(existing)
        except Exception as e:
            errors += 1
            logger.debug("    Error fixing %s: %s", table_name, e)

    return {"fixed": fixed, "errors": errors, "total_rows": total_rows}


# ======================================================================
# Phase 3: Download missing critical tables from tushare
# ======================================================================

MISSING_TABLES_DOWNLOAD = {
    "daily_basic": {"storage": "daily", "type": "batch"},
    "stk_limit_price": {"storage": "daily", "type": "batch"},
    "concept_member": {"storage": "meta", "type": "list"},
    "index_daily_basic": {"storage": "daily", "type": "batch"},
    "stock_hot_rank": {"storage": "daily", "type": "batch"},
    "convert_bond_hist": {"storage": "daily", "type": "batch"},
}


def _fetch_daily_basic_one_batch(pro, start_date: str, end_date: str) -> pd.DataFrame | None:
    """Fetch daily_basic data from tushare for a date range."""
    all_frames = []
    # Tushare returns at most ~10000 rows per call, iterate by date
    dates = pd.bdate_range(start_date, end_date).strftime("%Y%m%d").tolist()
    for i, d in enumerate(dates):
        try:
            _ts_rate_limit(0.3)
            df = pro.daily_basic(trade_date=d, limit=8000)
            if df is not None and not df.empty:
                all_frames.append(df)
        except Exception:
            pass
    if all_frames:
        return pd.concat(all_frames, ignore_index=True)
    return None


def phase3_download_missing_tables(force: bool = False) -> dict[str, Any]:
    """Download tables that don't exist on disk yet.

    Uses DataFetcher where possible, falls back to direct tushare calls.
    """
    logger.info("=" * 60)
    logger.info("Phase 3: Download missing critical tables")
    logger.info("=" * 60)

    from analysis_v2.data_download.fetcher import DataFetcher
    from analysis_v2.data_download.normalizers import DataNormalizer

    normalizer = DataNormalizer()
    pro = _get_tushare_pro()
    
    # Check which schemas have no data
    all_schemas = list_tables()
    existing = set()
    for layer_dir in MARKET_DATA.iterdir():
        if not layer_dir.is_dir() or layer_dir.name.startswith("_"):
            continue
        for d in layer_dir.iterdir():
            if d.is_dir():
                existing.add(d.name)
    
    missing = [t for t in all_schemas if t not in existing]
    logger.info("  Missing %d tables from disk: %s", len(missing), sorted(missing))

    downloaded = 0
    for table_name in sorted(missing):
        ct = get_table_schema(table_name)
        if ct is None:
            continue

        try:
            _ts_rate_limit(0.4)

            if table_name == "daily_basic":
                # Try using the existing DataFetcher handler
                fetcher = DataFetcher()
                symbols = _load_full_symbol_set()
                if symbols:
                    ok = fetcher.fetch(
                        symbols=symbols[:50],  # Start with subset for testing
                        tables=["stock_valuation"],  # daily_basic maps to stock_valuation handler
                        force=force,
                    )
                continue

            elif table_name == "stk_limit_price":
                # Use tushare stk_limit
                df = pro.stk_limit(trade_date=datetime.now().strftime("%Y%m%d"), limit=5000)
                if df is not None and not df.empty:
                    normalized = normalizer.normalize(table_name, df, {})
                    if not normalized.empty:
                        _write_table(table_name, normalized, ct)
                        downloaded += len(normalized)
                        logger.info("  %s: %d rows", table_name, len(normalized))

            elif table_name == "index_daily_basic":
                # Fetch all available indices for recent dates
                end = datetime.now()
                start = end - timedelta(days=365)
                dates = pd.bdate_range(start, end).strftime("%Y%m%d").tolist()
                for d in dates:
                    try:
                        _ts_rate_limit(0.3)
                        df = pro.index_dailybasic(trade_date=d)
                        if df is not None and not df.empty:
                            normalized = normalizer.normalize(table_name, df, {})
                            if not normalized.empty:
                                _write_table(table_name, normalized, ct)
                                downloaded += len(normalized)
                                logger.info("  %s: %d rows after date %s", table_name, downloaded, d)
                    except Exception:
                        pass

            else:
                logger.info("  %s: No direct download available, skipped", table_name)

        except Exception as e:
            logger.debug("  %s download failed: %s", table_name, e)

    return {"downloaded": downloaded, "missing_remaining": len(missing)}


def _write_table(table_name: str, data: pd.DataFrame, ct) -> None:
    """Write DataFrame to storage using StoreManager."""
    from analysis_v2.core.store import StoreManager
    store = StoreManager(str(MARKET_DATA), table_registry=TABLES)

    if ct.partition_by and ct.partition_by != "__none__":
        if ct.partition_by in data.columns:
            for pv in data[ct.partition_by].unique():
                if pd.isna(pv):
                    continue
                str_pv = pv.strftime("%Y-%m-%d") if isinstance(pv, (datetime, date, pd.Timestamp)) else str(pv)
                part_data = data[data[ct.partition_by] == pv]
                store.upsert_write(table_name, part_data, partition_value=str_pv)
    else:
        store.upsert_write_meta(table_name, data)


# ======================================================================
# Phase 4: Fix _source column values
# ======================================================================

SOURCE_FIX_MAP = {
    "None": None,
    "nan": None,
    "null": None,
    "": None,
}

def phase4_fix_source_column() -> dict[str, int]:
    """Fix _source column: normalize 'None'/'nan' strings to actual null."""
    logger.info("=" * 60)
    logger.info("Phase 4: Fix _source column values")
    logger.info("=" * 60)

    from analysis_v2.core.store import StoreManager
    store = StoreManager(str(MARKET_DATA), table_registry=TABLES)

    total_fixed = 0
    total_errors = 0

    # Scan all daily tables for _source column with bad values
    for storage_layer in ["daily", "event", "quarterly", "meta"]:
        layer_dir = MARKET_DATA / storage_layer
        if not layer_dir.exists():
            continue

        for table_dir in sorted(layer_dir.iterdir()):
            if not table_dir.is_dir():
                continue
            table_name = table_dir.name
            
            ct = get_table_schema(table_name)
            if ct is None:
                continue
            if "_source" not in ct.schema and "source" not in ct.schema:
                continue

            # Determine source column name
            source_col = "_source" if "_source" in ct.schema else "source"
            pk_col = ct.partition_by if ct.partition_by and ct.partition_by != "__none__" else None

            try:
                if pk_col:
                    partitions = sorted([d.name for d in table_dir.iterdir() 
                                        if d.is_dir() and d.name.startswith(f"{pk_col}=")])
                    for part_name in partitions:
                        part_value = part_name[len(f"{pk_col}="):]
                        existing = store.read(table_name, where={pk_col: part_value})
                        if existing is None or existing.empty:
                            continue
                        if source_col not in existing.columns:
                            continue
                        
                        col = existing[source_col]
                        bad_mask = col.isin(list(SOURCE_FIX_MAP.keys()))
                        if not bad_mask.any():
                            continue
                        
                        existing.loc[bad_mask, source_col] = None
                        store.upsert_write(table_name, existing, partition_value=part_value)
                        total_fixed += bad_mask.sum()
                else:
                    existing = store.read(table_name)
                    if existing is not None and not existing.empty and source_col in existing.columns:
                        col = existing[source_col]
                        bad_mask = col.isin(list(SOURCE_FIX_MAP.keys()))
                        if bad_mask.any():
                            existing.loc[bad_mask, source_col] = None
                            store.upsert_write_meta(table_name, existing)
                            total_fixed += bad_mask.sum()
            except Exception as e:
                total_errors += 1
                if total_errors <= 3:
                    logger.debug("  Error fixing source col in %s: %s", table_name, e)

    logger.info("  Fixed %d _source values, %d errors", total_fixed, total_errors)
    return {"fixed": total_fixed, "errors": total_errors}


# ======================================================================
# Phase 5: Validate
# ======================================================================

def phase5_validate() -> dict[str, Any]:
    """Run comprehensive validation on all data."""
    logger.info("=" * 60)
    logger.info("Phase 5: Validate data quality")
    logger.info("=" * 60)

    results = {}

    # 1. Check financial tables column completeness
    logger.info("\n--- Financial tables column check ---")
    for table_name, storage_layer in FINANCIAL_TABLES:
        ct = get_table_schema(table_name)
        if ct is None:
            continue
        table_dir = MARKET_DATA / storage_layer / table_name
        if not table_dir.exists():
            results[table_name] = {"exists": False}
            logger.info("  %s: NO DATA", table_name)
            continue

        try:
            d = ds.dataset(str(table_dir), format="parquet")
            actual = set(d.schema.names)
            expected = set(ct.schema.keys())
            missing = expected - actual
            extra = actual - expected
            rows = d.count_rows()
            
            results[table_name] = {
                "exists": True,
                "rows": rows,
                "expected_cols": len(expected),
                "actual_cols": len(actual),
                "missing_cols": sorted(missing),
                "extra_cols": sorted(extra),
            }
            
            if missing:
                logger.info("  %s: [INCOMPLETE] %d/%d cols, missing %d: %s",
                           table_name, len(actual & expected), len(expected),
                           len(missing), sorted(missing)[:5])
            else:
                logger.info("  %s: [COMPLETE] %d/%d cols, %d rows",
                           table_name, len(actual), len(expected), rows)
        except Exception as e:
            results[table_name] = {"error": str(e)}
            logger.info("  %s: ERROR: %s", table_name, e)

    # 2. Check all schema vs disk
    logger.info("\n--- Schema vs Disk coverage ---")
    all_schemas = list_tables()
    existing = set()
    for layer_dir in MARKET_DATA.iterdir():
        if not layer_dir.is_dir() or layer_dir.name.startswith("_"):
            continue
        for d in layer_dir.iterdir():
            if d.is_dir():
                existing.add(d.name)
    still_missing = [t for t in all_schemas if t not in existing]
    results["still_missing"] = still_missing
    logger.info("  %d of %d schemas have data on disk", 
               len(all_schemas) - len(still_missing), len(all_schemas))
    if still_missing:
        logger.info("  Still missing: %s", sorted(still_missing))

    # 3. Check critical data rows
    logger.info("\n--- Critical datasets ---")
    critical = {
        "stock_daily": ("daily", 1000000),
        "stock_valuation": ("daily", 100000),
        "finance_indicators": ("quarterly", 10000),
        "financial_balance": ("quarterly", 10000),
        "financial_cashflow": ("quarterly", 10000),
        "index_daily": ("daily", 10000),
        "industry_daily": ("daily", 10000),
        "adj_factor": ("daily", 100000),
    }
    for name, (layer, min_rows) in critical.items():
        path = MARKET_DATA / layer / name
        rows = _count_rows(path)
        results[f"{name}_rows"] = rows
        status = "OK" if rows >= min_rows else f"LOW ({rows} < {min_rows})"
        logger.info("  %s: %d rows [%s]", name, rows, status)

    return results


# ======================================================================
# Main
# ======================================================================

def main():
    parser = argparse.ArgumentParser(description="Unify data: fix columns, symbols, sources")
    parser.add_argument("--phase", type=str, default="validate",
                       choices=["financial", "symbols", "source_col", "missing_tables",
                               "validate", "all"],
                       help="Phase to run")
    parser.add_argument("--force", action="store_true",
                       help="Force re-download even if data exists")
    args = parser.parse_args()

    phase_actions = {
        "financial": lambda: phase1_financial_backfill(),
        "symbols": lambda: phase2_fix_symbol_formats(),
        "source_col": lambda: phase4_fix_source_column(),
        "missing_tables": lambda: phase3_download_missing_tables(args.force),
        "validate": lambda: phase5_validate(),
    }

    if args.phase == "all":
        logger.info("Running ALL data unification phases...")
        logger.info("\n")
        phase1_financial_backfill()
        logger.info("\n")
        phase2_fix_symbol_formats()
        logger.info("\n")
        phase4_fix_source_column()
        logger.info("\n")
        phase3_download_missing_tables(args.force)
        logger.info("\n")
        phase5_validate()
    elif args.phase == "validate":
        result = phase5_validate()
        # Print summary
        logger.info("\n" + "=" * 60)
        logger.info("VALIDATION SUMMARY")
        logger.info("=" * 60)
        for name, info in result.items():
            if isinstance(info, dict) and "missing_cols" in info:
                if info["missing_cols"]:
                    logger.info("  [INCOMPLETE] %s: missing %s", name, info["missing_cols"][:5])
                else:
                    logger.info("  [COMPLETE] %s: %d rows, %d cols", name, info["rows"], info["actual_cols"])
    else:
        phase_actions[args.phase]()


if __name__ == "__main__":
    main()
