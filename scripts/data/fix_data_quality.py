#!/usr/bin/env python3
"""
Comprehensive Data Quality Fix & Unification.

Fixes:
1. bond_yield schema (done)
2. share_structure fetch_date type
3. Missing tables via handlers (auto_handler)
4. Missing tables via direct tushare API (financial VIP data)
5. Full validation report

Usage: cd /path/to/analysis_v2 && uv run python scripts/data/fix_data_quality.py [--phase1|--phase2|--phase3|--phase4|--all]
"""

from __future__ import annotations

import logging
import sys
import time
from datetime import datetime, date
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from analysis_v2.core.store import StoreManager
from analysis_v2.core.schemas import TABLES, get_table_schema
from analysis_v2.data.tushare_adapter import TushareDataSource
from analysis_v2.data_download.fetcher import DataFetcher, FetchContext, _table_handlers
from analysis_v2.core.config import ALL_SYMBOLS_FILE, CACHE_DIR

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("fix_data")

DATA_ROOT = CACHE_DIR / "market_data"


def load_full_symbols() -> list[str]:
    if ALL_SYMBOLS_FILE.exists():
        return [s.strip() for s in ALL_SYMBOLS_FILE.read_text().strip().splitlines() if s.strip()]
    return []


def get_table_file_count(table_name: str, layer: str | None = None) -> int:
    if layer is None:
        tschema = get_table_schema(table_name)
        if tschema is None:
            return 0
        layer = tschema.storage_layer
    d = DATA_ROOT / layer / table_name
    if d.is_file() and d.suffix == ".parquet":
        return 1
    if d.is_dir():
        return len(list(d.glob("**/*.parquet")))
    return 0


# ═══════════════════════════════════════════════════════════════
# PHASE 1: Fix Schema Mismatches
# ═══════════════════════════════════════════════════════════════


def fix_share_structure():
    """Fix share_structure: the one parquet file has fetch_date as timestamp[us]
    but schema expects date type. Re-write with correct types."""
    logger.info("=" * 60)
    logger.info("PHASE 1d: Fixing share_structure fetch_date type...")

    d = DATA_ROOT / "event" / "share_structure"
    if not d.exists():
        logger.warning("  No share_structure directory, skipping")
        return

    pfiles = list(d.glob("**/*.parquet"))
    if not pfiles:
        logger.warning("  No share_structure data found")
        return

    for pf_path in pfiles:
        table = pq.read_table(pf_path)
        df = table.to_pandas()
        logger.info(f"  share_structure: {len(df)} rows, cols={df.columns.tolist()}")
        if "fetch_date" in df.columns and df["fetch_date"].dtype == "datetime64[us]":
            df["fetch_date"] = pd.to_datetime(df["fetch_date"]).dt.date
        # Write back preserving partition
        df.to_parquet(pf_path, index=False)
        logger.info(f"  Fixed {pf_path.parent.name}/{pf_path.name}")
        break  # only 1 file


# ═══════════════════════════════════════════════════════════════
# PHASE 2: Fetch Missing Tables Via Handlers
# ═══════════════════════════════════════════════════════════════


def fetch_missing_with_handlers():
    """Try all handlers/auto-handlers for tables that have no data on disk."""
    logger.info("=" * 60)
    logger.info("PHASE 2: Fetching missing tables with handlers...")

    results = {}
    fetcher = DataFetcher()
    symbols = load_full_symbols()

    # Tables likely to work (uses tushare, not eastmoney)
    target_tables = [
        "concept_member",
        "share_structure",
    ]

    for tname in target_tables:
        tschema = get_table_schema(tname)
        if tschema is None:
            continue
        dpath = DATA_ROOT / tschema.storage_layer / tname
        pfiles = list(dpath.glob("**/*.parquet")) if dpath.is_dir() else []
        if dpath.is_file() and dpath.suffix == ".parquet":
            pfiles = [dpath]
        if pfiles and tname != "concept_member":
            # Skip if already has data (except concept_member which we want fresh)
            logger.info(f"  {tname}: already has {len(pfiles)} files, skipping")
            results[tname] = "SKIP(has_data)"
            continue

        logger.info(f"  Fetching {tschema.storage_layer}/{tname}...")
        try:
            ctx = FetchContext(
                start_date=datetime(2000, 1, 1),
                end_date=datetime.now(),
                symbols=symbols if tname in ("share_structure",) else [],
                force=True,
            )
            # Try to get handler (registered or auto-generated)
            handler = fetcher._get_handler(tname)
            if handler is None:
                results[tname] = "FAIL(no_handler)"
                logger.warning(f"    -> no handler available")
            else:
                count = handler(fetcher, ctx)
                results[tname] = f"OK({count})"
                logger.info(f"    -> {count} rows")
        except Exception as e:
            results[tname] = f"FAIL({e!s:.80})"
            logger.warning(f"    -> FAILED: {e}")
        time.sleep(0.5)

    for t, r in results.items():
        logger.info(f"    {t}: {r}")


# ═══════════════════════════════════════════════════════════════
# PHASE 3: Fetch Missing Tables via Direct tushare API
# ═══════════════════════════════════════════════════════════════


def fetch_vip_financial(table_name: str, api_name: str):
    """Generic fetcher for tushare VIP financial tables.

    These tables have provider_methods defined in schemas but no concrete
    implementation in tushare_adapter.py. We call the tushare pro API directly.
    """
    logger.info(f"  Fetching {table_name} via tushare.{api_name}()...")
    try:
        ts = TushareDataSource()
        ts._ensure_pro()
        store = StoreManager()
        symbols = load_full_symbols()

        total = 0
        api_func = getattr(ts._pro, api_name)

        # Check existing data
        try:
            existing = store.read(table_name)
            existing_symbols = set(existing["symbol"].unique()) if existing is not None and not existing.empty else set()
        except Exception:
            existing_symbols = set()

        # Filter to symbols we don't have yet
        to_fetch = [s for s in symbols if s not in existing_symbols] if existing_symbols else symbols

        # If we have data for all symbols, skip
        if existing_symbols and len(existing_symbols) >= len(symbols) * 0.95:
            logger.info(f"    Already have data for {len(existing_symbols)}/{len(symbols)} symbols, skipping")
            return total

        BATCH_SIZE = 200
        for i in range(0, len(to_fetch), BATCH_SIZE):
            batch = to_fetch[i : i + BATCH_SIZE]
            batch_df_list = []
            for sym in batch:
                try:
                    ts_code = sym
                    if "." not in sym:
                        ts_code = sym
                    df = api_func(ts_code=ts_code)
                    if df is not None and not df.empty:
                        df["symbol"] = sym
                        df["_source"] = "tushare"
                        batch_df_list.append(df)
                except Exception as e:
                    logger.debug(f"  {sym}: {e}")
            if batch_df_list:
                batch_df = pd.concat(batch_df_list, ignore_index=True)
                # Normalize date columns
                for col in batch_df.columns:
                    if "date" in col.lower():
                        try:
                            batch_df[col] = pd.to_datetime(batch_df[col])
                        except Exception:
                            pass
                store.upsert_write_meta(table_name, batch_df)
                total += len(batch_df)
            if (i // BATCH_SIZE) % 5 == 0 and i > 0:
                logger.info(f"    {table_name}: {i}/{len(to_fetch)} symbols done, {total} rows")
            time.sleep(0.35)  # rate limit ~200 calls/min

        logger.info(f"    {table_name}: total {total} rows, {len(to_fetch)} symbols processed")
        return total
    except Exception as e:
        logger.warning(f"    {table_name}: failed - {e}")
        return 0


def fetch_fina_indicator():
    """Fetch fina_indicator from tushare pro.fina_indicator()."""
    logger.info("=" * 60)
    logger.info("PHASE 3a: Fetching fina_indicator (financial indicators)...")
    return fetch_vip_financial("fina_indicator", "fina_indicator")


def fetch_income_detailed():
    """Fetch income_detailed from tushare pro.income_vip()."""
    logger.info("=" * 60)
    logger.info("PHASE 3b: Fetching income_detailed (VIP income)...")
    return fetch_vip_financial("income_detailed", "income_vip")


def fetch_balance_detailed():
    """Fetch balance_detailed from tushare pro.balancesheet_vip()."""
    logger.info("=" * 60)
    logger.info("PHASE 3c: Fetching balance_detailed (VIP balance sheet)...")
    return fetch_vip_financial("balance_detailed", "balancesheet_vip")


def fetch_cashflow_detailed():
    """Fetch cashflow_detailed from tushare pro.cashflow_vip()."""
    logger.info("=" * 60)
    logger.info("PHASE 3d: Fetching cashflow_detailed (VIP cashflow)...")
    return fetch_vip_financial("cashflow_detailed", "cashflow_vip")


def fetch_top10_float_shareholders():
    """Fetch top10_float_shareholders via tushare adapter."""
    logger.info("=" * 60)
    logger.info("PHASE 3e: Fetching top10_float_shareholders...")
    try:
        ts = TushareDataSource()
        store = StoreManager()
        symbols = load_full_symbols()
        total = 0
        for i, sym in enumerate(symbols):
            try:
                df = ts.get_top10_float_shareholders(sym)
                if df is not None and not df.empty:
                    df["symbol"] = sym
                    df["_source"] = "tushare"
                    store.upsert_write_meta("top10_float_shareholders", df)
                    total += len(df)
            except Exception as e:
                logger.debug(f"  top10_float_shareholders {sym}: {e}")
            if i > 0 and i % 200 == 0:
                logger.info(f"    top10_float_shareholders: {i}/{len(symbols)}, {total} rows")
                time.sleep(0.5)
        logger.info(f"    top10_float_shareholders: total {total} rows")
    except Exception as e:
        logger.warning(f"    top10_float_shareholders: failed - {e}")


# ═══════════════════════════════════════════════════════════════
# PHASE 4: Full Validation & Report
# ═══════════════════════════════════════════════════════════════


def run_validation() -> tuple[dict, list[str]]:
    """Validate all registered tables against actual data."""
    logger.info("=" * 60)
    logger.info("PHASE 4: Validating all tables...")

    issues = []
    summary = {"ok": 0, "no_data": 0, "schema_mismatch": 0, "check_skipped": 0}

    for tname, tschema in sorted(TABLES.list_all().items()):
        if tschema is None:
            continue
        dpath = DATA_ROOT / tschema.storage_layer / tname
        pfiles = list(dpath.glob("**/*.parquet")) if dpath.is_dir() else []
        if dpath.is_file() and dpath.suffix == ".parquet":
            pfiles = [dpath]

        # Check if files exist
        if not pfiles:
            summary["no_data"] += 1
            issues.append(
                f"  ✗ {tschema.storage_layer}/{tname}: NO DATA"
            )
            continue

        # Check schema of first few files
        try:
            schemas_seen = set()
            for pf_path in pfiles[:5]:
                pf = pq.ParquetFile(pf_path)
                schemas_seen.add(tuple(pf.schema_arrow.names))

            if len(schemas_seen) > 1:
                summary["schema_mismatch"] += 1
                issues.append(
                    f"  ⚠ {tschema.storage_layer}/{tname}: INCONSISTENT SCHEMAS "
                    f"({len(schemas_seen)} variants across first 5 files)"
                )
                continue

            actual_cols = set(list(schemas_seen)[0]) if schemas_seen else set()
            expected_cols = set(tschema.schema.keys()) | {"_source"}
            extra = actual_cols - expected_cols
            missing = expected_cols - actual_cols

            total_files = len(pfiles)
            total_rows = sum(
                pq.ParquetFile(f).metadata.num_rows for f in pfiles[:100]
            )

            if extra or missing:
                summary["schema_mismatch"] += 1
                issues.append(
                    f"  ⚠ {tschema.storage_layer}/{tname}: {total_files} files, {total_rows}+ rows,"
                    f" SCHEMA MISMATCH"
                    f"{' extra=' + str(list(extra)[:5]) if extra else ''}"
                    f"{' missing=' + str(list(missing)[:5]) if missing else ''}"
                )
                continue

            summary["ok"] += 1

        except Exception as e:
            issues.append(f"  ? {tschema.storage_layer}/{tname}: ERROR {e}")

    logger.info(f"  OK: {summary['ok']}, No data: {summary['no_data']}, Schema mismatch: {summary['schema_mismatch']}")
    for issue in issues:
        logger.info(issue)

    return summary, issues


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════

def main():
    logger.info("=" * 60)
    logger.info("COMPREHENSIVE DATA QUALITY FIX")
    logger.info(f"Started: {datetime.now()}")
    logger.info("=" * 60)

    import argparse
    parser = argparse.ArgumentParser(description="Fix data quality issues")
    parser.add_argument("--phase1", action="store_true", help="Fix schema mismatches")
    parser.add_argument("--phase2", action="store_true", help="Fetch missing tables with handlers")
    parser.add_argument("--phase3", action="store_true", help="Fetch missing tables via tushare direct API")
    parser.add_argument("--phase4", action="store_true", help="Run validation only")
    parser.add_argument("--all", action="store_true", help="Run all phases")
    parser.add_argument("--skip-financial", action="store_true", help="Skip Phase 3 financial VIP (time-consuming)")
    args = parser.parse_args()

    phase1 = args.phase1 or args.all or (not args.phase2 and not args.phase3 and not args.phase4)
    phase2 = args.phase2 or args.all
    phase3 = args.phase3 or args.all
    phase4 = args.phase4 or args.all or phase1 or phase2 or phase3

    if phase1:
        fix_share_structure()

    if phase2:
        fetch_missing_with_handlers()

    if phase3 and not args.skip_financial:
        fetch_fina_indicator()
        fetch_income_detailed()
        fetch_balance_detailed()
        fetch_cashflow_detailed()
        fetch_top10_float_shareholders()
    elif args.skip_financial and phase3:
        logger.info("  Skipping financial VIP data (--skip-financial)")

    summary, issues = run_validation()

    logger.info(f"\n{'=' * 60}")
    logger.info(f"VALIDATION: OK={summary['ok']} NoData={summary['no_data']} SchemaMismatch={summary['schema_mismatch']}")
    logger.info(f"Finished: {datetime.now()}")
    logger.info(f"{'=' * 60}")

    if summary["schema_mismatch"] > 0:
        logger.warning("Schema mismatches remain!")
    if summary["no_data"] > 0:
        logger.warning("Tables without data remain!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
