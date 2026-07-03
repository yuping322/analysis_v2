#!/usr/bin/env python3
"""
Data Quality Fix & Unification Script.

Addresses:
1. Schema mismatches (bond_yield, industry, top_shareholders)
2. Missing tables with handlers (concept_member, call_auction, etc.)
3. Missing tables without handlers → direct tushare API
4. ah_premium re-fetch from tushare
5. Final validation and audit report

Usage: cd /path/to/analysis_v2 && uv run python scripts/data/fix_data_quality.py
"""

from __future__ import annotations

import logging
import sys
import time
from datetime import datetime, date
from pathlib import Path

import pandas as pd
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


def fix_bond_yield_schema():
    """Bond yield has MORE columns than the schema defines.
    Re-fetch via handler to normalize columns."""
    logger.info("=" * 60)
    logger.info("PHASE 1a: Fixing bond_yield schema...")

    d = DATA_ROOT / "daily" / "bond_yield"
    pfiles = sorted(d.glob("**/*.parquet"))
    if not pfiles:
        logger.warning("  No bond_yield data found, skipping")
        return

    pf = pq.ParquetFile(pfiles[0])
    actual_cols = pf.schema_arrow.names
    logger.info(f"  Actual columns ({len(actual_cols)}): {actual_cols}")

    # Re-fetch via handler to normalize
    try:
        fetcher = DataFetcher()
        ctx = FetchContext(
            start_date=datetime(2020, 1, 1),
            end_date=datetime.now(),
            symbols=[],
            force=True,
        )
        count = _table_handlers["bond_yield"](fetcher, ctx)
        logger.info(f"  bond_yield re-fetch: {count} rows")
    except Exception as e:
        logger.warning(f"  bond_yield re-fetch failed: {e}")
        # Fallback: rename columns manually
        logger.info("  Trying manual column rename...")
        for pf_path in pfiles:
            df = pd.read_parquet(pf_path)
            col_map = {
                "yield_cn_2y": "yield_2y",
                "yield_cn_5y": "yield_5y",
                "yield_cn_10y": "yield_10y",
                "yield_cn_30y": "yield_30y",
            }
            keep_cols = ["date"] + list(col_map.keys())
            df = df[[c for c in keep_cols if c in df.columns]]
            df = df.rename(columns=col_map)
            df["_source"] = "tushare"
            df.to_parquet(pf_path, index=False)
            logger.info(f"  Renamed columns in {pf_path.name} ({len(df)} rows)")


def fix_industry_fetch_date():
    """Add fetch_date to industry parquet files if missing."""
    logger.info("=" * 60)
    logger.info("PHASE 1b: Fixing industry fetch_date...")

    d = DATA_ROOT / "meta" / "industry"
    pfiles = sorted(d.glob("**/*.parquet"))
    if not pfiles:
        logger.warning("  No industry data found")
        return

    for pf_path in pfiles:
        df = pd.read_parquet(pf_path)
        if "fetch_date" not in df.columns:
            df["fetch_date"] = date.today()
            df.to_parquet(pf_path, index=False)
            logger.info(f"  Added fetch_date to {pf_path.name} ({len(df)} rows)")


def fix_top_shareholders_source():
    """Add _source column to top_shareholders if missing."""
    logger.info("=" * 60)
    logger.info("PHASE 1c: Fixing top_shareholders _source...")

    d = DATA_ROOT / "quarterly" / "top_shareholders"
    pfiles = sorted(d.glob("**/*.parquet"))
    if not pfiles:
        logger.warning("  No top_shareholders data found")
        return

    fixed = 0
    for pf_path in pfiles:
        df = pd.read_parquet(pf_path)
        if "_source" not in df.columns:
            df["_source"] = "tushare"
            df.to_parquet(pf_path, index=False)
            fixed += 1
    logger.info(f"  Fixed {fixed}/{len(pfiles)} files in top_shareholders")


# ═══════════════════════════════════════════════════════════════
# PHASE 2: Fetch Missing Tables With Handlers
# ═══════════════════════════════════════════════════════════════


def fetch_missing_with_handlers():
    """Try all handlers for tables that have no data on disk."""
    logger.info("=" * 60)
    logger.info("PHASE 2: Fetching missing tables with handlers...")

    # Check which registered tables have no data but have handlers
    results = {}
    for tname, tschema in sorted(TABLES.list_all().items()):
        if tname not in _table_handlers:
            continue

        dpath = DATA_ROOT / tschema.storage_layer / tname
        pfiles = list(dpath.glob("**/*.parquet")) if dpath.is_dir() else []
        if dpath.is_file() and dpath.suffix == ".parquet":
            pfiles = [dpath]

        if pfiles:
            continue  # already has data

        logger.info(f"  Fetching {tschema.storage_layer}/{tname}...")
        try:
            fetcher = DataFetcher()
            symbols = load_full_symbols() if tschema.storage_entity_col == "symbol" else []
            ctx = FetchContext(
                start_date=datetime(2000, 1, 1),
                end_date=datetime.now(),
                symbols=symbols,
                force=True,
            )
            count = _table_handlers[tname](fetcher, ctx)
            results[tname] = f"OK({count})"
            logger.info(f"    -> {count} rows")
        except Exception as e:
            results[tname] = f"FAIL({e!s:.80})"
            logger.warning(f"    -> FAILED: {e}")
        time.sleep(0.5)

    logger.info(f"  Results: {results}")


# ═══════════════════════════════════════════════════════════════
# PHASE 3: Fetch Missing Tables via Direct tushare API
# ═══════════════════════════════════════════════════════════════


def fetch_fina_indicator():
    """Fetch fina_indicator from tushare pro.fina_indicator()."""
    logger.info("=" * 60)
    logger.info("PHASE 3a: Fetching fina_indicator...")

    try:
        ts = TushareDataSource()
        ts._ensure_pro()
        symbols = load_full_symbols()
        store = StoreManager()

        total = 0
        batch_size = 100
        for i in range(0, len(symbols), batch_size):
            batch = symbols[i : i + batch_size]
            for sym in batch:
                try:
                    ts_symbol = ts._normalize_symbol(sym)
                    df = ts._pro.fina_indicator(ts_code=ts_symbol)
                    if df is not None and not df.empty:
                        df["symbol"] = sym
                        df["_source"] = "tushare"
                        # Rename date column
                        if "end_date" in df.columns:
                            df = df.rename(columns={"end_date": "report_date"})
                            df["report_date"] = pd.to_datetime(df["report_date"])
                        store.upsert_write_meta("fina_indicator", df)
                        total += len(df)
                except Exception as e:
                    logger.debug(f"  fina_indicator {sym}: {e}")
            logger.info(f"  fina_indicator: batch {i//batch_size+1}/{(len(symbols)-1)//batch_size+1}, {total} rows")
            time.sleep(1)

        logger.info(f"  fina_indicator: total {total} rows")
    except Exception as e:
        logger.warning(f"  fina_indicator: failed - {e}")


def fetch_income_detailed():
    """Fetch income_detailed from tushare pro.income_vip()."""
    logger.info("=" * 60)
    logger.info("PHASE 3b: Fetching income_detailed...")
    _fetch_financial_vip("income_detailed", "income_vip", "FINANCIAL_INCOME")


def fetch_balance_detailed():
    """Fetch balance_detailed from tushare pro.balancesheet_vip()."""
    logger.info("=" * 60)
    logger.info("PHASE 3c: Fetching balance_detailed...")
    _fetch_financial_vip("balance_detailed", "balancesheet_vip", "FINANCIAL_BALANCE")


def fetch_cashflow_detailed():
    """Fetch cashflow_detailed from tushare pro.cashflow_vip()."""
    logger.info("=" * 60)
    logger.info("PHASE 3d: Fetching cashflow_detailed...")
    _fetch_financial_vip("cashflow_detailed", "cashflow_vip", "FINANCIAL_CASHFLOW")


def _fetch_financial_vip(table_name: str, api_name: str, existing_table: str):
    """Generic fetcher for tushare VIP financial tables."""
    try:
        ts = TushareDataSource()
        ts._ensure_pro()
        store = StoreManager()

        # Read existing symbols from the simpler financial tables
        existing = store.read(existing_table)
        if existing is None or existing.empty:
            logger.warning(f"  {existing_table} is empty, using full symbol list")
            symbols = load_full_symbols()
        else:
            symbols = existing["symbol"].unique().tolist()

        total = 0
        for i, sym in enumerate(symbols):
            try:
                ts_symbol = ts._normalize_symbol(sym)
                api_func = getattr(ts._pro, api_name)
                df = api_func(ts_code=ts_symbol)
                if df is not None and not df.empty:
                    df["symbol"] = sym
                    df["_source"] = "tushare"
                    if "end_date" in df.columns:
                        df = df.rename(columns={"end_date": "report_date"})
                        df["report_date"] = pd.to_datetime(df["report_date"])
                    # Write using upsert_write_meta for non-partitioned data
                    store.upsert_write_meta(table_name, df)
                    total += len(df)
            except Exception as e:
                logger.debug(f"  {table_name} {sym}: {e}")
            if i > 0 and i % 100 == 0:
                logger.info(f"  {table_name}: {i}/{len(symbols)} done, {total} rows")
                time.sleep(1)  # rate limit

        logger.info(f"  {table_name}: total {total} rows")
    except Exception as e:
        logger.warning(f"  {table_name}: failed - {e}")


# ═══════════════════════════════════════════════════════════════
# PHASE 4: Full Validation & Report
# ═══════════════════════════════════════════════════════════════


def run_validation() -> tuple[dict, list[str]]:
    """Validate all registered tables against actual data."""
    logger.info("=" * 60)
    logger.info("PHASE 4: Validating all tables...")

    issues = []
    summary = {"ok": 0, "no_data": 0, "schema_mismatch": 0}

    for tname, tschema in sorted(TABLES.list_all().items()):
        dpath = DATA_ROOT / tschema.storage_layer / tname
        pfiles = list(dpath.glob("**/*.parquet")) if dpath.is_dir() else []
        if dpath.is_file() and dpath.suffix == ".parquet":
            pfiles = [dpath]

        # Check if files exist
        if not pfiles:
            has_handler = tname in _table_handlers
            summary["no_data"] += 1
            issues.append(
                f"  ✗ {tschema.storage_layer}/{tname}: NO DATA "
                f"({'has handler' if has_handler else 'NO handler'})"
            )
            continue

        # Check schema
        try:
            pf = pq.ParquetFile(pfiles[0])
            actual_cols = set(pf.schema_arrow.names)
            expected_cols = set(tschema.schema.keys()) | {"_source"}
            extra = actual_cols - expected_cols
            missing = expected_cols - actual_cols

            total_rows = sum(
                pq.ParquetFile(f).metadata.num_rows for f in pfiles[:50]
            )

            if extra or missing:
                summary["schema_mismatch"] += 1
                issues.append(
                    f"  ⚠ {tschema.storage_layer}/{tname}: {total_rows} rows,"
                    f" SCHEMA MISMATCH"
                    f"{' extra=' + str(list(extra)[:5]) if extra else ''}"
                    f"{' missing=' + str(list(missing)[:5]) if missing else ''}"
                )
            else:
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
    parser.add_argument("--phase3", action="store_true", help="Fetch missing tables via tushare")
    parser.add_argument("--phase4", action="store_true", help="Run validation only")
    parser.add_argument("--all", action="store_true", help="Run all phases")
    args = parser.parse_args()

    # If no args, default to phase1 + phase4 (safe operations)
    phase1 = args.phase1 or args.all or (not args.phase2 and not args.phase3 and not args.phase4)
    phase2 = args.phase2 or args.all
    phase3 = args.phase3 or args.all
    phase4 = args.phase4 or args.all or phase1 or phase2 or phase3

    if phase1:
        fix_bond_yield_schema()
        fix_industry_fetch_date()
        fix_top_shareholders_source()
    if phase2:
        fetch_missing_with_handlers()
    if phase3:
        fetch_fina_indicator()
        # fetch_income_detailed()  # uncomment carefully - 5000+ API calls
        # fetch_balance_detailed()  # uncomment carefully
        # fetch_cashflow_detailed()  # uncomment carefully

    summary, _ = run_validation()

    logger.info(f"\n{'=' * 60}")
    logger.info(f"VALIDATION: OK={summary['ok']} NoData={summary['no_data']} SchemaMismatch={summary['schema_mismatch']}")
    logger.info(f"Finished: {datetime.now()}")
    logger.info(f"{'=' * 60}")

    # Return non-zero if unresolved issues exist
    if summary["schema_mismatch"] > 0 or summary["no_data"] > 0:
        logger.warning("There are still unresolved issues!")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
