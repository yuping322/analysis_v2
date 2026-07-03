#!/usr/bin/env python3
"""
🚀 Comprehensive Missing Data Fetcher.

Fetches ALL 23 missing tables using the CORRECT patterns:
- DataFetcher._fetch_and_store() for partitioned tables
- DataFetcher._upsert_write_meta() for meta tables
- Direct tushare pro API for tables without adapter methods

Usage:
    cd /path/to/analysis_v2
    uv run python scripts/data/fetch_missing_data.py --quick     # Phase 1: Fast tables (~5 min)
    uv run python scripts/data/fetch_missing_data.py --per-symbol # Phase 2: Per-symbol tables (~15 min)
    uv run python scripts/data/fetch_missing_data.py --vip        # Phase 3: VIP financial tables (~100 min)
    uv run python scripts/data/fetch_missing_data.py --hard       # Phase 4: Tables needing direct API (~10 min)
    uv run python scripts/data/fetch_missing_data.py --all        # All phases (after review)
    uv run python scripts/data/fetch_missing_data.py --validate   # Just validate
"""

from __future__ import annotations

import logging
import sys
import time
from datetime import datetime, date, timedelta
from pathlib import Path
from typing import Callable

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from analysis_v2.core.config import ALL_SYMBOLS_FILE, CACHE_DIR
from analysis_v2.core.schemas import TABLES, get_table_schema
from analysis_v2.data_download.fetcher import DataFetcher, FetchContext
from analysis_v2.data.tushare_adapter import TushareDataSource
from analysis_v2.core.store.manager import StoreManager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("fetch_missing")

DATA_ROOT = CACHE_DIR / "market_data"
ALL_SYMBOLS = [s.strip() for s in ALL_SYMBOLS_FILE.read_text().strip().splitlines() if s.strip()] if ALL_SYMBOLS_FILE.exists() else []
INDICES = ["000001.SH", "000016.SH", "000300.SH", "000905.SH", "000688.SH", "399001.SZ", "399006.SZ", "399016.SZ", "399300.SZ"]


def load_symbols() -> list[str]:
    return ALL_SYMBOLS


def has_data(table_name: str, min_rows: int = 1) -> bool:
    """Check if a table already has data on disk (with row count check)."""
    t = get_table_schema(table_name)
    if t is None:
        return False
    d = DATA_ROOT / t.storage_layer / table_name
    if d.is_dir():
        pfiles = list(d.rglob("*.parquet"))
        if not pfiles:
            return False
        try:
            import pyarrow.parquet as pq
            total = sum(pq.ParquetFile(pf).metadata.num_rows for pf in pfiles)
            return total >= min_rows
        except Exception:
            return True
    return False


# ═══════════════════════════════════════════════════════════════
# UTILITY: Wrap TushareDataSource methods into standard fetch_fn
# ═══════════════════════════════════════════════════════════════

class FetchWrapper:
    """Wraps TushareDataSource methods into (symbol, start_date, end_date) -> DataFrame format."""

    def __init__(self):
        self.ts = TushareDataSource()

    def get_eco_calendar(self, sym=None, start_date=None, end_date=None):
        logger.info("  Fetching eco_calendar...")
        return self.ts.get_eco_calendar()

    def get_macro_series(self, sym=None, start_date=None, end_date=None):
        """Must pass indicators list to the tushare adapter method."""
        logger.info("  Fetching macro_series...")
        return self.ts.get_macro_series(
            indicators=["cpi", "ppi", "pmi", "m2", "gdp",
                        "gold", "crude_oil", "shibor",
                        "social_financing", "foreign_trade"],
        )

    def get_convert_bond_hist_ps(self, sym, sd=None, ed=None):
        """Per-symbol: tushare.get_convert_bond_hist(symbol) requires symbol."""
        try:
            return self.ts.get_convert_bond_hist(sym, sd, ed)
        except Exception as e:
            logger.debug(f"  convert_bond_hist {sym}: {e}")
            return None

    def get_disclosure_date_ps(self, sym, sd=None, ed=None):
        """Per-symbol: tushare.get_disclosure_date(symbol)."""
        try:
            return self.ts.get_disclosure_date(sym, sd, ed)
        except Exception as e:
            logger.debug(f"  disclosure_date {sym}: {e}")
            return None

    def get_dividend_detail_ps(self, sym, sd=None, ed=None):
        """Per-symbol: tushare.get_dividend_plan(symbol)."""
        try:
            return self.ts.get_dividend_plan(sym)
        except Exception as e:
            logger.debug(f"  dividend_detail {sym}: {e}")
            return None

    def get_index_spot_ps(self, sym, sd=None, ed=None):
        """Per-symbol: tushare.get_index_spot(symbol)."""
        try:
            return self.ts.get_index_spot(sym)
        except Exception as e:
            logger.debug(f"  index_spot {sym}: {e}")
            return None

    def get_call_auction_ps(self, sym, sd=None, ed=None):
        """Per-symbol: needs today's date as 'YYYYMMDD'."""
        today_str = datetime.now().strftime("%Y%m%d")
        logger.info(f"  Fetching call_auction for {sym}...")
        try:
            return self.ts.get_call_auction(sym, today_str)
        except Exception as e:
            logger.debug(f"  call_auction {sym}: {e!s}")
            return None

    def get_interactive_qa_ps(self, sym, sd=None, ed=None):
        logger.info(f"  Fetching interactive_qa for {sym}...")
        try:
            return self.ts.get_interactive_qa(sym)
        except Exception as e:
            logger.debug(f"  interactive_qa {sym}: {e!s}")
            return None

    def get_top10_float_shareholders_ps(self, sym, sd=None, ed=None):
        logger.info(f"  Fetching top10_float_shareholders for {sym}...")
        try:
            return self.ts.get_top10_float_shareholders(sym)
        except Exception as e:
            logger.debug(f"  top10_float_shareholders {sym}: {e!s}")
            return None


# ═══════════════════════════════════════════════════════════════
# PHASE 1: Quick Tables (no symbol iteration / single API call)
# ═══════════════════════════════════════════════════════════════

PHASE1_TABLES = [
    ("eco_calendar", "daily", "get_eco_calendar"),
    ("macro_series", "daily", "get_macro_series"),
]

# Tables that are NOT available via tushare (skipped)
UNFETCHABLE_TABLES = {
    "news_flash":         "no news API permission",
    "stock_news":         "not available in tushare Pro",
    "stock_hot_rank":     "not available in tushare Pro",
    "policy_news":        "no npr API permission",
    "news_sources":       "not available in tushare Pro",
    "call_auction":       "no stock_opening_price API",
    "disclosure_date":    "no disclosure API",
    "interactive_qa":     "no irm_qa_sh/irm_qa_sz permission",
    "index_minute":       "no index_minut API",
}

# Tables moved from Phase 1 to per-symbol iteration
PER_SYMBOL_TABLES_MOVED = [
    ("convert_bond_hist", "daily", "get_convert_bond_hist_ps"),
    ("disclosure_date", "event", "get_disclosure_date_ps"),
    ("dividend_detail", "event", "get_dividend_detail_ps"),
    ("index_spot", "snapshot", "get_index_spot_ps"),
]

def run_phase1():
    """Fetch tables that require a single API call (no symbol iteration needed)."""
    logger.info("=" * 60)
    logger.info("PHASE 1: Fetching quick tables (single API call)")
    logger.info("=" * 60)

    wrapper = FetchWrapper()
    fetcher = DataFetcher(base_dir=str(DATA_ROOT))
    results = {}

    for tname, layer, method_name in PHASE1_TABLES:
        if has_data(tname):
            logger.info(f"  {tname}: already has data, skipping")
            results[tname] = "SKIP(has_data)"
            continue

        logger.info(f"\n  Fetching {layer}/{tname}...")
        try:
            fetch_fn = getattr(wrapper, method_name)
            count = fetcher._fetch_and_store(tname, fetch_fn, symbols=None)
            results[tname] = f"OK({count})" if count > 0 else "EMPTY(0 rows)"
        except Exception as e:
            logger.warning(f"  {tname}: FAILED - {e}")
            results["phase2"][tname] = f"FAIL({e!s:.100})"
        time.sleep(0.5)

    # Report unfetchable tables
    for tname, reason in sorted(UNFETCHABLE_TABLES.items()):
        logger.info(f"  {tname}: SKIP (unfetchable: {reason})")
        results[tname] = f"SKIP({reason})"

    logger.info("\n" + "=" * 60)
    logger.info("PHASE 1 Results:")
    for t, r in sorted(results.items()):
        logger.info(f"  {t}: {r}")
    logger.info("=" * 60)
    return results


# ═══════════════════════════════════════════════════════════════
# PHASE 1b: concept_member via handler
# ═══════════════════════════════════════════════════════════════

def fetch_concept_member():
    """Fetch concept_member using the registered handler in fetcher."""
    logger.info("=" * 60)
    logger.info("PHASE 1b: Fetching concept_member via handler")
    logger.info("=" * 60)

    if has_data("concept_member"):
        logger.info("  concept_member: already has data, skipping")
        return

    fetcher = DataFetcher(base_dir=str(DATA_ROOT))
    ctx = FetchContext(
        start_date=datetime(2000, 1, 1),
        end_date=datetime.now(),
        symbols=[],
        force=True,
    )
    try:
        handler = fetcher._get_handler("concept_member")
        if handler is None:
            logger.warning("  concept_member: no handler available")
            return
        count = handler(fetcher, ctx)
        logger.info(f"  concept_member: stored {count} rows")
    except Exception as e:
        logger.warning(f"  concept_member: failed - {e}")


# ═══════════════════════════════════════════════════════════════
# PHASE 2: Per-Symbol Tables
# ═══════════════════════════════════════════════════════════════

PHASE2_TABLES = [
    ("top10_float_shareholders", "quarterly", "get_top10_float_shareholders_ps"),
    ("convert_bond_hist", "daily", "get_convert_bond_hist_ps"),
    ("dividend_detail", "event", "get_dividend_detail_ps"),
    ("index_spot", "snapshot", "get_index_spot_ps"),
]
# Note: Tables moved from Phase 1 that need per-symbol iteration
# are already included in PHASE2_TABLES above.


def run_phase2():
    """Fetch tables that require per-symbol iteration."""
    logger.info("=" * 60)
    logger.info("PHASE 2: Fetching per-symbol tables")
    logger.info("=" * 60)

    wrapper = FetchWrapper()
    fetcher = DataFetcher(base_dir=str(DATA_ROOT))
    symbols = load_symbols()
    results = {}

    for tname, layer, method_name in PHASE2_TABLES:
        if has_data(tname):
            logger.info(f"  {tname}: already has data, skipping")
            results["phase2"][tname] = "SKIP(has_data)"
            continue

        logger.info(f"\n  Fetching {layer}/{tname} ({len(symbols)} symbols)...")
        try:
            fetch_fn = getattr(wrapper, method_name)

            # Add rate limiting wrapper
            def make_rate_limited_fn(fn):
                count = [0]
                def rate_limited(sym, sd, ed):
                    count[0] += 1
                    if count[0] % 50 == 0:
                        logger.info(f"    {tname}: {count[0]}/{len(symbols)} symbols done")
                    result = fn(sym, sd, ed)
                    if count[0] < len(symbols):
                        time.sleep(0.35)  # ~170 calls/min, under tushare 200/min limit
                    return result
                return rate_limited

            limited_fn = make_rate_limited_fn(fetch_fn)
            total = fetcher._fetch_and_store(tname, limited_fn, symbols=symbols)
            results["phase2"][tname] = f"OK({total})" if total > 0 else "EMPTY(0 rows)"
        except Exception as e:
            logger.warning(f"  {tname}: FAILED - {e}")
            results["phase2"][tname] = f"FAIL({e!s:.100})"

    logger.info("\n" + "=" * 60)
    logger.info("PHASE 2 Results:")
    for t, r in sorted(results["phase2"].items()):
        logger.info(f"  {t}: {r}")
    logger.info("=" * 60)
    return results["phase2"]


# ═══════════════════════════════════════════════════════════════
# PHASE 3: VIP Financial Tables (direct tushare pro API)
# ═══════════════════════════════════════════════════════════════

VIP_TABLES = [
    ("fina_indicator", "fina_indicator"),          # pro.fina_indicator()
    ("income_detailed", "income_vip"),              # pro.income_vip()
    ("cashflow_detailed", "cashflow_vip"),          # pro.cashflow_vip()
    ("balance_detailed", "balancesheet_vip"),       # pro.balancesheet_vip()
]


def fetch_vip_table(table_name: str, api_name: str, fetcher: DataFetcher, store: StoreManager):
    """Fetch a VIP financial table using direct tushare pro API.

    Each call returns ALL quarterly reports for one stock.
    Using _upsert_write directly (not upsert_write_meta) for correct partitioned writing.
    """
    logger.info(f"\n  Fetching quarterly/{table_name} via tushare.{api_name}()...")

    schema = get_table_schema(table_name)
    if schema is None:
        logger.warning(f"  {table_name}: no schema, skipping")
        return 0

    # Get existing data to skip already-fetched symbols
    try:
        existing = store.read(table_name)
        existing_symbols = set(existing["symbol"].unique()) if existing is not None and not existing.empty else set()
    except Exception:
        existing_symbols = set()

    symbols = load_symbols()
    to_fetch = [s for s in symbols if s not in existing_symbols] if existing_symbols else symbols

    if not existing_symbols or len(existing_symbols) < len(symbols) * 0.05:
        # No data or very little data, fetch all
        to_fetch = symbols

    # If already have most data, skip
    if existing_symbols and len(existing_symbols) >= len(symbols) * 0.95:
        logger.info(f"    Already have {len(existing_symbols)}/{len(symbols)} symbols, skipping")
        return len(existing_symbols)

    logger.info(f"    Need to fetch {len(to_fetch)} symbols (already have {len(existing_symbols)})")

    # Use tushare pro API directly
    try:
        from tushare import pro_api
        ts_pro = pro_api()
    except ImportError:
        logger.error("    tushare not installed!")
        return 0

    total_rows = 0
    batch_data = []  # Collect batches for fewer write operations
    BATCH_SIZE = 200  # Write every 200 symbols

    for i, sym in enumerate(to_fetch):
        try:
            # Add .SZ/.SH suffix if missing
            ts_code = sym if "." in sym else sym

            df = getattr(ts_pro, api_name)(ts_code=ts_code)
            if df is not None and not df.empty:
                df = df.copy()
                df["symbol"] = sym
                df["_source"] = "tushare"

                # Normalize date columns
                for col in df.columns:
                    if col.lower() in ("end_date", "ann_date", "report_date"):
                        df[col] = pd.to_datetime(df[col])
                    elif "date" in col.lower():
                        try:
                            df[col] = pd.to_datetime(df[col])
                        except Exception:
                            pass

                # Rename end_date -> report_date if needed
                if "end_date" in df.columns and "report_date" not in df.columns:
                    df = df.rename(columns={"end_date": "report_date"})
                if "ann_date" in df.columns:
                    df = df.drop(columns=["ann_date"], errors="ignore")
                if "ts_code" in df.columns:
                    df = df.drop(columns=["ts_code"], errors="ignore")

                batch_data.append(df)
                total_rows += len(df)
        except Exception as e:
            logger.debug(f"    {sym}: {e}")

        # Write batch
        if len(batch_data) >= BATCH_SIZE or (i == len(to_fetch) - 1 and batch_data):
            combined = pd.concat(batch_data, ignore_index=True)
            # Use fetcher._upsert_write which handles partitioned writing correctly
            fetcher._upsert_write(table_name, combined)
            batch_data = []

        if i % 50 == 0 and i > 0:
            logger.info(f"    {table_name}: {i}/{len(to_fetch)} symbols, {total_rows} rows")

        # Rate limiting: ~170 calls/min
        time.sleep(0.35)

    # Final flush
    if batch_data:
        combined = pd.concat(batch_data, ignore_index=True)
        fetcher._upsert_write(table_name, combined)

    logger.info(f"    {table_name}: total {total_rows} rows from {len(to_fetch)} symbols")
    return total_rows


def run_phase3():
    """Fetch VIP financial tables."""
    logger.info("=" * 60)
    logger.info("PHASE 3: Fetching VIP financial tables")
    logger.info("(This will take ~25 min per table, ~100 min total)")
    logger.info("=" * 60)

    fetcher = DataFetcher(base_dir=str(DATA_ROOT))
    store = StoreManager(base_dir=CACHE_DIR, table_registry=TABLES)
    results = {}

    for tname, api_name in VIP_TABLES:
        if has_data(tname):
            logger.info(f"  {tname}: already has data, skipping")
            results[tname] = "SKIP(has_data)"
            continue

        try:
            count = fetch_vip_table(tname, api_name, fetcher, store)
            results[tname] = f"OK({count})" if count > 0 else "EMPTY(0 rows)"
        except Exception as e:
            logger.warning(f"  {tname}: FAILED - {e}")
            results["phase2"][tname] = f"FAIL({e!s:.100})"

    logger.info("\n" + "=" * 60)
    logger.info("PHASE 3 Results:")
    for t, r in sorted(results.items()):
        logger.info(f"  {t}: {r}")
    logger.info("=" * 60)
    return results


# ═══════════════════════════════════════════════════════════════
# PHASE 4: Hard Tables (direct tushare pro API, no adapter methods)
# ═══════════════════════════════════════════════════════════════

def fetch_index_daily_basic(fetcher: DataFetcher):
    """Fetch index_daily_basic via tushare pro.index_dailybasic()."""
    logger.info("\n  Fetching daily/index_daily_basic...")
    try:
        from tushare import pro_api
        ts_pro = pro_api()

        # Fetch per index symbol, per trading day
        all_data = []
        for idx in INDICES:
            logger.info(f"    Fetching {idx}...")
            try:
                df = ts_pro.index_dailybasic(ts_code=idx, start_date="20000101", end_date=datetime.now().strftime("%Y%m%d"))
                if df is not None and not df.empty:
                    df = df.rename(columns={"ts_code": "index_code", "trade_date": "date"})
                    if "date" in df.columns:
                        df["date"] = pd.to_datetime(df["date"])
                    df["_source"] = "tushare"
                    all_data.append(df)
                time.sleep(0.35)
            except Exception as e:
                logger.debug(f"    {idx}: {e}")

        if all_data:
            combined = pd.concat(all_data, ignore_index=True)
            fetcher._upsert_write("index_daily_basic", combined)
            logger.info(f"    index_daily_basic: {len(combined)} rows")
            return len(combined)
        else:
            logger.warning("    index_daily_basic: no data returned")
            return 0
    except ImportError:
        logger.warning("    tushare not installed, cannot fetch")
        return 0
    except Exception as e:
        logger.warning(f"    index_daily_basic: failed - {e}")
        return 0


def fetch_stock_suspend(fetcher: DataFetcher):
    """Fetch stock_suspend via tushare pro.suspend_d()."""
    logger.info("\n  Fetching event/stock_suspend...")
    try:
        from tushare import pro_api
        ts_pro = pro_api()

        start = "20240101"
        end = datetime.now().strftime("%Y%m%d")
        dates = pd.date_range(start=start, end=end, freq="D")
        dates = [d.strftime("%Y%m%d") for d in dates if d.weekday() < 5]

        all_data = []
        for i, dt in enumerate(dates):
            try:
                df = ts_pro.suspend_d(trade_date=dt)
                if df is not None and not df.empty:
                    df["_source"] = "tushare"
                    all_data.append(df)
            except Exception as e:
                logger.debug(f"    suspend {dt}: {e}")
            if i % 50 == 0 and i > 0:
                logger.info(f"    Suspend: {i}/{len(dates)} dates")
            time.sleep(0.35)

        if all_data:
            combined = pd.concat(all_data, ignore_index=True)
            if "trade_date" in combined.columns:
                combined = combined.rename(columns={"trade_date": "date"})
            if "ts_code" in combined.columns:
                combined = combined.rename(columns={"ts_code": "symbol"})
            if "date" in combined.columns:
                combined["date"] = pd.to_datetime(combined["date"])
            fetcher._upsert_write("stock_suspend", combined)
            logger.info(f"    stock_suspend: {len(combined)} rows ({len(dates)} dates)")
            return len(combined)
        else:
            logger.warning("    stock_suspend: no data returned")
            return 0
    except ImportError:
        logger.warning("    tushare not installed, cannot fetch")
        return 0
    except Exception as e:
        logger.warning(f"    stock_suspend: failed - {e}")
        return 0


def fetch_stock_pledge_detail(fetcher: DataFetcher):
    """Fetch stock_pledge_detail via tushare pro.pledge_stat()."""
    logger.info("\n  Fetching event/stock_pledge_detail...")
    try:
        from tushare import pro_api
        ts_pro = pro_api()

        symbols = load_symbols()
        all_data = []
        for i, sym in enumerate(symbols):
            try:
                ts_code = sym if "." in sym else sym
                df = ts_pro.pledge_stat(ts_code=ts_code)
                if df is not None and not df.empty:
                    df["_source"] = "tushare"
                    all_data.append(df)
            except Exception as e:
                logger.debug(f"    pledge {sym}: {e}")
            if i % 100 == 0 and i > 0:
                logger.info(f"    Pledge: {i}/{len(symbols)} symbols")
                if all_data:
                    combined = pd.concat(all_data, ignore_index=True)
                    fetcher._upsert_write("stock_pledge_detail", combined)
                    all_data = []
            time.sleep(0.35)

        if all_data:
            combined = pd.concat(all_data, ignore_index=True)
            fetcher._upsert_write("stock_pledge_detail", combined)
            logger.info(f"    stock_pledge_detail: {len(combined)} rows ({len(symbols)} symbols)")
            return len(combined)
        else:
            logger.warning("    stock_pledge_detail: no data returned")
            return 0
    except ImportError:
        logger.warning("    tushare not installed, cannot fetch")
        return 0
    except Exception as e:
        logger.warning(f"    stock_pledge_detail: failed - {e}")
        return 0


def fetch_index_minute(fetcher: DataFetcher, wrapper: FetchWrapper):
    """Fetch index_minute via get_index_minute()."""
    logger.info("\n  Fetching daily/index_minute...")
    try:
        # Try fetching per index symbol
        all_data = []
        for idx in INDICES:
            logger.info(f"    Fetching {idx}...")
            try:
                df = wrapper.ts.get_index_minute(idx)
                if df is not None and not df.empty:
                    df["_source"] = "tushare"
                    all_data.append(df)
                time.sleep(0.35)
            except Exception as e:
                logger.debug(f"    {idx}: {e}")

        if all_data:
            combined = pd.concat(all_data, ignore_index=True)
            fetcher._upsert_write("index_minute", combined)
            logger.info(f"    index_minute: {len(combined)} rows")
            return len(combined)
        else:
            logger.warning("    index_minute: no data returned")
            return 0
    except Exception as e:
        logger.warning(f"    index_minute: failed - {e}")
        return 0


def run_phase4():
    """Fetch remaining hard tables (no direct adapter methods)."""
    logger.info("=" * 60)
    logger.info("PHASE 4: Fetching hard tables (direct tushare API)")
    logger.info("=" * 60)

    fetcher = DataFetcher(base_dir=str(DATA_ROOT))
    wrapper = FetchWrapper()
    results = {}

    # index_daily_basic
    if not has_data("index_daily_basic"):
        count = fetch_index_daily_basic(fetcher)
        results["index_daily_basic"] = f"OK({count})" if count > 0 else "FAIL(0 rows)"
    else:
        results["index_daily_basic"] = "SKIP(has_data)"

    # stock_suspend
    if not has_data("stock_suspend"):
        count = fetch_stock_suspend(fetcher)
        results["stock_suspend"] = f"OK({count})" if count > 0 else "FAIL(0 rows)"
    else:
        results["stock_suspend"] = "SKIP(has_data)"

    # stock_pledge_detail
    if not has_data("stock_pledge_detail"):
        count = fetch_stock_pledge_detail(fetcher)
        results["stock_pledge_detail"] = f"OK({count})" if count > 0 else "FAIL(0 rows)"
    else:
        results["stock_pledge_detail"] = "SKIP(has_data)"

    # index_minute
    if not has_data("index_minute"):
        count = fetch_index_minute(fetcher, wrapper)
        results["index_minute"] = f"OK({count})" if count > 0 else "FAIL(0 rows)"
    else:
        results["index_minute"] = "SKIP(has_data)"

    logger.info("\n" + "=" * 60)
    logger.info("PHASE 4 Results:")
    for t, r in sorted(results.items()):
        logger.info(f"  {t}: {r}")
    logger.info("=" * 60)
    return results


# ═══════════════════════════════════════════════════════════════
# VALIDATION
# ═══════════════════════════════════════════════════════════════

def run_validation():
    """Validate all registered tables against actual data on disk."""
    logger.info("=" * 60)
    logger.info("VALIDATION")
    logger.info("=" * 60)

    import pyarrow.parquet as pq

    ok = 0
    no_data = 0
    schema_mismatch = 0

    for name in sorted(TABLES.list_all().keys()):
        t = TABLES.list_all()[name]
        if t is None:
            continue
        dpath = DATA_ROOT / t.storage_layer / name
        pfiles = list(dpath.rglob("*.parquet"))

        if not pfiles:
            no_data += 1
            continue

        # Check schema consistency
        schemas = set()
        for pf_path in pfiles[:5]:
            try:
                pf = pq.ParquetFile(pf_path)
                schemas.add(tuple(pf.schema_arrow.names))
            except Exception as e:
                schemas.add(("ERROR", str(e)))

        if len(schemas) > 1:
            schema_mismatch += 1
            logger.warning(f"  ⚠ {t.storage_layer}/{name}: INCONSISTENT schemas across partitions!")
            continue

        actual_cols = set(list(schemas)[0])
        expected_cols = set(t.schema.keys())
        extra = actual_cols - expected_cols
        missing = expected_cols - actual_cols

        if extra or missing:
            schema_mismatch += 1
            logger.warning(f"  ⚠ {t.storage_layer}/{name}: SCHEMA MISMATCH"
                          f"{' extra=' + str(list(extra)[:5]) if extra else ''}"
                          f"{' missing=' + str(list(missing)[:5]) if missing else ''}")
            continue

        ok += 1

    logger.info(f"\n  OK: {ok}, No data: {no_data}, Schema mismatch: {schema_mismatch}")
    logger.info(f"  Total: {ok + no_data + schema_mismatch}")
    return ok, no_data, schema_mismatch


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Fetch missing data")
    parser.add_argument("--quick", action="store_true", help="Phase 1: Quick tables")
    parser.add_argument("--per-symbol", action="store_true", help="Phase 2: Per-symbol tables")
    parser.add_argument("--vip", action="store_true", help="Phase 3: VIP financial tables")
    parser.add_argument("--hard", action="store_true", help="Phase 4: Hard tables")
    parser.add_argument("--concept", action="store_true", help="Phase 1b: concept_member")
    parser.add_argument("--all", action="store_true", help="Run all phases")
    parser.add_argument("--validate", action="store_true", help="Just validate (no fetch)")
    parser.add_argument("--summary", action="store_true", help="Show summary of tables with/without data")
    args = parser.parse_args()

    logger.info(f"Started: {datetime.now()}")
    logger.info(f"Cache dir: {CACHE_DIR}")
    logger.info(f"Data root: {DATA_ROOT}")
    logger.info(f"Total symbols: {len(load_symbols())}")

    if args.summary:
        ok, no_data, mismatch = run_validation()
        logger.info(f"\nSummary: OK={ok} NoData={no_data} SchemaMismatch={mismatch}")
        return 0

    if args.validate or not any([args.quick, args.per_symbol, args.vip, args.hard, args.concept, args.all]):
        run_validation()
        return 0

    if args.all:
        args.quick = True
        args.per_symbol = True
        args.vip = True
        args.hard = True
        args.concept = True

    phase_results = {}

    if args.quick:
        phase_results["phase1"] = run_phase1()

    if args.concept:
        fetch_concept_member()

    if args.per_symbol:
        phase_results["phase2"] = run_phase2()

    if args.vip:
        phase_results["phase3"] = run_phase3()

    if args.hard:
        phase_results["phase4"] = run_phase4()

    # Final validation
    ok, no_data, mismatch = run_validation()

    logger.info(f"\n{'=' * 60}")
    logger.info(f"FINAL: OK={ok} NoData={no_data} SchemaMismatch={mismatch}")
    logger.info(f"Finished: {datetime.now()}")
    logger.info(f"{'=' * 60}")

    if no_data > 0:
        logger.info(f"Still {no_data} tables without data (may need manual handling)")

    return 0


if __name__ == "__main__":
    sys.exit(main())
