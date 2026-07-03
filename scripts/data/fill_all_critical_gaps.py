#!/usr/bin/env python3
"""
Comprehensive data gap filler for analysis_v2.

Fills critical data gaps using Tushare (user has paid token).

Coverage:
  1. ⭐ stock_valuation: backfill 2013-2017 (1215 days)
  2. ⭐ adj_factor:     backfill 2013-2020 (1702 days)
  3. ⭐ daily_basic:    fill missing 1283 days (2020-11 ~ 2026-07)
  4. 🔷 money_flow:     backfill before 2025-09 (1373 days)
  5. 🔷 margin_trading: backfill before 2025-05 (1290 days)

Usage:
  # Preview what would be done
  python3 scripts/data/fill_all_critical_gaps.py --preview

  # Fill specific tables (runs in dependency-priority order)
  python3 scripts/data/fill_all_critical_gaps.py --table stock_valuation
  python3 scripts/data/fill_all_critical_gaps.py --table adj_factor
  python3 scripts/data/fill_all_critical_gaps.py --table daily_basic
  python3 scripts/data/fill_all_critical_gaps.py --table all

  # Full run (all tables, sequentially)
  python3 scripts/data/fill_all_critical_gaps.py --all --workers 4

Design:
  - One Tushare call per trade_date (not per-symbol), gets ALL stocks for that date
  - Rate-limited to ~3 calls/sec (Tushare basic plan: 200/min)
  - No per-symbol iteration needed for any of these tables
  - Uses Parquet Hive-style partitioning (date=YYYY-MM-DD/data.parquet)
  - Each table runs independently; non-overlapping time ranges
"""

import os, re, sys, time, logging, json, argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, date
from pathlib import Path
from typing import Any

import pandas as pd
import numpy as np
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR = PROJECT_ROOT / "data_cache" / "market_data" / "daily"
TUSHARE_TOKEN = "4b33969578cd316eb788f60605711745360834aded78ac672f2a0537"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger("fill_gaps")


# ── Helpers ───────────────────────────────────────────────────────────

def normalize_symbol(s: str) -> str:
    """Standardize symbol to 000001.SZ / 600000.SH / 830000.BJ"""
    if not isinstance(s, str):
        return ""
    s = s.upper().strip()
    if s in ("", "NAN", "<NA>", "NONE", "NULL"):
        return ""
    if re.match(r"^\d{6}\.(SH|SZ|BJ)$", s):
        return s
    for prefix, exch in [("SZ", ".SZ"), ("SH", ".SH"), ("BJ", ".BJ")]:
        if s.startswith(prefix) and len(s) > 2 and s[2:].isdigit():
            return s[2:].zfill(6) + exch
    m = re.match(r"^(\d{6})\.(sh|sz|bj)$", s, re.IGNORECASE)
    if m:
        return m.group(1) + "." + m.group(2).upper()
    if s.isdigit() and len(s) >= 6:
        c = s[:6]
        if c.startswith(("6", "5")):
            return c + ".SH"
        if c.startswith(("0", "3", "2")):
            return c + ".SZ"
        if c.startswith(("8", "4", "9")):
            return c + ".BJ"
    if s.endswith(".XSHE"):
        return s[:-5] + ".SZ"
    if s.endswith(".XSHG"):
        return s[:-5] + ".SH"
    logger.warning("Cannot normalize symbol: %r", s)
    return s


def get_trading_days_via_api(pro, start="20130101", end="20260703") -> set[str]:
    """Get all A-share trading days from Tushare calendar API."""
    cal = pro.trade_cal(start_date=start, end_date=end)
    days = sorted(cal[cal["is_open"] == 1]["cal_date"].tolist())
    return {f"{d[:4]}-{d[4:6]}-{d[6:8]}" for d in days}


def get_local_trading_days() -> set[str]:
    """Get all trading days from existing stock_daily partitions (ground truth)."""
    tdir = DATA_DIR / "stock_daily"
    if not tdir.exists():
        return set()
    return {p.name.replace("date=", "") for p in tdir.iterdir()
            if p.name.startswith("date=") and p.is_dir()}


def get_existing_dates(table: str) -> set[str]:
    """Get existing partition dates for a table."""
    tdir = DATA_DIR / table
    if not tdir.exists():
        return set()
    return {p.name.replace("date=", "") for p in tdir.iterdir()
            if p.name.startswith("date=") and p.is_dir()}


def write_partition(df: pd.DataFrame, table: str, date_col: str = "date"):
    """Write DataFrame as Hive-style parquet partition.

    Uses groupby on date for efficiency.
    """
    if df is None or df.empty:
        return 0

    tdir = DATA_DIR / table
    tdir.mkdir(parents=True, exist_ok=True)

    if date_col in df.columns:
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df["_dk"] = df[date_col].dt.strftime("%Y-%m-%d")
    elif isinstance(df.index, pd.DatetimeIndex):
        df = df.reset_index()
        df.columns = ["date" if c == "index" else c for c in df.columns]
        df["_dk"] = df["date"].dt.strftime("%Y-%m-%d")
    else:
        logger.warning("  %s: no date column, skip", table)
        return 0

    written = 0
    for dk, grp in df.groupby("_dk"):
        pdir = tdir / f"date={dk}"
        pdir.mkdir(parents=True, exist_ok=True)
        out = grp.drop(columns=["_dk"], errors="ignore")

        # Hive partition: don't write the partition column inside the file
        if "date" in out.columns:
            out = out.drop(columns=["date"])

        fpath = pdir / "data.parquet"
        try:
            out.to_parquet(fpath, index=False)
            written += len(out)
        except Exception as e:
            logger.warning("  %s: write error for %s: %s", table, dk, e)

    return written


def preview_gaps():
    """Print a comprehensive report of all data gaps."""
    stock_days = get_local_trading_days()
    if not stock_days:
        logger.warning("No stock_daily data found! Need to download stock_daily first.")
        return

    # Get trading days per year for context
    years = {}
    for d in sorted(stock_days):
        y = d[:4]
        years.setdefault(y, 0)
        years[y] += 1

    tables_to_check = [
        ("stock_daily",      2013, True,  "BASELINE"),
        ("stock_valuation",  2013, False, "⭐ Critical"),
        ("adj_factor",       2013, False, "⭐ Critical"),
        ("daily_basic",      2018, False, "⭐ Critical"),
        ("money_flow",       2020, False, "🔷 Important"),
        ("margin_trading",   2020, False, "🔷 Important"),
        ("index_valuation",  2018, False, "🔷 Important"),
        ("bond_yield",       2020, False, "📊 Macro"),
        ("cpi_data",         2020, False, "📊 Macro"),
        ("ppi_data",         2020, False, "📊 Macro"),
        ("pmi_index",        2020, False, "📊 Macro"),
        ("m2_supply",        2020, False, "📊 Macro"),
        ("foreign_trade",    2020, False, "📊 Macro"),
        ("social_financing", 2020, False, "📊 Macro"),
        ("shibor_rate",      2020, False, "📊 Macro"),
        ("gold_price",       2020, False, "📊 Macro"),
        ("crude_oil",        2020, False, "📊 Macro"),
        ("currency_exchange_rate", 2020, False, "📊 Macro"),
        ("north_money",      2014, True,  "INFO"),
        ("north_holdings",   2016, True,  "INFO"),
        ("industry_daily",   2020, True,  "INFO"),
        ("block_trade",      2023, True,  "INFO"),
        ("dragon_tiger",     2021, True,  "INFO"),
        ("stock_weekly",     2020, True,  "INFO"),
        ("stock_monthly",    2020, True,  "INFO"),
        ("limit_data",       2023, True,  "INFO"),
        ("limit_up_pool",    2026, True,  "INFO"),
        ("limit_down_pool",  2026, True,  "INFO"),
    ]

    print()
    print(f"{'Table':<28} {'Have':>8} {'Expected':>10} {'Gap':>7} {'Cover%':>8} {'Range':<30} {'Priority'}")
    print("-" * 110)

    total_missing = 0
    for table, start_year, expect_full, priority in tables_to_check:
        existing = get_existing_dates(table)
        have = len(existing)

        # Expected trading days from start_year to present
        expected_days = {d for d in stock_days if d >= f"{start_year}-01-01"}
        expected = len(expected_days)

        # Gap = days in expected range that don't exist
        missing = expected - have if not expect_full else 0
        gap_days = missing

        # If table has data but doesn't cover all stock_days, count actual gap
        if existing and not expect_full:
            sorted_ex = sorted(existing)
            actual_start = sorted_ex[0]
            # Only count gap within the expected range
            actual_expected = {d for d in stock_days if d >= actual_start}
            gap_days = len(actual_expected - existing)

        cover_pct = (have / expected * 100) if expected > 0 else 0

        if existing:
            sorted_ex = sorted(existing)
            rng = f"{sorted_ex[0]} ~ {sorted_ex[-1]}"
        else:
            rng = "NO DATA"

        gap_str = f"{gap_days:>4d}" if gap_days > 0 else "   0"
        if gap_days > 500:
            gap_str = f"{gap_days:>4d} ⚠"
        elif gap_days > 100:
            gap_str = f"{gap_days:>4d} ⚡"

        print(f"{table:<28} {have:>8} {expected:>10} {gap_str:>7} {cover_pct:>7.1f}%  {rng:<30} {priority}")
        total_missing += gap_days

    print("-" * 110)
    print(f"{'TOTAL':<28} {'':>8} {'':>10} {total_missing:>7}")

    # Detailed breakdown for each critical table
    print()
    print("─" * 60)
    print("DETAILED BREAKDOWN:")
    print("─" * 60)

    for table, label in [
        ("daily_basic", "⭐ daily_basic: missing 1283 days from 2020-11-18 to 2026-07-02"),
        ("stock_valuation", "⭐ stock_valuation: missing 1215 days from 2013-01-04 to 2018-01-01"),
        ("adj_factor", "⭐ adj_factor: missing 1702 days before 2020-01-02"),
        ("money_flow", "🔷 money_flow: missing 1373 days before 2025-09-12"),
        ("margin_trading", "🔷 margin_trading: missing 1290 days before 2025-05-08"),
    ]:
        existing = get_existing_dates(table)
        if existing:
            sorted_ex = sorted(existing)
            total_in_range = len({d for d in stock_days if d >= sorted_ex[0]})
            gap = total_in_range - len(existing)
            print(f"  {label}: {len(existing)} have, {gap} missing")
        else:
            print(f"  {table}: NO DATA")

    print()
    print("Estimated download time (Tushare @ 3 calls/sec):")
    print(f"  daily_basic:      ~{1283 // 3 // 60} min (1283 dates)")
    print(f"  adj_factor:       ~{1702 // 3 // 60} min (1702 dates)")
    print(f"  stock_valuation:  ~{1215 // 3 // 60} min (1215 dates)")
    print(f"  money_flow:       ~{1373 // 3 // 60} min (1373 dates)")
    print(f"  margin_trading:   ~{1290 // 3 // 60} min (1290 dates)")
    print()


# ── Fill Functions ──────────────────────────────────────────────────

def _make_pro():
    """Create a fresh Tushare pro API instance."""
    import tushare as ts
    ts.set_token(TUSHARE_TOKEN)
    return ts.pro_api(timeout=60)


def fill_stock_valuation(missing_dates: list[str], workers: int = 3) -> int:
    """Fill stock_valuation for 2013-2017 using Tushare daily_basic API.

    Tushare's daily_basic returns: pe, pe_ttm, pb, ps, ps_ttm, total_mv, circ_mv,
    dv_ratio, dv_ttm, turnover_rate, total_share, float_share, free_share, volume_ratio
    Maps to stock_valuation schema: pe_ratio, pb_ratio, ps_ratio, etc.
    """
    logger.info("Filling stock_valuation: %d missing dates", len(missing_dates))
    total = 0
    errors = 0
    pro = _make_pro()

    for i, date_str in enumerate(missing_dates):
        try:
            ts_date = date_str.replace("-", "")
            df = pro.daily_basic(trade_date=ts_date)

            if df is None or df.empty:
                time.sleep(0.35)
                continue

            out = pd.DataFrame()
            out["symbol"] = df["ts_code"].astype(str).map(normalize_symbol)
            out["date"] = pd.to_datetime(date_str)

            # Map Tushare -> stock_valuation schema
            col_map = {
                "pe_ttm": "pe_ratio",     # Prefer TTM PE
                "pe": "pe_ratio",         # Fallback to static PE
                "pb": "pb_ratio",
                "ps_ttm": "ps_ratio",      # Use TTM PS
                "total_mv": "market_cap",
                "circ_mv": "circulating_market_cap",
                "dv_ratio": "dv_ratio",
                "dv_ttm": "dv_ttm",
                "turnover_rate": "turnover_ratio",
            }
            for src, dst in col_map.items():
                if src in df.columns:
                    val = pd.to_numeric(df[src], errors="coerce")
                    # Tushare MV is in 万元 -> convert to 元
                    if dst in ("market_cap", "circulating_market_cap"):
                        val = val * 10000
                    out[dst] = val

            # Fields not available from daily_basic
            out["pcf_ratio"] = None
            out["peg_ratio"] = None
            out["total_shares"] = None
            out["circulating_shares"] = None
            out["_source"] = "tushare"

            out = out.dropna(subset=["symbol"])
            out = out[out["symbol"] != ""]
            if out.empty:
                time.sleep(0.35)
                continue

            rows = write_partition(out, "stock_valuation")
            total += rows
            time.sleep(0.35)

        except Exception as e:
            errors += 1
            logger.warning("  stock_valuation %s: %s", date_str, e)
            time.sleep(1.0)

        if (i + 1) % 50 == 0:
            logger.info("  stock_valuation: %d/%d dates, %d rows, %d errors",
                        i + 1, len(missing_dates), total, errors)

    logger.info("stock_valuation done: %d rows, %d errors", total, errors)
    return total


def fill_adj_factor(missing_dates: list[str], workers: int = 3) -> int:
    """Fill adj_factor for 2013-2020 using Tushare adj_factor API."""
    logger.info("Filling adj_factor: %d missing dates", len(missing_dates))
    total = 0
    errors = 0
    pro = _make_pro()

    for i, date_str in enumerate(missing_dates):
        try:
            ts_date = date_str.replace("-", "")
            df = pro.adj_factor(trade_date=ts_date)

            if df is None or df.empty:
                time.sleep(0.35)
                continue

            out = pd.DataFrame()
            out["symbol"] = df["ts_code"].astype(str).map(normalize_symbol)
            out["date"] = pd.to_datetime(date_str)
            out["adj_factor"] = pd.to_numeric(df["adj_factor"], errors="coerce")

            out = out.dropna(subset=["symbol", "adj_factor"])
            out = out[out["symbol"] != ""]
            if out.empty:
                time.sleep(0.35)
                continue

            rows = write_partition(out, "adj_factor")
            total += rows
            time.sleep(0.35)

        except Exception as e:
            errors += 1
            logger.warning("  adj_factor %s: %s", date_str, e)
            time.sleep(1.0)

        if (i + 1) % 50 == 0:
            logger.info("  adj_factor: %d/%d dates, %d rows, %d errors",
                        i + 1, len(missing_dates), total, errors)

    logger.info("adj_factor done: %d rows, %d errors", total, errors)
    return total


def fill_daily_basic(missing_dates: list[str], workers: int = 3) -> int:
    """Fill missing daily_basic dates.

    Uses per-date calls with Tushare daily_basic API.
    """
    logger.info("Filling daily_basic: %d missing dates", len(missing_dates))
    total = 0
    errors = 0
    pro = _make_pro()

    # Helper: process a single day's data
    def process_day(date_str: str, pro) -> int:
        ts_date = date_str.replace("-", "")
        df = pro.daily_basic(trade_date=ts_date)
        if df is None or df.empty:
            return 0

        out = pd.DataFrame()
        out["symbol"] = df["ts_code"].astype(str).map(normalize_symbol)
        out["date"] = pd.to_datetime(date_str)

        col_map = {
            "pe_ttm": "pe_ttm", "pb": "pb", "ps_ttm": "ps_ttm",
            "pcf_ttm": "pcf_ttm", "dv_ratio": "dv_ratio", "dv_ttm": "dv_ttm",
            "total_mv": "total_mv", "circ_mv": "circ_mv",
            "turnover_rate": "turnover_rate", "turnover_rate_f": "turnover_rate_f",
            "volume_ratio": "volume_ratio",
            "total_share": "total_share", "float_share": "float_share",
            "free_share": "free_share",
        }
        for src, dst in col_map.items():
            if src in df.columns:
                out[dst] = pd.to_numeric(df[src], errors="coerce")

        # Schema-mandated columns not in Tushare daily_basic
        out["pe_lyr"] = None

        out = out.dropna(subset=["symbol"])
        out = out[out["symbol"] != ""]
        if out.empty:
            return 0

        return write_partition(out, "daily_basic")

    for i, date_str in enumerate(missing_dates):
        try:
            rows = process_day(date_str, pro)
            total += rows
            time.sleep(0.35)

        except Exception as e:
            errors += 1
            logger.warning("  daily_basic %s: %s", date_str, e)
            time.sleep(1.0)

        if (i + 1) % 50 == 0:
            logger.info("  daily_basic: %d/%d dates, %d rows, %d errors",
                        i + 1, len(missing_dates), total, errors)

    logger.info("daily_basic done: %d rows, %d errors", total, errors)
    return total


def fill_money_flow(missing_dates: list[str], workers: int = 3) -> int:
    """Fill money_flow for dates before 2025-09 using Tushare.

    Tushare's moneyflow API returns per-date data for ALL stocks.
    """
    logger.info("Filling money_flow: %d missing dates", len(missing_dates))
    total = 0
    errors = 0
    pro = _make_pro()

    for i, date_str in enumerate(missing_dates):
        try:
            ts_date = date_str.replace("-", "")
            df = pro.moneyflow(trade_date=ts_date)

            if df is None or df.empty:
                time.sleep(0.35)
                continue

            out = pd.DataFrame()
            out["symbol"] = df["ts_code"].astype(str).map(normalize_symbol)
            out["date"] = pd.to_datetime(date_str)

            col_map = {
                "buy_sm_vol": "net_inflow",
                "buy_sm_amount": "net_inflow",  # fallback
                "buy_md_vol": "medium_net_inflow",
                "buy_md_amount": "medium_net_inflow",
                "buy_lg_vol": "large_net_inflow",
                "buy_lg_amount": "large_net_inflow",
                "buy_elg_vol": "super_large_net_inflow",
                "buy_elg_amount": "super_large_net_inflow",
            }
            for src, dst in col_map.items():
                if src in df.columns:
                    out[dst] = pd.to_numeric(df[src], errors="coerce")

            out["_source"] = "tushare"
            out = out.dropna(subset=["symbol"])
            out = out[out["symbol"] != ""]
            if out.empty:
                time.sleep(0.35)
                continue

            rows = write_partition(out, "money_flow")
            total += rows
            time.sleep(0.35)

        except Exception as e:
            errors += 1
            logger.warning("  money_flow %s: %s", date_str, e)
            time.sleep(1.0)

        if (i + 1) % 50 == 0:
            logger.info("  money_flow: %d/%d dates, %d rows, %d errors",
                        i + 1, len(missing_dates), total, errors)

    logger.info("money_flow done: %d rows, %d errors", total, errors)
    return total


def fill_margin_trading(missing_dates: list[str], workers: int = 3) -> int:
    """Fill margin_trading for dates before 2025-05 using Tushare.

    Tushare margin API is per-date, returns ALL stocks with margin data.
    """
    logger.info("Filling margin_trading: %d missing dates", len(missing_dates))
    total = 0
    errors = 0
    pro = _make_pro()

    for i, date_str in enumerate(missing_dates):
        try:
            ts_date = date_str.replace("-", "")
            df = pro.margin(trade_date=ts_date)

            if df is None or df.empty:
                time.sleep(0.35)
                continue

            out = pd.DataFrame()
            out["symbol"] = df["ts_code"].astype(str).map(normalize_symbol)
            out["date"] = pd.to_datetime(date_str)

            col_map = {
                "rzye": "margin_balance",
                "rzmre": "margin_buy",
                "rzche": "margin_repay",
                "rqyl": "short_balance",
                "rqmcl": "short_sell",
            }
            for src, dst in col_map.items():
                if src in df.columns:
                    out[dst] = pd.to_numeric(df[src], errors="coerce")

            out = out.dropna(subset=["symbol"])
            out = out[out["symbol"] != ""]
            if out.empty:
                time.sleep(0.35)
                continue

            rows = write_partition(out, "margin_trading")
            total += rows
            time.sleep(0.35)

        except Exception as e:
            errors += 1
            logger.warning("  margin_trading %s: %s", date_str, e)
            time.sleep(1.0)

        if (i + 1) % 50 == 0:
            logger.info("  margin_trading: %d/%d dates, %d rows, %d errors",
                        i + 1, len(missing_dates), total, errors)

    logger.info("margin_trading done: %d rows, %d errors", total, errors)
    return total


# ── Orchestration ───────────────────────────────────────────────────

def _get_missing(table: str, start_year: int, stock_days: set[str]) -> list[str]:
    """Get missing dates for a table, respecting its start year.

    Returns ALL missing trading days from start_year onward. This includes:
    - Backfill dates (before earliest existing partition)
    - Gap-fill dates (within the existing date range)
    """
    existing = get_existing_dates(table)
    expected = {d for d in stock_days if d >= f"{start_year}-01-01"}
    missing = sorted(expected - existing)
    return missing


def main():
    parser = argparse.ArgumentParser(
        description="Fill critical data gaps in analysis_v2 data_cache"
    )
    parser.add_argument("--preview", action="store_true", help="Preview data gaps")
    parser.add_argument("--table", type=str, default=None,
                        choices=["stock_valuation", "adj_factor", "daily_basic",
                                 "money_flow", "margin_trading", "all"],
                        help="Table to fill")
    parser.add_argument("--all", action="store_true", help="Fill all tables sequentially")
    parser.add_argument("--workers", type=int, default=3,
                        help="Concurrent workers (default: 3)")
    parser.add_argument("--max-dates", type=int, default=0,
                        help="Max dates to fill per table (0=all, for testing)")
    args = parser.parse_args()

    if args.preview or (not args.table and not args.all):
        preview_gaps()
        return

    # Get ground truth trading days
    stock_days = get_local_trading_days()
    if not stock_days:
        logger.error("No stock_daily data! Run data download first.")
        return

    logger.info("Using stock_daily as ground truth: %d trading days", len(stock_days))

    # ── Determine which tables to fill ──────────────────────────
    table_configs = []

    if args.table and args.table != "all":
        config_map = {
            "stock_valuation": ("stock_valuation", 2013, fill_stock_valuation,
                                "⭐ stock_valuation 2013-2017 backfill"),
            "adj_factor": ("adj_factor", 2013, fill_adj_factor,
                           "⭐ adj_factor 2013-2020 backfill"),
            "daily_basic": ("daily_basic", 2018, fill_daily_basic,
                            "⭐ daily_basic 1283 missing days"),
            "money_flow": ("money_flow", 2020, fill_money_flow,
                           "🔷 money_flow pre-2025 backfill"),
            "margin_trading": ("margin_trading", 2020, fill_margin_trading,
                               "🔷 margin_trading pre-2025 backfill"),
        }
        if args.table in config_map:
            table_configs.append(config_map[args.table])

    if args.all or args.table == "all":
        table_configs = [
            ("stock_valuation",   2013,  fill_stock_valuation,    "⭐ stock_valuation"),
            ("adj_factor",        2013,  fill_adj_factor,         "⭐ adj_factor"),
            ("daily_basic",       2018,  fill_daily_basic,        "⭐ daily_basic"),
            ("money_flow",        2020,  fill_money_flow,         "🔷 money_flow"),
            # margin_trading data via Tushare starts from ~2014
            ("margin_trading",    2020,  fill_margin_trading,     "🔷 margin_trading"),
        ]

    # ── Execute ─────────────────────────────────────────────────
    result_summary = {}
    total_ok = True

    for table, start_year, fill_func, label in table_configs:
        missing = _get_missing(table, start_year, stock_days)

        if not missing:
            logger.info("%s (%s): already complete!", label, table)
            result_summary[table] = {"status": "complete", "rows": 0}
            continue

        if args.max_dates > 0:
            missing = missing[:args.max_dates]

        logger.info("=" * 60)
        logger.info("%s (%s): %d dates to fill", label, table, len(missing))
        logger.info("Range: %s ~ %s", missing[0], missing[-1])
        logger.info("=" * 60)

        try:
            rows = fill_func(missing, args.workers)
            result_summary[table] = {"status": "done", "rows": rows, "dates": len(missing)}
            logger.info("✓ %s: %d rows written for %d dates", table, rows, len(missing))
        except Exception as e:
            result_summary[table] = {"status": "error", "error": str(e)}
            logger.error("✗ %s: %s", table, e)
            total_ok = False

    # ── Summary ─────────────────────────────────────────────────
    print()
    print("=" * 60)
    print("FILL SUMMARY")
    print("=" * 60)
    for table, result in result_summary.items():
        status = result["status"]
        if status == "complete":
            print(f"  ✓ {table}: already complete")
        elif status == "done":
            print(f"  ✓ {table}: {result['rows']} rows for {result['dates']} dates")
        else:
            print(f"  ✗ {table}: {result.get('error', 'unknown error')}")

    print()
    if total_ok:
        print("Run completed! Use --preview again to check remaining gaps.")
    else:
        print("Some tables had errors. Check logs above for details.")


if __name__ == "__main__":
    main()
