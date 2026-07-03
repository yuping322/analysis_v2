#!/usr/bin/env python3
"""
Parallel data gap filler for analysis_v2 using ThreadPoolExecutor.

Strategy:
  - Shared rate limiter enforces Tushare's 200 calls/min limit
  - ThreadPoolExecutor with N workers (default 10)
  - Each worker creates its own Tushare pro API client
  - Workers write directly to parquet partitions

Usage:
  # Preview
  python3 scripts/data/fill_critical_gaps_parallel.py --preview

  # Fill a specific table
  python3 scripts/data/fill_critical_gaps_parallel.py --table adj_factor

  # Fill all tables
  python3 scripts/data/fill_critical_gaps_parallel.py --all --workers 10
"""

import os, re, sys, time, logging, argparse, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, date
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import numpy as np
import tushare as ts

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data_cache" / "market_data" / "daily"
TUSHARE_TOKEN = "4b33969578cd316eb788f60605711745360834aded78ac672f2a0537"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s", stream=sys.stderr)
logger = logging.getLogger("fill_parallel")


# ── Rate limiter ──────────────────────────────────────────────────

class RateLimiter:
    """Thread-safe rate limiter that ensures ≤N calls per 60s window."""
    def __init__(self, max_calls: int = 200, window_s: float = 60.0):
        self.min_interval = window_s / max_calls
        self._last_call = 0.0
        self._lock = threading.Lock()

    def wait(self):
        with self._lock:
            now = time.time()
            elapsed = now - self._last_call
            if elapsed < self.min_interval:
                time.sleep(self.min_interval - elapsed)
            self._last_call = time.time()


# ── Helpers ──────────────────────────────────────────────────

def normalize_symbol(s: str) -> str:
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
        if c.startswith(("6", "5")): return c + ".SH"
        if c.startswith(("0", "3", "2")): return c + ".SZ"
        if c.startswith(("8", "4", "9")): return c + ".BJ"
    if s.endswith(".XSHE"): return s[:-5] + ".SZ"
    if s.endswith(".XSHG"): return s[:-5] + ".SH"
    return s


def get_local_trading_days() -> set[str]:
    tdir = DATA_DIR / "stock_daily"
    if not tdir.exists():
        return set()
    return {p.name.replace("date=", "") for p in tdir.iterdir()
            if p.name.startswith("date=") and p.is_dir()}


def get_existing_dates(table: str) -> set[str]:
    tdir = DATA_DIR / table
    if not tdir.exists():
        return set()
    return {p.name.replace("date=", "") for p in tdir.iterdir()
            if p.name.startswith("date=") and p.is_dir()}


def write_partition(df: pd.DataFrame, table: str, date_str: str) -> int:
    """Write a single partition directly."""
    if df is None or df.empty:
        return 0
    pdir = DATA_DIR / table / f"date={date_str}"
    pdir.mkdir(parents=True, exist_ok=True)
    fpath = pdir / "data.parquet"

    out = df.copy()
    # Keep date column for schema consistency with existing data
    try:
        out.to_parquet(fpath, index=False)
        return len(out)
    except Exception as e:
        logger.warning("  write error %s/%s: %s", table, date_str, e)
        return 0


# ── Per-date workers ──────────────────────────────────────────────

def _make_pro():
    ts.set_token(TUSHARE_TOKEN)
    return ts.pro_api(timeout=30)


def worker_fetch_stock_valuation(date_str: str, rate_limiter: RateLimiter) -> tuple[str, int, str]:
    """Fetch one day of valuation data from daily_basic API."""
    rate_limiter.wait()
    try:
        pro = _make_pro()
        ts_date = date_str.replace("-", "")
        df = pro.daily_basic(trade_date=ts_date)
        if df is None or df.empty:
            return date_str, 0, "no data"

        out = pd.DataFrame()
        out["symbol"] = df["ts_code"].astype(str).map(normalize_symbol)
        out["date"] = pd.to_datetime(date_str)

        # Map Tushare daily_basic → stock_valuation schema
        if "pe_ttm" in df.columns:
            out["pe_ratio"] = pd.to_numeric(df["pe_ttm"], errors="coerce")
        elif "pe" in df.columns:
            out["pe_ratio"] = pd.to_numeric(df["pe"], errors="coerce")

        if "pb" in df.columns:
            out["pb_ratio"] = pd.to_numeric(df["pb"], errors="coerce")
        if "ps_ttm" in df.columns:
            out["ps_ratio"] = pd.to_numeric(df["ps_ttm"], errors="coerce")
        if "total_mv" in df.columns:
            out["market_cap"] = pd.to_numeric(df["total_mv"], errors="coerce") * 10000
        if "circ_mv" in df.columns:
            out["circulating_market_cap"] = pd.to_numeric(df["circ_mv"], errors="coerce") * 10000
        if "dv_ratio" in df.columns:
            out["dv_ratio"] = pd.to_numeric(df["dv_ratio"], errors="coerce")
        if "dv_ttm" in df.columns:
            out["dv_ttm"] = pd.to_numeric(df["dv_ttm"], errors="coerce")
        if "turnover_rate" in df.columns:
            out["turnover_ratio"] = pd.to_numeric(df["turnover_rate"], errors="coerce")

        # Nullable fields
        out["pcf_ratio"] = None
        out["peg_ratio"] = None
        out["total_shares"] = None
        out["circulating_shares"] = None
        out["_source"] = "tushare"

        out = out.dropna(subset=["symbol"])
        out = out[out["symbol"] != ""]
        rows = write_partition(out, "stock_valuation", date_str)
        return date_str, rows, ""
    except Exception as e:
        return date_str, 0, str(e)


def worker_fetch_adj_factor(date_str: str, rate_limiter: RateLimiter) -> tuple[str, int, str]:
    """Fetch one day of adj_factor data."""
    rate_limiter.wait()
    try:
        pro = _make_pro()
        ts_date = date_str.replace("-", "")
        df = pro.adj_factor(trade_date=ts_date)
        if df is None or df.empty:
            return date_str, 0, "no data"

        out = pd.DataFrame()
        out["symbol"] = df["ts_code"].astype(str).map(normalize_symbol)
        out["date"] = pd.to_datetime(date_str)
        out["adj_factor"] = pd.to_numeric(df["adj_factor"], errors="coerce")

        out = out.dropna(subset=["symbol", "adj_factor"])
        out = out[out["symbol"] != ""]
        rows = write_partition(out, "adj_factor", date_str)
        return date_str, rows, ""
    except Exception as e:
        return date_str, 0, str(e)


def worker_fetch_daily_basic(date_str: str, rate_limiter: RateLimiter) -> tuple[str, int, str]:
    """Fetch one day of daily_basic data."""
    rate_limiter.wait()
    try:
        pro = _make_pro()
        ts_date = date_str.replace("-", "")
        df = pro.daily_basic(trade_date=ts_date)
        if df is None or df.empty:
            return date_str, 0, "no data"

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

        out["pe_lyr"] = None
        out = out.dropna(subset=["symbol"])
        out = out[out["symbol"] != ""]
        rows = write_partition(out, "daily_basic", date_str)
        return date_str, rows, ""
    except Exception as e:
        return date_str, 0, str(e)


def worker_fetch_money_flow(date_str: str, rate_limiter: RateLimiter) -> tuple[str, int, str]:
    """Fetch one day of money flow data."""
    rate_limiter.wait()
    try:
        pro = _make_pro()
        ts_date = date_str.replace("-", "")
        df = pro.moneyflow(trade_date=ts_date)
        if df is None or df.empty:
            return date_str, 0, "no data"

        out = pd.DataFrame()
        out["symbol"] = df["ts_code"].astype(str).map(normalize_symbol)
        out["date"] = pd.to_datetime(date_str)

        col_map = {
            "buy_sm_vol": "net_inflow",
            "buy_sm_amount": "net_inflow",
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
        rows = write_partition(out, "money_flow", date_str)
        return date_str, rows, ""
    except Exception as e:
        return date_str, 0, str(e)


def worker_fetch_margin_trading(date_str: str, rate_limiter: RateLimiter) -> tuple[str, int, str]:
    """Fetch one day of margin trading data."""
    rate_limiter.wait()
    try:
        pro = _make_pro()
        ts_date = date_str.replace("-", "")
        df = pro.margin(trade_date=ts_date)
        if df is None or df.empty:
            return date_str, 0, "no data"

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
        rows = write_partition(out, "margin_trading", date_str)
        return date_str, rows, ""
    except Exception as e:
        return date_str, 0, str(e)


# ── Parallel fill orchestrator ────────────────────────────────────

def parallel_fill(table: str, missing_dates: list[str], worker_func,
                  rate_limiter: RateLimiter, workers: int = 10,
                  total_dates: int = 0) -> int:
    """Fill missing dates in parallel using ThreadPoolExecutor."""
    logger.info("Filling %s: %d dates with %d workers", table, len(missing_dates), workers)

    total_rows = 0
    errors = 0
    done = 0
    total = len(missing_dates)
    lock = threading.Lock()
    last_report = [0]

    def report_progress():
        # NOTE: called WITH lock held by caller (process_one)
        done_sofar = done
        pct = done_sofar / total * 100 if total > 0 else 0
        logger.info("  %s %d/%d (%.0f%%) %d rows, %d errors",
                    table, done_sofar, total, pct, total_rows, errors)

    def process_one(date_str: str) -> int:
        nonlocal total_rows, errors, done
        _, rows, err = worker_func(date_str, rate_limiter)
        with lock:
            total_rows += rows
            if err:
                errors += 1
            done += 1
            if done % 50 == 0 or done == total:
                report_progress()
        return rows

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(process_one, missing_dates))

    logger.info("%s done: %d rows, %d errors", table, total_rows, errors)
    return total_rows


def preview_gaps():
    """Show current data coverage and gaps."""
    stock_days = get_local_trading_days()
    if not stock_days:
        logger.warning("No stock_daily data found!")
        return

    tables = [
        ("stock_valuation", 2013, "⭐ Critical"),
        ("adj_factor", 2013, "⭐ Critical"),
        ("daily_basic", 2018, "⭐ Critical"),
        ("money_flow", 2020, "🔷 Important"),
        ("margin_trading", 2020, "🔷 Important"),
    ]

    print(f"\n{'Table':<20} {'Have':>6} {'Missing':>8} {'Range':<30} {'Priority'}")
    print("-" * 80)

    total_missing = 0
    for table, start_year, priority in tables:
        existing = get_existing_dates(table)
        expected = {d for d in stock_days if d >= f"{start_year}-01-01"}
        missing = sorted(expected - existing)
        have = len(existing)

        if existing:
            sorted_ex = sorted(existing)
            rng = f"{sorted_ex[0]} ~ {sorted_ex[-1]}"
        else:
            rng = "NO DATA"

        warn = " ⚠" if len(missing) > 100 else ""
        print(f"{table:<20} {have:>6} {len(missing):>8}{warn}  {rng:<30} {priority}")
        total_missing += len(missing)

    print("-" * 80)
    print(f"{'TOTAL':<20} {'':>6} {total_missing:>8}")
    print()

    # Per-table details
    for table, start_year, _ in tables:
        existing = get_existing_dates(table)
        expected = {d for d in stock_days if d >= f"{start_year}-01-01"}
        missing = sorted(expected - existing)
        if missing:
            print(f"  {table}: {len(missing)} dates to fill ({missing[0]} ~ {missing[-1]})")
        else:
            print(f"  {table}: ✓ complete")

    total_calls = total_missing
    print(f"\nEstimated time (Tushare @ {total_calls} calls, 200/min): ~{total_calls // 200} min")


# ── Main ──────────────────────────────────────────────────────────

TABLE_CONFIG = {
    "stock_valuation": (2013, worker_fetch_stock_valuation, "stock_valuation"),
    "adj_factor": (2013, worker_fetch_adj_factor, "adj_factor"),
    "daily_basic": (2018, worker_fetch_daily_basic, "daily_basic"),
    "money_flow": (2020, worker_fetch_money_flow, "money_flow"),
    "margin_trading": (2014, worker_fetch_margin_trading, "margin_trading"),
}


def main():
    parser = argparse.ArgumentParser(description="Parallel data gap filler")
    parser.add_argument("--preview", action="store_true", help="Preview gaps")
    parser.add_argument("--table", type=str, choices=list(TABLE_CONFIG.keys()) + ["all"])
    parser.add_argument("--all", action="store_true", help="Fill all tables")
    parser.add_argument("--workers", type=int, default=10, help="Parallel workers")
    parser.add_argument("--max-dates", type=int, default=0, help="Max dates per table (test)")
    args = parser.parse_args()

    if args.preview or (not args.table and not args.all):
        preview_gaps()
        return

    stock_days = get_local_trading_days()
    if not stock_days:
        logger.error("No stock_daily data!")
        return

    rate_limiter = RateLimiter(max_calls=200)

    tables_to_fill = list(TABLE_CONFIG.items())
    if args.table and args.table != "all":
        tables_to_fill = [(k, v) for k, v in tables_to_fill if k == args.table]

    for table, (start_year, worker_func, label) in tables_to_fill:
        existing = get_existing_dates(table)
        expected = {d for d in stock_days if d >= f"{start_year}-01-01"}
        missing = sorted(expected - existing)

        if not missing:
            logger.info("%s: ✓ complete (%d dates)", table, len(existing))
            continue

        if args.max_dates > 0:
            missing = missing[:args.max_dates]

        logger.info("=" * 60)
        logger.info("%s: %d dates (%s ~ %s)", table, len(missing), missing[0], missing[-1])
        logger.info("=" * 60)

        try:
            rows = parallel_fill(table, missing, worker_func, rate_limiter,
                                workers=args.workers)
            logger.info("✓ %s: %d rows", table, rows)
        except Exception as e:
            logger.error("✗ %s: %s", table, e)

    # Final summary
    print()
    print("=" * 60)
    print("FILL SUMMARY")
    print("=" * 60)
    for table, _ in tables_to_fill:
        existing = get_existing_dates(table)
        logger.info("  %s: %d partitions", table, len(existing))


if __name__ == "__main__":
    main()
