"""离线因子计算入口

Usage:
    python -m analysis_v2.factor_compute.runner
    python -m analysis_v2.factor_compute.runner --date 2026-04-28
    python -m analysis_v2.factor_compute.runner --start-date 2026-04-01 --end-date 2026-04-28
"""
from __future__ import annotations


import argparse
import logging
import sys
import time
from pathlib import Path
from typing import List

import duckdb
import pandas as pd

from ..core.config import FACTOR_CACHE_DIR, LOOKBACK_DAYS, CACHE_DIR
from ..core.cache import FactorStore
from ..core.cache.store import _escape_sql_str
from ..data.abstract_data_source import DataSourceContext
from ..data.storage import StorageDataSource
from .computer import FactorComputer
from .config import DEFAULT_SYMBOLS, POSTPROCESS
from .data import init_data_source
from .raw_formatter import format_raw_data
from ..data.session_cache import SessionDataSource

logger = logging.getLogger(__name__)


def get_commercial_symbols() -> List[str]:
    """Get stock symbols from static commercial symbols list (913 stocks).

    Reads from data_cache/ml_data/factors/commercial_symbols.txt,
    one symbol per line in the format 000001.SZ / 600000.SH.
    """
    sym_file = CACHE_DIR / "ml_data" / "factors" / "commercial_symbols.txt"
    if not sym_file.exists():
        logger.warning("commercial_symbols.txt not found, falling back to market data")
        return [s["symbol"] for s in _get_symbols_with_data(
            str(CACHE_DIR / "market_data"), min_days=60
        )]

    with open(sym_file) as f:
        syms = sorted(line.strip() for line in f if line.strip() and not line.startswith("#"))
    logger.info("Commercial symbol count: %d", len(syms))
    return syms


def _get_symbols_with_data(data_dir: str, min_days: int = LOOKBACK_DAYS) -> List[dict]:
    base = str(Path(data_dir) / "daily" / "stock_daily")
    if not Path(base).exists():
        logger.warning("stock_daily directory not found: %s", base)
        return []
    con = duckdb.connect()
    safe_base = _escape_sql_str(base)
    query = f"""
        SELECT symbol, MIN(date) as first_date, MAX(date) as last_date,
               COUNT(DISTINCT date) as num_dates
        FROM '{safe_base}/**/*.parquet'
        GROUP BY symbol
        HAVING num_dates >= {min_days}
        ORDER BY num_dates DESC
    """
    rows = con.execute(query).fetchall()
    con.close()
    return [
        {"symbol": r[0], "first_date": str(r[1]), "last_date": str(r[2]), "num_dates": r[3]}
        for r in rows
    ]


def _get_available_dates(data_dir: str, symbols: List[str]) -> List[str]:
    base = str(Path(data_dir) / "daily" / "stock_daily")
    if not Path(base).exists():
        return []
    con = duckdb.connect()
    sym_list = ", ".join(f"'{_escape_sql_str(s)}'" for s in symbols)
    query = f"""
        SELECT DISTINCT date::VARCHAR as date_str
        FROM '{_escape_sql_str(base)}/**/*.parquet'
        WHERE symbol IN ({sym_list})
        ORDER BY date_str
    """
    rows = con.execute(query).fetchall()
    con.close()
    return [r[0] for r in rows]


def _generate_date_range(start: str, end: str) -> List[str]:
    return pd.date_range(start=start, end=end, freq="D").strftime("%Y-%m-%d").tolist()


def _check_date_has_data(data_dir: str, date: str) -> bool:
    """Check if stock_daily has any data for the given date."""
    base = str(Path(data_dir) / "daily" / "stock_daily")
    if not Path(base).exists():
        return False
    con = duckdb.connect()
    try:
        r = con.execute(f"SELECT COUNT(*) FROM '{_escape_sql_str(base)}/**/*.parquet' WHERE date = '{_escape_sql_str(date)}'").fetchone()
        return r is not None and r[0] > 0
    except Exception:
        return False
    finally:
        con.close()


def compute_factors(date: str, symbols: List[str], force: bool = False,
                    data_dir: str | None = None, hot_update: bool = False) -> dict:
    if data_dir is None:
        data_dir = str(CACHE_DIR / "market_data")
    """计算指定日期的因子值。

    无 --force：计算并合并已有文件（只更新本次计算的列，保留其他列）。
    有 --force：完整覆盖已有文件。
    hot_update: 热更新模式，跳过进程内缓存，每次读取都走磁盘，适用于
                与数据下载程序并发运行时的场景。
    """
    store = FactorStore(FACTOR_CACHE_DIR)
    has_data = _check_date_has_data(data_dir, date)
    if not has_data:
        logger.warning("No stock_daily data for %s — factor values derived from historical window only", date)

    # ── 会话缓存层：预加载数据到内存，避免 1016 因子 × N 股票的重复 Parquet IO ──
    base_ds = DataSourceContext.get_data_source()
    if hot_update and hasattr(base_ds, "set_hot_update"):
        base_ds.set_hot_update(True)
    session = SessionDataSource(base_ds, symbols, end_date=date)
    DataSourceContext.set_data_source(session)
    try:
        computer = FactorComputer()
        result = computer.compute(date, symbols)

        if result.df.empty:
            return {"status": "error", "date": date, "reason": "no_factors"}

        raw_df = format_raw_data(date, symbols)
    finally:
        DataSourceContext.set_data_source(base_ds)
    factors_df = result.df.merge(raw_df, on=["date", "symbol"], how="left") if not raw_df.empty else result.df

    # ── 合并已有文件（非 --force 时）：原子 merge + write ───
    meta = {
        "symbol_count": int(factors_df["symbol"].nunique()),
        "factor_count": len([c for c in factors_df.columns if c not in ("date", "symbol") and not c.startswith("raw_")]),
        "raw_data_columns": len([c for c in factors_df.columns if c.startswith("raw_")]),
        "date_has_trading_data": has_data,
        "postprocess": result.postprocess,
    }
    try:
        factors_df, _ = store.merge_and_write(
            date, factors_df, meta=meta, force=force,
            on=["date", "symbol"], preserve_old=["date", "symbol"],
        )
    except Exception as e:
        logger.error("merge_and_write failed: %s", e)
        return {"status": "error", "date": date, "reason": f"write_failed: {e}"}

    return {"status": "success", "date": date, "meta": meta}


def main():
    # Standalone entry point: python -m analysis_v2.factor_compute.runner.
    # For CLI integration see cli_run() below.
    parser = argparse.ArgumentParser(description="离线因子计算")
    parser.add_argument("--date", type=str, help="日期 YYYY-MM-DD")
    parser.add_argument("--start-date", type=str, help="开始日期")
    parser.add_argument("--end-date", type=str, help="结束日期")
    parser.add_argument("--data-dir", type=str, default=str(CACHE_DIR / "market_data"))
    parser.add_argument("--force", action="store_true", help="完整覆盖（默认只更新本次计算的列，合并保留其他列）")
    parser.add_argument("--min-days", type=int, default=LOOKBACK_DAYS, help="最少数据天数")
    parser.add_argument("--symbols", type=str, nargs="*", help="指定股票")
    parser.add_argument("--hot-update", action="store_true", help="热更新模式：跳过进程内缓存，适合与下载程序并行运行")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    logging.getLogger("duckdb").setLevel(logging.WARNING)

    init_data_source(args.data_dir)

    hot_update = args.hot_update

    if args.date or (args.start_date and args.end_date):
        if args.symbols:
            symbols = args.symbols
        else:
            symbols = get_commercial_symbols()
            logger.info("Using %d commercial symbols", len(symbols))

    if args.date:
        result = compute_factors(args.date, symbols, force=args.force, hot_update=hot_update)
        logger.info("Result: %s", result)
        return 0 if result["status"] == "success" else 1

    elif args.start_date and args.end_date:
        dates = _generate_date_range(args.start_date, args.end_date)
        for date in dates:
            result = compute_factors(date, symbols, force=args.force, hot_update=hot_update)
            logger.info("Result: %s", result)
        return 0

    else:
        symbols = get_commercial_symbols()
        if not symbols:
            logger.error("No commercial symbols available")
            return 1
        all_dates = _get_available_dates(args.data_dir, symbols)

        success = 0
        for date in all_dates:
            result = compute_factors(date, symbols, force=args.force, hot_update=hot_update)
            if result["status"] == "success":
                success += 1

        logger.info("Done: total=%d, success=%d", len(all_dates), success)
        return 0


def cli_run(args: argparse.Namespace) -> int:
    """CLI bridge: called by analysis-v2 factor compute subcommand."""
    data_dir = str(args.data_dir or CACHE_DIR / "market_data")
    init_data_source(data_dir)

    if args.symbols:
        symbols = [s.strip() for s in args.symbols.split(",")]
    else:
        symbols = get_commercial_symbols()

    hot_update = getattr(args, "hot_update", False)

    if args.date:
        result = compute_factors(args.date, symbols, force=args.force, data_dir=data_dir, hot_update=hot_update)
        logger.info("Result: %s", result)
        return 0 if result["status"] == "success" else 1

    if args.start and args.end:
        dates = _generate_date_range(args.start, args.end)
        for date in dates:
            result = compute_factors(date, symbols, force=args.force, data_dir=data_dir, hot_update=hot_update)
            logger.info("Result: %s", result)
        return 0

    logger.error("No date range specified")
    return 1


if __name__ == "__main__":
    sys.exit(main())
