"""日批因子计算 - 主入口

Usage:
    python -m analysis_v2.daily_job.runner --date 2026-04-25
    python -m analysis_v2.daily_job.runner --date 2026-04-25 --symbols 000001.SZ 000002.SZ
    python -m analysis_v2.daily_job.runner --latest
"""

import argparse
import logging
import sys
import time
from datetime import datetime
from typing import List, Optional

import pandas as pd

from .config import DEFAULT_SYMBOLS, LOOKBACK_DAYS
from .factor_computer import FactorComputer
from .cache_store import FactorStore


def _init_data_source():
    """初始化数据源"""
    try:
        from ..data.akshare_adapter import init_akshare_data_source
        init_akshare_data_source()
    except ImportError:
        try:
            from ..data import init_data_source
            init_data_source()
        except Exception as e:
            logger.warning("Failed to init data source: %s", e)
            raise


def _load_daily_data(symbols: List[str], count: int = LOOKBACK_DAYS) -> dict:
    """加载日线数据

    Returns:
        Dict[symbol, DataFrame]
    """
    from ..data import get_stock_daily_batch

    logger.info("Loading daily data for %d symbols (lookback=%d days)...", len(symbols), count)
    daily_data = get_stock_daily_batch(symbols, count=count)
    logger.info("  Loaded %d symbols", len(daily_data))
    return daily_data


logger = logging.getLogger(__name__)


def run_daily(
    date: str,
    symbols: Optional[List[str]] = None,
    force_refresh: bool = False,
) -> dict:
    """执行日批因子计算

    Args:
        date: 日期 YYYY-MM-DD
        symbols: 股票列表，默认使用 DEFAULT_SYMBOLS
        force_refresh: 是否强制刷新（忽略缓存）

    Returns:
        计算结果摘要
    """
    symbols = symbols or DEFAULT_SYMBOLS
    start_time = time.time()

    _init_data_source()

    logger.info("=" * 60)
    logger.info("日批因子计算: date=%s, symbols=%d", date, len(symbols))
    logger.info("=" * 60)

    store = FactorStore()

    if store.exists(date) and not force_refresh:
        meta = store.read_meta(date)
        logger.info("Factor cache already exists for %s, skipping. Meta: %s", date, meta)
        return {"status": "already_exists", "date": date, "meta": meta}

    daily_data = _load_daily_data(symbols)

    if not daily_data:
        logger.error("No daily data loaded, aborting")
        return {"status": "error", "reason": "no_daily_data"}

    logger.info("Step 2: Computing factors...")
    computer = FactorComputer()
    factors_df = computer.compute(date, symbols, daily_data)

    if factors_df.empty:
        logger.error("No factors computed, aborting")
        return {"status": "error", "reason": "no_factors_computed"}

    logger.info("  Computed %d factors for %d symbols",
                len([c for c in factors_df.columns if c not in ("date", "symbol")]),
                factors_df["symbol"].nunique() if "symbol" in factors_df.columns else 0)

    logger.info("Step 3: Writing factor cache...")
    meta = {
        "status": "success",
        "symbol_count": int(factors_df["symbol"].nunique()) if "symbol" in factors_df.columns else 0,
        "factor_count": len([c for c in factors_df.columns if c not in ("date", "symbol")]),
    }
    store.write(date, factors_df, meta)

    elapsed = time.time() - start_time
    logger.info("=" * 60)
    logger.info("Done in %.1fs", elapsed)
    logger.info("=" * 60)

    return {
        "status": "success",
        "date": date,
        "elapsed": elapsed,
        "symbol_count": meta["symbol_count"],
        "factor_count": meta["factor_count"],
    }


def main():
    parser = argparse.ArgumentParser(description="日批因子计算")
    parser.add_argument("--date", type=str, help="日期 YYYY-MM-DD")
    parser.add_argument("--latest", action="store_true", help="使用最新日期")
    parser.add_argument("--symbols", nargs="+", help="股票列表")
    parser.add_argument("--force", action="store_true", help="强制刷新")
    parser.add_argument("--verbose", action="store_true", help="详细日志")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if args.latest:
        date = datetime.now().strftime("%Y-%m-%d")
    elif args.date:
        date = args.date
    else:
        date = datetime.now().strftime("%Y-%m-%d")

    result = run_daily(
        date=date,
        symbols=args.symbols,
        force_refresh=args.force,
    )

    print(f"\nResult: {result}")
    return 0 if result.get("status") == "success" else 1


if __name__ == "__main__":
    sys.exit(main())
