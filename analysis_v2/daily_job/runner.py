"""日批因子计算 - 主入口

Usage:
    python -m analysis_v2.daily_job.runner --date 2026-04-25
    python -m analysis_v2.daily_job.runner
"""

import argparse
import logging
import sys
import time
from datetime import datetime
from typing import List, Optional

import pandas as pd

from analysis_v2.core.config import (
    LOOKBACK_DAYS, FACTOR_CACHE_DIR,
    LOG_LEVEL, LOG_FORMAT,
)
from .config import DEFAULT_SYMBOLS
from .factor_computer import FactorComputer
from .data_loader import DataLoader
from ..core.cache import FactorStore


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

    logger.info("=" * 60)
    logger.info("日批因子计算: date=%s, symbols=%d", date, len(symbols))
    logger.info("=" * 60)

    store = FactorStore(FACTOR_CACHE_DIR)

    if store.exists(date, category="factors") and not force_refresh:
        meta = store.read_meta(date)
        logger.info("Factor cache already exists for %s, skipping. Meta: %s", date, meta)
        return {"status": "already_exists", "date": date, "meta": meta}

    logger.info("Step 1: Loading all data...")
    loader = DataLoader()
    loader.load_all(date, symbols)

    if not loader.has_data:
        logger.error("No daily data loaded, aborting")
        return {"status": "error", "reason": "no_daily_data"}

    logger.info("Step 2: Computing factors...")
    computer = FactorComputer()
    result = computer.compute(date, symbols, data_loader=loader)

    factors_df = result.df
    errors = result.errors

    if errors:
        logger.warning("Factor computation errors (%d):", len(errors))
        for err in errors[:10]:
            logger.warning("  %s: %s", err.get("factor", "unknown"), err.get("error", ""))

    if factors_df.empty:
        logger.error("No factors computed, aborting")
        return {"status": "error", "reason": "no_factors_computed", "errors": errors}

    logger.info("  Computed %d factors for %d symbols",
                len([c for c in factors_df.columns if c not in ("date", "symbol")]),
                factors_df["symbol"].nunique() if "symbol" in factors_df.columns else 0)

    logger.info("Step 3: Writing factor cache...")
    raw_df = loader.get_raw_data(date, symbols)
    if not raw_df.empty:
        factors_df = factors_df.merge(raw_df, on=["date", "symbol"], how="left")
        logger.info("  Added %d raw columns", len([c for c in factors_df.columns if c.startswith("raw_")]))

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
        "errors": errors,
    }


def main():
    parser = argparse.ArgumentParser(description="日批因子计算")
    parser.add_argument("--date", type=str, help="日期 YYYY-MM-DD，默认今天")
    parser.add_argument("--force", action="store_true", help="强制刷新")
    parser.add_argument("--verbose", action="store_true", help="详细日志")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if LOG_LEVEL == "DEBUG" else logging.INFO,
        format=LOG_FORMAT,
    )

    date = args.date or datetime.now().strftime("%Y-%m-%d")

    result = run_daily(
        date=date,
        force_refresh=args.force,
    )

    print(f"\nResult: {result}")
    return 0 if result.get("status") == "success" else 1


if __name__ == "__main__":
    sys.exit(main())
