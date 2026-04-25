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
from pathlib import Path
from typing import List, Optional

import pandas as pd

from .config import DEFAULT_SYMBOLS
from .data_loader import DataLoader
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

    # 初始化数据源
    _init_data_source()

    logger.info("=" * 60)
    logger.info("日批因子计算: date=%s, symbols=%d", date, len(symbols))
    logger.info("=" * 60)

    store = FactorStore()

    # 检查是否已计算
    if store.exists(date) and not force_refresh:
        meta = store.read_meta(date)
        logger.info("Factor cache already exists for %s, skipping. Meta: %s", date, meta)
        return {"status": "already_exists", "date": date, "meta": meta}

    # 1. 加载原始数据（自动缓存）
    logger.info("Step 1: Loading raw data...")
    loader = DataLoader()

    if force_refresh:
        loader.clear_cache(date)

    raw_data = loader.load_all(date, symbols)

    daily = raw_data.get("daily", pd.DataFrame())
    valuation = raw_data.get("valuation", pd.DataFrame())
    index_daily = raw_data.get("index_daily", pd.DataFrame())

    logger.info("  Daily data: %d rows", len(daily))
    logger.info("  Valuation data: %d rows", len(valuation))
    logger.info("  Index data: %d rows", len(index_daily))

    if daily.empty:
        logger.error("No daily data available, aborting")
        return {"status": "error", "reason": "no_daily_data"}

    # 2. 计算因子
    logger.info("Step 2: Computing factors...")
    computer = FactorComputer()
    factors_df = computer.compute(date, daily, valuation, index_daily)

    if factors_df.empty:
        logger.error("No factors computed, aborting")
        return {"status": "error", "reason": "no_factors_computed"}

    logger.info("  Computed %d factors for %d symbols",
                len([c for c in factors_df.columns if c not in ("date", "symbol")]),
                factors_df["symbol"].nunique() if "symbol" in factors_df.columns else 0)

    # 3. 写入缓存
    logger.info("Step 3: Writing factor cache...")
    meta = {
        "status": "success",
        "symbol_count": factors_df["symbol"].nunique() if "symbol" in factors_df.columns else 0,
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

    # 确定日期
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
