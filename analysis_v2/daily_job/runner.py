"""日批因子计算 - 主入口

Usage:
    python -m analysis_v2.daily_job.runner --date 2026-04-25
    python -m analysis_v2.daily_job.runner
    python -m analysis_v2.daily_job.runner --start-date 2026-04-01 --end-date 2026-04-25
"""

import argparse
import logging
import re
import sys
import time
from datetime import datetime, timedelta
from typing import List, Optional

import pandas as pd

from analysis_v2.core.config import (
    LOOKBACK_DAYS, FACTOR_CACHE_DIR,
    LOG_LEVEL, LOG_FORMAT,
)
from .config import DEFAULT_SYMBOLS
from .factor_computer import FactorComputer
from .data_loader import DataLoader, format_raw_data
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
    from ..factors.qlib_factors import clear_qlib_cache
    clear_qlib_cache()
    computer = FactorComputer()
    result = computer.compute(date, symbols)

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
    raw_df = format_raw_data(date, symbols)
    if not raw_df.empty:
        factors_df = factors_df.merge(raw_df, on=["date", "symbol"], how="left")
        logger.info("  Added %d raw columns", len([c for c in factors_df.columns if c.startswith("raw_")]))

    meta = {
        "status": "success",
        "symbol_count": int(factors_df["symbol"].nunique()) if "symbol" in factors_df.columns else 0,
        "factor_count": len([c for c in factors_df.columns if c not in ("date", "symbol") and not c.startswith("raw_")]),
        "raw_data_columns": len([c for c in factors_df.columns if c.startswith("raw_")]),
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


def run_range(
    start_date: str,
    end_date: str,
    symbols: Optional[List[str]] = None,
    force_refresh: bool = False,
) -> dict:
    """连续多天执行日批因子计算，共享进程内缓存

    策略：预先以最后日期 + 足够回溯天数一次性加载全部数据，
    然后逐日期计算因子。Router 内存缓存确保后续日期复用数据。

    Args:
        start_date: 开始日期 YYYY-MM-DD
        end_date: 结束日期 YYYY-MM-DD
        symbols: 股票列表，默认使用 DEFAULT_SYMBOLS
        force_refresh: 是否强制刷新（忽略缓存）

    Returns:
        所有日期的计算结果汇总
    """
    symbols = symbols or DEFAULT_SYMBOLS
    overall_start = time.time()

    dates = _get_trading_dates(start_date, end_date)
    logger.info("Running daily job for %d dates: %s -> %s", len(dates), start_date, end_date)

    store = FactorStore(FACTOR_CACHE_DIR)

    # Step 0: 预加载全部数据
    # 1) 非日期相关数据源（financial, industry, stock_info, dividend, north_holdings 等）
    #    只加载一次，Router 内存缓存后续全部复用
    # 2) 日期相关数据源（daily, valuation）用最远日期 + 最大 count 加载一次，
    #    然后为每个日期预热缓存 key，确保因子计算时零 API 调用
    last_date = dates[-1] if dates else end_date
    logger.info("Preloading all data sources (phase 1: bulk load for date=%s)", last_date)
    preload_start = time.time()
    loader = DataLoader()
    loader.load_all(last_date, symbols)
    logger.info("Bulk preload complete in %.1fs", time.time() - preload_start)

    logger.info("Pre-warming per-date daily/valuation caches for %d dates", len(dates))
    warm_start = time.time()
    _warm_date_caches(dates, symbols)
    logger.info("Per-date cache warm complete in %.1fs", time.time() - warm_start)

    results = []
    for i, date in enumerate(dates):
        logger.info("\n[%d/%d] Processing date: %s", i + 1, len(dates), date)

        if store.exists(date, category="factors") and not force_refresh:
            meta = store.read_meta(date)
            logger.info("Factor cache already exists for %s, skipping. Meta: %s", date, meta)
            results.append({"status": "already_exists", "date": date, "meta": meta})
            continue

        from ..factors.qlib_factors import clear_qlib_cache
        clear_qlib_cache()
        result = _compute_one_day(date, symbols, force_refresh)
        results.append(result)

    elapsed = time.time() - overall_start
    success_count = sum(1 for r in results if r.get("status") == "success")
    skip_count = sum(1 for r in results if r.get("status") == "already_exists")
    error_count = sum(1 for r in results if r.get("status") == "error")

    logger.info("\n" + "=" * 60)
    logger.info("All done in %.1fs | success=%d, skipped=%d, errors=%d",
                elapsed, success_count, skip_count, error_count)
    logger.info("=" * 60)

    return {
        "status": "done",
        "start_date": start_date,
        "end_date": end_date,
        "date_count": len(dates),
        "success": success_count,
        "skipped": skip_count,
        "errors": error_count,
        "elapsed": elapsed,
        "results": results,
    }


def _get_trading_dates(start_date: str, end_date: str) -> List[str]:
    """获取日期范围内的所有交易日（简化：跳过周末）"""
    start = datetime.strptime(start_date, "%Y-%m-%d")
    end = datetime.strptime(end_date, "%Y-%m-%d")
    dates = []
    current = start
    while current <= end:
        if current.weekday() < 5:
            dates.append(current.strftime("%Y-%m-%d"))
        current += timedelta(days=1)
    return dates


def _warm_date_caches(dates: List[str], symbols: List[str]) -> None:
    """为所有日期相关数据预热 Router 缓存（零 API 调用）。

    策略：从预加载的全量数据中切片/复制，直接写入 Router 缓存。
    覆盖 get_stock_daily、get_valuation、get_north_money_holdings 等
    被因子和 format_raw_data 以不同 end_date 参数调用的情况。

    Args:
        dates: 交易日列表
        symbols: 股票代码列表
    """
    from ..data.abstract_data_source import DataSourceContext
    from ..core.cache.memory import make_cache_key
    import pandas as pd

    ds = DataSourceContext.get_data_source()
    last_date = dates[-1] if dates else None
    if not last_date:
        return

    warm_entries = {}
    for symbol in symbols:
        # === 1. get_stock_daily：切片预热 ===
        # Router 传参: (symbol, start_date, end_date, count, adjust)
        full_data = ds.get_stock_daily(symbol, end_date=last_date, count=400, adjust="qfq")
        if not full_data.empty:
            for date in dates:
                date_ts = pd.Timestamp(date)
                subset = full_data[full_data.index <= date_ts]
                if len(subset) == 0:
                    continue
                # 因子 key: (symbol, None, date, 300, "qfq")
                key = make_cache_key("get_stock_daily", symbol, None, date, 300, "qfq")
                warm_entries[key] = subset.tail(300).copy()
                # format_raw_data key: (symbol, None, date, 400, "qfq")
                key = make_cache_key("get_stock_daily", symbol, None, date, 400, "qfq")
                warm_entries[key] = subset.tail(400).copy()

        # === 2. get_valuation：切片预热 ===
        # Router 传参: (symbol, start_date, end_date)
        full_val = ds.get_valuation(symbol, end_date=last_date)
        if not full_val.empty:
            for date in dates:
                date_ts = pd.Timestamp(date)
                subset = full_val[full_val.index <= date_ts]
                if len(subset) == 0:
                    continue
                # style_value 因子 key: (symbol, None, date)
                key = make_cache_key("get_valuation", symbol, None, date)
                warm_entries[key] = subset.tail(300).copy()

        # === 3. get_north_money_holdings：复制预热 ===
        # Router 传参: (symbol, start_date, end_date)
        full_north = ds.get_north_money_holdings(symbol)
        if not full_north.empty:
            for date in dates:
                # northbound 因子 key: (symbol, None, date)
                key = make_cache_key("get_north_money_holdings", symbol, None, date)
                warm_entries[key] = full_north.copy()

    if warm_entries:
        if hasattr(ds, 'warm'):
            ds.warm(warm_entries)
            logger.info("  Warmed %d cache entries for %d symbols × %d dates",
                        len(warm_entries), len(symbols), len(dates))
        else:
            logger.warning("  DataSource has no warm() method, per-date cache warm skipped")


def _compute_one_day(
    date: str,
    symbols: List[str],
    force_refresh: bool,
) -> dict:
    """计算单天因子（数据已通过 DataLoader 预加载到 Router 缓存）"""
    start_time = time.time()
    store = FactorStore(FACTOR_CACHE_DIR)

    computer = FactorComputer()
    result = computer.compute(date, symbols)

    factors_df = result.df
    errors = result.errors

    if errors:
        logger.warning("Factor computation errors (%d):", len(errors))
        for err in errors[:10]:
            logger.warning("  %s: %s", err.get("factor", "unknown"), err.get("error", ""))

    if factors_df.empty:
        logger.error("No factors computed for %s", date)
        return {"status": "error", "reason": "no_factors_computed", "date": date, "errors": errors}

    raw_df = format_raw_data(date, symbols)
    if not raw_df.empty:
        factors_df = factors_df.merge(raw_df, on=["date", "symbol"], how="left")

    meta = {
        "status": "success",
        "symbol_count": int(factors_df["symbol"].nunique()) if "symbol" in factors_df.columns else 0,
        "factor_count": len([c for c in factors_df.columns if c not in ("date", "symbol") and not c.startswith("raw_")]),
        "raw_data_columns": len([c for c in factors_df.columns if c.startswith("raw_")]),
    }
    store.write(date, factors_df, meta)

    elapsed = time.time() - start_time
    logger.info("Done %s in %.1fs | factors=%d, symbols=%d",
                date, elapsed, meta["factor_count"], meta["symbol_count"])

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
    parser.add_argument("--start-date", type=str, help="开始日期 YYYY-MM-DD（与 --end-date 配合使用）")
    parser.add_argument("--end-date", type=str, help="结束日期 YYYY-MM-DD（与 --start-date 配合使用）")
    parser.add_argument("--force", action="store_true", help="强制刷新")
    parser.add_argument("--verbose", action="store_true", help="详细日志")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if LOG_LEVEL == "DEBUG" else logging.INFO,
        format=LOG_FORMAT,
    )

    # 校验日期格式
    for date in filter(None, [args.date, args.start_date, args.end_date]):
        if not re.match(r'^\d{4}-\d{2}-\d{2}$', date):
            parser.error(f'Invalid date format: {date}, expected YYYY-MM-DD')

    if args.start_date and args.end_date:
        result = run_range(
            start_date=args.start_date,
            end_date=args.end_date,
            force_refresh=args.force,
        )
    else:
        date = args.date or datetime.now().strftime("%Y-%m-%d")
        result = run_daily(
            date=date,
            force_refresh=args.force,
        )

    logger.info("Result: %s", result)
    return 0 if result.get("status") in ("success", "done") else 1


if __name__ == "__main__":
    sys.exit(main())
