"""
并行重算历史因子 — 仅补齐缺失因子列

用法:
    python scripts/recompute_factors.py --start-date 2022-06-01 --end-date 2026-05-04 [--workers 4]
"""
import argparse
import logging
import os
import sys
import time
from datetime import datetime
import multiprocessing as _mp
Pool = _mp.get_context("spawn").Pool
from pathlib import Path

import duckdb
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("recompute")

# 抑制底层日志
logging.getLogger("duckdb").setLevel(logging.WARNING)
logging.getLogger("analysis_v2").setLevel(logging.WARNING)
logging.getLogger("py_mini_racer").setLevel(logging.ERROR)
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

import os
os.environ["TQDM_DISABLE"] = "1"
import pyarrow.parquet as pq
import glob

from analysis_v2.factor_compute.data import init_data_source
from analysis_v2.factor_compute.runner import (
    FACTOR_CACHE_DIR,
    _get_symbols_with_data,
    _check_date_has_data,
)
from analysis_v2.factor_compute.computer import FactorComputer
from analysis_v2.core.cache import FactorStore
from analysis_v2.factors.base import FactorRegistry
from analysis_v2.factor_compute.raw_formatter import format_raw_data
from analysis_v2.factor_compute.config import POSTPROCESS
from analysis_v2.data.session_cache import SessionDataSource
from analysis_v2.data.abstract_data_source import DataSourceContext


def get_full_factor_set() -> list[str]:
    """获取当前注册的全部非 intraday 因子"""
    factors = []
    for f in FactorRegistry.list_factors():
        try:
            inst = FactorRegistry.get(f)
            if inst is not None and inst.category != "intraday":
                factors.append(f)
        except ValueError:
            continue
    return factors


def get_existing_columns(date: str) -> set:
    """获取某日期 parquet 已有的因子列"""
    date_dir = FACTOR_CACHE_DIR / date[:4] / date
    parquet_file = date_dir / "factors.parquet"
    if not parquet_file.exists():
        return set()
    try:
        schema = pq.read_schema(str(parquet_file))
        return set(schema.names) - {"date", "symbol"}
    except Exception:
        return set()


def compute_date_factors(args: tuple) -> dict:
    """计算单个日期的缺失因子（在子进程中运行）"""
    date, symbols, all_factors, force = args
    t0 = time.time()

    store = FactorStore(FACTOR_CACHE_DIR)

    # 确定需要计算的因子
    existing = get_existing_columns(date) if not force else set()
    needed = [f for f in all_factors if f not in existing]

    if not needed:
        return {"date": date, "status": "skip", "n_factors": len(existing),
                "time": 0}

    try:
        # 初始化数据源 + 会话缓存层（预加载数据到内存，消除重复 Parquet IO）
        base_ds = init_data_source("data_cache/market_data")
        session = SessionDataSource(base_ds, symbols, end_date=date)
        DataSourceContext.set_data_source(session)

        try:
            # 计算缺失因子
            computer = FactorComputer(factor_names=needed, postprocess=POSTPROCESS)
            result = computer.compute(date, symbols)
        finally:
            DataSourceContext.set_data_source(base_ds)

        if result.df.empty:
            logger.warning("[%s] No factors computed", date)
            return {"date": date, "status": "error", "time": time.time()-t0,
                    "reason": "no_factors"}

        # 获取原始数据列
        raw_df = format_raw_data(date, symbols)
        if not raw_df.empty:
            combined = result.df.merge(raw_df, on=["date", "symbol"], how="left")
        else:
            combined = result.df

        # 如果有已有的 parquet，合并新旧列
        if existing and not force:
            old_path = store.get_date_dir(date) / "factors.parquet"
            if old_path.exists():
                try:
                    old_df = pd.read_parquet(old_path)
                    # 合并: 新列从 combined 取，旧列从 old_df 取
                    merged = old_df.merge(
                        combined, on=["date", "symbol"], how="outer", suffixes=("", "_new")
                    )
                    # 对同名列，优先用新值
                    for c in needed:
                        if f"{c}_new" in merged.columns:
                            merged[c] = merged[f"{c}_new"].fillna(merged[c])
                            merged.drop(columns=[f"{c}_new"], inplace=True)
                    combined = merged
                except Exception as e:
                    logger.warning("[%s] Merge failed, using new: %s", date, e)

        # 写入
        meta = {
            "symbol_count": int(combined["symbol"].nunique()),
            "factor_count": len([c for c in combined.columns
                                 if c not in ("date", "symbol") and not c.startswith("raw_")]),
            "date_has_trading_data": _check_date_has_data("data_cache/market_data", date),
            "postprocess": result.postprocess,
            "recomputed_at": datetime.now().isoformat(),
            "recomputed_factors": list(needed),
        }
        store.write(date, combined, meta)

        elapsed = time.time() - t0
        n_new = len(needed)
        n_total = meta["factor_count"]
        return {"date": date, "status": "success", "n_new": n_new,
                "n_total": n_total, "time": elapsed,
                "n_symbols": int(combined["symbol"].nunique())}

    except Exception as e:
        elapsed = time.time() - t0
        logger.error("[%s] Failed: %s", date, e)
        return {"date": date, "status": "error", "time": elapsed, "error": str(e)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-date", default="2022-06-01")
    parser.add_argument("--end-date", default="2026-05-04")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--min-days", type=int, default=300)
    parser.add_argument("--symbols", nargs="*",
                        help="Symbol list (auto-discover if empty)")
    parser.add_argument("--limit-dates", type=int, default=0,
                        help="Process only first N dates (for testing)")
    parser.add_argument("--skip-alpha", action="store_true",
                        help="Skip alpha factors (alpha101/alpha191) for faster computation")
    parser.add_argument("--max-symbols", type=int, default=0,
                        help="Limit symbol universe to top N most traded stocks")
    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("Factor Recompute: %s ~ %s", args.start_date, args.end_date)
    logger.info("Workers: %d, Force: %s", args.workers, args.force)
    logger.info("=" * 60)

    # 1. 数据源 + 因子列表
    init_data_source("data_cache/market_data")
    all_factors = get_full_factor_set()
    if args.skip_alpha:
        all_factors = [f for f in all_factors if not f.startswith("alpha")]
        logger.info("Core factor set (no alpha): %d factors", len(all_factors))
    else:
        logger.info("Full factor set: %d factors", len(all_factors))

    # 2. 股票池
    if args.symbols:
        symbols = args.symbols
    else:
        syms = _get_symbols_with_data("data_cache/market_data",
                                      min_days=args.min_days)
        symbols = [s["symbol"] for s in syms]
    if args.max_symbols > 0 and len(symbols) > args.max_symbols:
        symbols = symbols[:args.max_symbols]
    logger.info("Symbol universe: %d stocks", len(symbols))

    # 3. 日期范围 - 直接从 parquet 获取有数据的日期
    _con = duckdb.connect()
    _result = _con.execute(
        "SELECT DISTINCT date::VARCHAR FROM 'data_cache/market_data/daily/stock_daily/**/*.parquet' "
        "WHERE date >= ? AND date <= ? ORDER BY date",
        [args.start_date, args.end_date]
    ).fetchall()
    _con.close()
    valid_dates = [r[0] for r in _result]

    if args.limit_dates > 0:
        valid_dates = valid_dates[:args.limit_dates]

    logger.info("Trading dates: %d", len(valid_dates))

    # 4. 筛选需要处理的日期
    if not args.force:
        todo = []
        for d in valid_dates:
            existing = get_existing_columns(d)
            missing = len(all_factors) - len(existing)
            if missing > 0 or len(existing) == 0:
                todo.append(d)
        logger.info("Dates needing recompute: %d / %d",
                     len(todo), len(valid_dates))
    else:
        todo = valid_dates
        logger.info("Force: processing all %d dates", len(todo))

    if not todo:
        logger.info("ALL DATES COMPLETE!")
        return

    # 5. 并行处理
    work_args = [(d, symbols, all_factors, args.force) for d in todo]
    total = len(work_args)
    t_start = time.time()
    results = []

    if args.workers > 1:
        with Pool(processes=args.workers) as pool:
            for i, result in enumerate(pool.imap_unordered(
                    compute_date_factors, work_args, 1)):
                results.append(result)
                _log_progress(i + 1, total, result, t_start)
    else:
        for i, w in enumerate(work_args):
            result = compute_date_factors(w)
            results.append(result)
            _log_progress(i + 1, total, result, t_start)

    # 6. 汇总
    _print_summary(results, total, t_start)


def _log_progress(done: int, total: int, result: dict, t_start: float):
    elapsed = time.time() - t_start
    rate = done / elapsed if elapsed > 0 else 0
    eta = (total - done) / rate if rate > 0 else 0

    status_icon = {"success": "OK", "skip": "--", "error": "EE"}.get(
        result["status"], "??")
    detail = ""
    if result["status"] == "success":
        detail = f"new={result.get('n_new', 0)} total={result.get('n_total', 0)} sym={result.get('n_symbols', 0)}"
    elif result["status"] == "skip":
        detail = f"{result.get('n_factors', 0)} factors"
    elif result["status"] == "error":
        detail = str(result.get("error", ""))[:60]

    logger.info(
        "[%3d/%d] %s %s | %s | %.0fs | %.1f/min ETA=%.0fmin",
        done, total, result["date"], status_icon,
        detail, result.get("time", 0), rate * 60, eta / 60,
    )


def _print_summary(results: list, total: int, t_start: float):
    t_total = time.time() - t_start
    n_success = sum(1 for r in results if r["status"] == "success")
    n_skip = sum(1 for r in results if r["status"] == "skip")
    n_error = sum(1 for r in results if r["status"] == "error")

    new_factors = sum(r.get("n_new", 0) for r in results)
    total_time = sum(r.get("time", 0) for r in results)

    logger.info("=" * 60)
    logger.info("SUMMARY: %d total | %d success | %d skip | %d error",
                 total, n_success, n_skip, n_error)
    logger.info("New factor-dates computed: %d", new_factors)
    logger.info("Wall time: %.0fs (%.1f min)", t_total, t_total / 60)
    logger.info("CPU time: %.0fs (%.1f min)", total_time, total_time / 60)
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
