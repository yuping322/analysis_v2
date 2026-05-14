"""
并行重算历史因子 — 仅补齐缺失因子列
"""

from __future__ import annotations

import warnings

warnings.filterwarnings("ignore")

import logging
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import duckdb

_project_root = str(Path(__file__).resolve().parent.parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import pyarrow.parquet as pq

from analysis_v2.core.cache import FactorStore
from analysis_v2.core.config import CACHE_DIR
from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.data.session_cache import SessionDataSource
from analysis_v2.factor_compute.computer import FactorComputer
from analysis_v2.factor_compute.config import POSTPROCESS
from analysis_v2.factor_compute.data import init_data_source
from analysis_v2.factor_compute.raw_formatter import format_raw_data
from analysis_v2.factor_compute.runner import (
    FACTOR_CACHE_DIR,
    _check_date_has_data,
    get_commercial_symbols,
)
from analysis_v2.factors.base import FactorRegistry

logger = logging.getLogger("recompute")


def get_full_factor_set() -> list[str]:
    factors = []
    for f in FactorRegistry.list_factors():
        try:
            inst = FactorRegistry.get(f)
            if inst is not None and inst.category != "intraday":
                factors.append(f)
        except ValueError:
            continue
    return factors


def _get_nan_columns(date: str, parquet_file, cols: set) -> set:
    pf = pq.ParquetFile(str(parquet_file))
    total_rows = pf.metadata.num_rows
    if total_rows == 0:
        return set()
    col_to_idx = {c: i for i, c in enumerate(pf.schema_arrow.names)}
    nan_cols = set()
    for rg in range(pf.metadata.num_row_groups):
        for c in cols:
            if c in nan_cols:
                continue
            idx = col_to_idx.get(c)
            if idx is None:
                continue
            col_meta = pf.metadata.row_group(rg).column(idx)
            if col_meta.statistics is None:
                continue
            if col_meta.statistics.null_count < col_meta.num_values:
                continue
            nan_cols.add(c)
            break
    for c in nan_cols:
        logger.info("[%s] Column '%s' is all-null, will recompute", date, c)
    return nan_cols


def get_existing_columns(date: str, exclude_nan: bool = True) -> set:
    date_dir = FACTOR_CACHE_DIR / date[:4] / date
    parquet_file = date_dir / "factors.parquet"
    if not parquet_file.exists():
        return set()
    try:
        schema = pq.read_schema(str(parquet_file))
        cols = set(schema.names) - {"date", "symbol"}
        if exclude_nan and cols:
            try:
                nan_cols = _get_nan_columns(date, parquet_file, cols)
                cols -= nan_cols
            except Exception as e:
                logger.warning("[%s] NaN-column detection skipped: %s", date, e)
        return cols
    except FileNotFoundError:
        return set()
    except Exception as e:
        logger.critical(
            "[%s] Parquet file appears CORRUPTED: %s — schema read failed: %s",
            date,
            parquet_file,
            e,
        )
        corrupted_path = date_dir / f"factors.corrupted.{int(time.time())}.parquet"
        try:
            os.replace(str(parquet_file), str(corrupted_path))
            logger.warning("[%s] Renamed corrupted parquet to %s", date, corrupted_path)
        except Exception:
            pass
        return set()


def compute_date_factors(args: tuple) -> dict:
    date, symbols, all_factors, force = args
    t0 = time.time()

    store = FactorStore(FACTOR_CACHE_DIR)

    existing = get_existing_columns(date, exclude_nan=not force) if not force else set()
    needed = [f for f in all_factors if f not in existing]

    if not needed:
        return {"date": date, "status": "skip", "n_factors": len(existing), "time": 0}

    try:
        base_ds = init_data_source(str(CACHE_DIR / "market_data"))
        session = SessionDataSource(base_ds, symbols, end_date=date)
        DataSourceContext.set_data_source(session)

        try:
            computer = FactorComputer(factor_names=needed, postprocess=POSTPROCESS)
            result = computer.compute(date, symbols)
        finally:
            DataSourceContext.set_data_source(base_ds)

        if result.df.empty:
            logger.warning("[%s] No factors computed", date)
            return {
                "date": date,
                "status": "error",
                "time": time.time() - t0,
                "reason": "no_factors",
            }

        raw_df = format_raw_data(date, symbols)
        if not raw_df.empty:
            combined = result.df.merge(raw_df, on=["date", "symbol"], how="left")
        else:
            combined = result.df

        meta = {
            "symbol_count": int(combined["symbol"].nunique()),
            "factor_count": len(
                [
                    c
                    for c in combined.columns
                    if c not in ("date", "symbol") and not c.startswith("raw_")
                ]
            ),
            "date_has_trading_data": _check_date_has_data(
                str(CACHE_DIR / "market_data"), date
            ),
            "postprocess": result.postprocess,
            "recomputed_at": datetime.now().isoformat(),
            "recomputed_factors": list(needed),
        }

        try:
            combined, _ = store.merge_and_write(
                date,
                combined,
                meta=meta,
                force=force,
                on=["date", "symbol"],
                preserve_old=["date", "symbol"],
            )
        except Exception as e:
            logger.error("[%s] merge_and_write failed: %s", date, e)
            return {
                "date": date,
                "status": "error",
                "time": time.time() - t0,
                "reason": f"write_failed: {e}",
            }

        elapsed = time.time() - t0
        n_new = len(needed)
        n_total = meta["factor_count"]
        return {
            "date": date,
            "status": "success",
            "n_new": n_new,
            "n_total": n_total,
            "time": elapsed,
            "n_symbols": int(combined["symbol"].nunique()),
        }

    except Exception as e:
        elapsed = time.time() - t0
        logger.error("[%s] Failed: %s", date, e)
        return {"date": date, "status": "error", "time": elapsed, "error": str(e)}


def _log_progress(done: int, total: int, result: dict, t_start: float):
    elapsed = time.time() - t_start
    rate = done / elapsed if elapsed > 0 else 0
    eta = (total - done) / rate if rate > 0 else 0

    status_icon = {"success": "OK", "skip": "--", "error": "EE"}.get(
        result["status"], "??"
    )
    detail = ""
    if result["status"] == "success":
        detail = f"new={result.get('n_new', 0)} total={result.get('n_total', 0)} sym={result.get('n_symbols', 0)}"
    elif result["status"] == "skip":
        detail = f"{result.get('n_factors', 0)} factors"
    elif result["status"] == "error":
        detail = str(result.get("error", ""))[:60]

    logger.info(
        "[%3d/%d] %s %s | %s | %.0fs | %.1f/min ETA=%.0fmin",
        done,
        total,
        result["date"],
        status_icon,
        detail,
        result.get("time", 0),
        rate * 60,
        eta / 60,
    )


def _print_summary(results: list, total: int, t_start: float):
    t_total = time.time() - t_start
    n_success = sum(1 for r in results if r["status"] == "success")
    n_skip = sum(1 for r in results if r["status"] == "skip")
    n_error = sum(1 for r in results if r["status"] == "error")

    new_factors = sum(r.get("n_new", 0) for r in results)
    total_time = sum(r.get("time", 0) for r in results)

    logger.info("=" * 60)
    logger.info(
        "SUMMARY: %d total | %d success | %d skip | %d error",
        total,
        n_success,
        n_skip,
        n_error,
    )
    logger.info("New factor-dates computed: %d", new_factors)
    logger.info("Wall time: %.0fs (%.1f min)", t_total, t_total / 60)
    logger.info("CPU time: %.0fs (%.1f min)", total_time, total_time / 60)
    logger.info("=" * 60)


def run_recompute(
    start_date: str = "2024-01-01",
    end_date: str = "2024-06-03",
    workers: int = 4,
    force: bool = False,
    min_days: int = 300,
    symbols: list[str] | None = None,
    limit_dates: int = 0,
    skip_alpha: bool = False,
    max_symbols: int = 0,
    max_concurrent_dates: int = 4,
) -> dict:
    os.environ["TQDM_DISABLE"] = "1"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger("duckdb").setLevel(logging.WARNING)
    logging.getLogger("analysis_v2").setLevel(logging.WARNING)
    logging.getLogger("py_mini_racer").setLevel(logging.ERROR)
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=DeprecationWarning)

    logger.info("=" * 60)
    logger.info("Factor Recompute: %s ~ %s", start_date, end_date)
    logger.info("Workers: %d, Force: %s", workers, force)
    logger.info("=" * 60)

    # 1. 数据源 + 因子列表
    init_data_source(str(CACHE_DIR / "market_data"))
    all_factors = get_full_factor_set()
    if skip_alpha:
        all_factors = [f for f in all_factors if not f.startswith("alpha")]
        logger.info("Core factor set (no alpha): %d factors", len(all_factors))
    else:
        logger.info("Full factor set: %d factors", len(all_factors))

    # 2. 股票池
    if symbols:
        sym_list = symbols
    else:
        sym_list = get_commercial_symbols()
    if max_symbols > 0 and len(sym_list) > max_symbols:
        sym_list = sym_list[:max_symbols]
    logger.info("Symbol universe: %d stocks", len(sym_list))

    # 3. 日期范围
    _con = duckdb.connect()
    market_data_fs = str(
        CACHE_DIR / "market_data" / "daily" / "stock_daily" / "**" / "*.parquet"
    )
    _result = _con.execute(
        f"SELECT DISTINCT date::VARCHAR FROM '{market_data_fs.replace(chr(39), chr(39) + chr(39))}' "
        "WHERE date >= ? AND date <= ? ORDER BY date",
        [start_date, end_date],
    ).fetchall()
    _con.close()
    valid_dates = [r[0] for r in _result]

    if limit_dates > 0:
        valid_dates = valid_dates[:limit_dates]

    logger.info("Trading dates: %d", len(valid_dates))

    # 4. 筛选需要处理的日期
    if not force:
        todo = []
        for d in valid_dates:
            existing = get_existing_columns(d)
            missing = len(all_factors) - len(existing)
            if missing > 0 or len(existing) == 0:
                todo.append(d)
        logger.info("Dates needing recompute: %d / %d", len(todo), len(valid_dates))
    else:
        todo = valid_dates
        logger.info("Force: processing all %d dates", len(todo))

    if not todo:
        logger.info("ALL DATES COMPLETE!")
        return {
            "total": 0,
            "success": 0,
            "skip": 0,
            "error": 0,
            "new_factor_dates": 0,
            "wall_time": 0,
            "cpu_time": 0,
        }

    # 5. 并行处理
    work_args = [(d, sym_list, all_factors, force) for d in todo]
    total = len(work_args)
    t_start = time.time()
    results = []

    if workers > 1:
        sem = threading.Semaphore(max_concurrent_dates)

        def _submit_guarded(args):
            with sem:
                return compute_date_factors(args)

        with ThreadPoolExecutor(max_workers=workers) as ex:
            fut_to_args = {
                ex.submit(_submit_guarded, args): args for args in work_args
            }
            for fut in as_completed(fut_to_args):
                try:
                    result = fut.result()
                except Exception as e:
                    args = fut_to_args[fut]
                    result = {
                        "date": args[0],
                        "status": "error",
                        "time": 0,
                        "error": str(e),
                    }
                results.append(result)
                _log_progress(len(results), total, result, t_start)
    else:
        for i, w in enumerate(work_args):
            result = compute_date_factors(w)
            results.append(result)
            _log_progress(i + 1, total, result, t_start)

    # 6. 汇总
    _print_summary(results, total, t_start)

    t_total = time.time() - t_start
    n_success = sum(1 for r in results if r["status"] == "success")
    n_skip = sum(1 for r in results if r["status"] == "skip")
    n_error = sum(1 for r in results if r["status"] == "error")
    new_factors = sum(r.get("n_new", 0) for r in results)
    cpu_time = sum(r.get("time", 0) for r in results)

    return {
        "total": total,
        "success": n_success,
        "skip": n_skip,
        "error": n_error,
        "new_factor_dates": new_factors,
        "wall_time": t_total,
        "cpu_time": cpu_time,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Recompute missing factor columns")
    parser.add_argument(
        "--start", "--start-date", default="2024-01-01", help="Start date (YYYY-MM-DD)"
    )
    parser.add_argument(
        "--end", "--end-date", default="2024-06-03", help="End date (YYYY-MM-DD)"
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--min-days", type=int, default=300)
    parser.add_argument("--skip-alpha", action="store_true")
    parser.add_argument("--max-symbols", type=int, default=0)
    parser.add_argument("--limit-dates", type=int, default=0)
    args = parser.parse_args()

    result = run_recompute(
        start_date=args.start,
        end_date=args.end,
        workers=args.workers,
        force=args.force,
        min_days=args.min_days,
        skip_alpha=args.skip_alpha,
        max_symbols=args.max_symbols,
        limit_dates=args.limit_dates,
    )
    print(f"\nResult: {result}")
