"""离线因子计算入口

Usage:
    python -m analysis_v2.factor_compute.runner
    python -m analysis_v2.factor_compute.runner --date 2026-04-28
    python -m analysis_v2.factor_compute.runner --start-date 2026-04-01 --end-date 2026-04-28
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import duckdb
import pandas as pd

from ..core.cache import FactorStore
from ..core.cache.store import _escape_sql_str
from ..core.config import (
    CACHE_DIR,
    FACTOR_CACHE_DIR,
    FACTOR_CATEGORY_FILE_MAP,
    FACTOR_WRITE_CATEGORY,
    LOOKBACK_DAYS,
)
from ..core.lock import FileLock
from ..core.symbols import get_commercial_symbols, resolve_symbol_scope
from ..data.abstract_data_source import DataSourceContext
from ..data.session_cache import SessionDataSource
from ..data.storage import StorageDataSource
from .computer import FactorComputer
from .data import init_data_source
from .raw_formatter import format_raw_data

logger = logging.getLogger(__name__)


def _get_available_dates(data_dir: str, symbols: list[str]) -> list[str]:
    base = str(Path(data_dir) / "daily" / "stock_daily")
    if not Path(base).exists():
        return []
    con = duckdb.connect()
    try:
        sym_list = ", ".join(f"'{_escape_sql_str(s)}'" for s in symbols)
        query = f"""
            SELECT DISTINCT date::VARCHAR as date_str
            FROM '{_escape_sql_str(base)}/**/*.parquet'
            WHERE symbol IN ({sym_list})
            ORDER BY date_str
        """
        rows = con.execute(query).fetchall()
        return [r[0] for r in rows]
    finally:
        con.close()


def _generate_date_range(start: str, end: str) -> list[str]:
    return pd.date_range(start=start, end=end, freq="D").strftime("%Y-%m-%d").tolist()


def _check_date_has_data(data_dir: str, date: str) -> bool:
    """Check if stock_daily has any data for the given date."""
    base = str(Path(data_dir) / "daily" / "stock_daily")
    if not Path(base).exists():
        return False
    con = duckdb.connect()
    try:
        r = con.execute(
            f"SELECT COUNT(*) FROM '{_escape_sql_str(base)}/**/*.parquet' WHERE date = '{_escape_sql_str(date)}'"
        ).fetchone()
        return r is not None and r[0] > 0
    except Exception:
        return False
    finally:
        con.close()


def _resolve_trading_day(date: str) -> str:
    """如果 date 是非交易日，退避到上一个交易日。"""
    ds = DataSourceContext.get_data_source()
    if ds is None:
        return date
    try:
        cal = ds.get_trading_calendar(end_date=date, count=1)
        if cal is not None and len(cal) > 0:
            last = str(cal[-1].date())
            if last != date:
                logger.info("%s 非交易日 → %s", date, last)
            return last
    except Exception:
        pass
    return date


def _extract_compute_result_json(stdout: str) -> dict | None:
    """Parse isolate subprocess result; stdout may contain DuckDB progress noise."""
    if not stdout or not stdout.strip():
        return None
    dec = json.JSONDecoder()
    text = stdout.strip()
    i = len(text)
    while i > 0:
        i = text.rfind("{", 0, i)
        if i < 0:
            return None
        try:
            obj, _ = dec.raw_decode(text, i)
            if isinstance(obj, dict) and "status" in obj:
                return obj
        except json.JSONDecodeError:
            i -= 1
    return None


def compute_isolated(
    dates: list[str],
    symbols: list[str],
    *,
    force: bool = False,
    data_dir: str | None = None,
    hot_update: bool = False,
    coord_lock: bool = True,
) -> dict:
    """Process-isolated computation: spawns a subprocess per date.

    Prevents memory leak accumulation across dates in long-running batch jobs.
    """
    import subprocess

    if data_dir is None:
        data_dir = str(CACHE_DIR / "market_data")
    data_dir = str(Path(data_dir).resolve())

    total = len(dates)
    success = 0
    errors = []

    helper_code = (
        "import sys, os, json; "
        "os.chdir(%r); sys.path.insert(0, '.'); "
        "date = sys.argv[1]; sym_file = sys.argv[2]; "
        "syms = [ln.strip() for ln in open(sym_file, encoding='utf-8') if ln.strip()]; "
        "from analysis_v2.core.logging_config import setup_logging; "
        "setup_logging(); "
        "from analysis_v2.factor_compute.data import init_data_source; "
        "from analysis_v2.factor_compute.runner import compute_factors; "
        "init_data_source(%r); "
        "r = compute_factors(date, syms, force=%r, data_dir=%r, hot_update=%r); "
        "meta = r.get('meta', {}); "
        "print(json.dumps({'status': r.get('status','error'), 'date': date, "
        "'symbols': meta.get('symbol_count', 0), 'factors': meta.get('factor_count', 0)}), flush=True)"
    ) % (str(CACHE_DIR.parent), data_dir, force, data_dir, hot_update)

    sym_file = str((Path(data_dir).parent / "_isolated_syms.txt").resolve())
    with open(sym_file, "w") as f:
        f.writelines(s + "\n" for s in symbols)

    import tempfile

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".py", delete=False, prefix="compute_isolated_"
    ) as f:
        f.write(helper_code)
        helper_path = f.name

    env = dict(os.environ)
    for k in list(env):
        if k.lower() in ("http_proxy", "https_proxy"):
            env.pop(k, None)
    env["MPLBACKEND"] = "Agg"
    env["PYTHONUNBUFFERED"] = "1"

    python = sys.executable
    start = time.time()

    def _run_loop():
        nonlocal success, errors
        for i, date in enumerate(dates):
            t0 = time.time()
            try:
                r = subprocess.run(
                    [python, helper_path, date, sym_file],
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=3600,
                    env=env,
                )
                elapsed = time.time() - t0
                out_full = r.stdout or ""
                if r.returncode != 0 or not out_full.strip():
                    logger.warning(
                        "[%d/%d] %s subprocess rc=%s stderr=%s",
                        i + 1,
                        total,
                        date,
                        r.returncode,
                        (r.stderr or "")[-2000:],
                    )
                result = _extract_compute_result_json(out_full)
                if result is None:
                    msg = f"[{i + 1}/{total}] {date}: bad output ({elapsed:.0f}s)"
                    errors.append(date)
                elif result.get("status") == "success":
                    success += 1
                    msg = (
                        f"[{i + 1}/{total}] {date}: {result.get('symbols', 0)} syms, "
                        f"{result.get('factors', 0)} factors ({elapsed:.0f}s)"
                    )
                else:
                    msg = f"[{i + 1}/{total}] {date}: FAILED ({elapsed:.0f}s)"
                    errors.append(date)
            except subprocess.TimeoutExpired:
                elapsed = time.time() - t0
                msg = f"[{i + 1}/{total}] {date}: TIMEOUT ({elapsed:.0f}s)"
                errors.append(date)
            except Exception as e:
                elapsed = time.time() - t0
                msg = f"[{i + 1}/{total}] {date}: ERROR {e}"
                errors.append(date)
        logger.info(msg)

    coord_lock_path = CACHE_DIR / "market_data" / "_compute_isolated.lock"
    if coord_lock and len(dates) > 1:
        coord_lock_path.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(coord_lock_path, timeout=300):
            _run_loop()
    else:
        _run_loop()

    os.unlink(helper_path)
    if os.path.exists(sym_file):
        os.unlink(sym_file)
    total_elapsed = time.time() - start
    logger.info(
        "Isolated done: %d/%d dates, %.0fs (%.1fmin)",
        success,
        total,
        total_elapsed,
        total_elapsed / 60,
    )
    return {
        "status": "success" if success > 0 else "error",
        "success": success,
        "total": total,
        "errors": errors,
    }


def compute_batch_fast(dates: list[str], symbols: list[str]) -> dict:
    """Fast batch computation using FR.compute_factors_batch.

    Skips individual factor compute, uses the vectorized batch path directly.
    Suitable for technical/volume/momentum factor categories.
    """
    from ..data.session_cache import SessionDataSource
    from ..factors.base import FactorRegistry as FR

    data_dir = str(CACHE_DIR / "market_data")

    total = len(dates)
    success = 0
    errors = []

    all_individual = [
        f
        for f in FR.list_factors()
        if FR.get(f).category
        not in {"technical", "volume", "momentum", "volatility", "return_derived"}
    ]
    skip_cats = {"northbound", "macro", "analyst", "industry"}
    all_individual = [f for f in all_individual if FR.get(f).category not in skip_cats]

    start = time.time()
    for i, date in enumerate(dates):
        t0 = time.time()
        try:
            init_data_source(data_dir)
            base = StorageDataSource()
            session = SessionDataSource(base, symbols, end_date=date)
            DataSourceContext.set_data_source(session)
            result = FR.compute_factors_batch(
                all_individual, symbols, end_date=date, count=LOOKBACK_DAYS
            )
            elapsed = time.time() - t0
            ok = sum(1 for v in result.values() if hasattr(v, "__len__") and len(v) > 0)
            success += 1
            logger.info(
                "[%d/%d] %s: %d/%d factors in %.0fs",
                i + 1,
                total,
                date,
                ok,
                len(result),
                elapsed,
            )
        except Exception as e:
            elapsed = time.time() - t0
            logger.error("[%d/%d] %s: ERROR - %s", i + 1, total, date, e)
            errors.append(date)

    total_elapsed = time.time() - start
    logger.info(
        "Batch fast done: %d/%d dates, %.0fs (%.1fmin)",
        success,
        total,
        total_elapsed,
        total_elapsed / 60,
    )
    return {
        "status": "success" if success > 0 else "error",
        "success": success,
        "total": total,
        "errors": errors,
    }


def compute_factors(
    date: str,
    symbols: list[str],
    force: bool = False,
    data_dir: str | None = None,
    hot_update: bool = False,
    retries: int = 0,
) -> dict:
    if data_dir is None:
        data_dir = str(CACHE_DIR / "market_data")
    date = _resolve_trading_day(date)
    """计算指定日期的因子值。

    无 --force：计算并合并已有文件（只更新本次计算的列，保留其他列）。
    有 --force：完整覆盖已有文件。
    hot_update: 热更新模式，跳过进程内缓存，每次读取都走磁盘，适用于
                与数据下载程序并发运行时的场景。
    """
    store = FactorStore(FACTOR_CACHE_DIR)
    has_data = _check_date_has_data(data_dir, date)
    if not has_data:
        logger.warning(
            "No stock_daily data for %s — factor values derived from historical window only",
            date,
        )

    # ── 会话缓存层：预加载数据到内存，避免 1016 因子 × N 股票的重复 Parquet IO ──
    base_ds = DataSourceContext.get_data_source()
    if hot_update and hasattr(base_ds, "set_hot_update"):
        base_ds.set_hot_update(True)
    try:
        session = SessionDataSource(base_ds, symbols, end_date=date)
        DataSourceContext.set_data_source(session)
        try:
            computer = FactorComputer()
            result = computer.compute(date, symbols, retries=retries)

            if result.df.empty:
                return {"status": "error", "date": date, "reason": "no_factors"}

            raw_df = format_raw_data(date, symbols)
        finally:
            DataSourceContext.set_data_source(base_ds)
    except Exception as e:
        logger.error("Factor computation failed: %s", e)
        return {"status": "error", "date": date, "reason": f"computation_failed: {e}"}
    factors_df = (
        result.df.merge(raw_df, on=["date", "symbol"], how="left")
        if not raw_df.empty
        else result.df
    )

    # ── 合并已有文件（非 --force 时）：原子 merge + write ───
    meta = {
        "symbol_count": int(factors_df["symbol"].nunique()),
        "factor_count": len(
            [
                c
                for c in factors_df.columns
                if c not in ("date", "symbol") and not c.startswith("raw_")
            ]
        ),
        "raw_data_columns": len(
            [c for c in factors_df.columns if c.startswith("raw_")]
        ),
        "date_has_trading_data": has_data,
        "postprocess": result.postprocess,
    }
    try:
        if FACTOR_CATEGORY_FILE_MAP:
            # 按 category 分流写入多个文件
            from ..factors.base import FactorRegistry as _FR

            _cols_by_file: dict[str, list[str]] = {}
            for _col in factors_df.columns:
                if _col in ("date", "symbol"):
                    continue
                if _col.startswith("raw_"):
                    _fname = FACTOR_WRITE_CATEGORY
                else:
                    try:
                        _cat = _FR.get(_col).category
                    except (ValueError, KeyError):
                        _cat = None
                    _fname = FACTOR_CATEGORY_FILE_MAP.get(_cat, FACTOR_WRITE_CATEGORY)
                _cols_by_file.setdefault(_fname, []).append(_col)

            for _fname, _cols in _cols_by_file.items():
                _group = factors_df[["date", "symbol"] + _cols]
                store.merge_and_write(
                    date, _group, meta=meta, force=force,
                    on=["date", "symbol"], preserve_old=["date", "symbol"],
                    category=_fname,
                )
        else:
            factors_df, _ = store.merge_and_write(
                date,
                factors_df,
                meta=meta,
                force=force,
                on=["date", "symbol"],
                preserve_old=["date", "symbol"],
                category=FACTOR_WRITE_CATEGORY,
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
    parser.add_argument(
        "--force",
        action="store_true",
        help="完整覆盖（默认只更新本次计算的列，合并保留其他列）",
    )
    parser.add_argument(
        "--min-days", type=int, default=LOOKBACK_DAYS, help="最少数据天数"
    )
    parser.add_argument("--symbols", type=str, nargs="*", help="指定股票")
    parser.add_argument(
        "--scope",
        type=str,
        choices=["900", "commercial", "all"],
        help="股票范围快捷方式",
    )
    parser.add_argument(
        "--isolate",
        action="store_true",
        help="进程隔离模式：每日期启子进程，防内存泄漏",
    )
    parser.add_argument(
        "--fast", action="store_true", help="使用 FR.compute_factors_batch 备选路径"
    )
    parser.add_argument(
        "--hot-update",
        action="store_true",
        help="热更新模式：跳过进程内缓存，适合与下载程序并行运行",
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    from analysis_v2.core.logging_config import setup_logging

    setup_logging(level="DEBUG" if args.verbose else "INFO")

    init_data_source(args.data_dir)

    hot_update = args.hot_update

    if args.scope:
        symbols = resolve_symbol_scope(args.scope)
    elif args.symbols:
        symbols = args.symbols
    elif args.date or (args.start_date and args.end_date):
        symbols = get_commercial_symbols()
        logger.info("Using %d commercial symbols", len(symbols))
    else:
        symbols = get_commercial_symbols()

    dates = []
    if args.date:
        dates = [args.date]
    elif args.start_date and args.end_date:
        dates = _generate_date_range(args.start_date, args.end_date)

    if dates:
        if args.isolate:
            result = compute_isolated(
                dates,
                symbols,
                force=args.force,
                data_dir=args.data_dir,
                hot_update=hot_update,
            )
        elif args.fast:
            result = compute_batch_fast(dates, symbols)
        else:
            for date in dates:
                result = compute_factors(
                    date, symbols, force=args.force, hot_update=hot_update
                )
                logger.info("Result: %s", result)
            return 0

        logger.info("Result: %s", result)
        return 0 if result.get("status") == "success" else 1

    # No specific dates: compute all available dates
    if not symbols:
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

    scope = getattr(args, "scope", None)
    if scope:
        symbols = resolve_symbol_scope(scope)
    elif args.symbols:
        symbols = [s.strip() for s in args.symbols.split(",")]
    else:
        symbols = get_commercial_symbols()

    hot_update = getattr(args, "hot_update", False)
    isolate = getattr(args, "isolate", False)
    fast = getattr(args, "fast", False)

    if not args.date and not (args.start and args.end):
        logger.error("No date range specified")
        return 1

    if args.date:
        dates = [args.date]
    else:
        dates = _generate_date_range(args.start, args.end)

    if isolate:
        result = compute_isolated(
            dates, symbols, force=args.force, data_dir=data_dir, hot_update=hot_update
        )
    elif fast:
        result = compute_batch_fast(dates, symbols)
    else:
        for date in dates:
            result = compute_factors(
                date,
                symbols,
                force=args.force,
                data_dir=data_dir,
                hot_update=hot_update,
            )
            logger.info("Result: %s", result)
        return 0

    logger.info("Result: %s", result)
    return 0 if result.get("status") == "success" else 1


if __name__ == "__main__":
    sys.exit(main())
