"""Factor CLI — backfill commands: raw, sequential, batch, financial, complete, vectorized."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


# ═══ date range helper ═══════════════════════════════════════


def _generate_dates_from_range(start: str | None, end: str | None) -> list[str] | None:
    """从 --start/--end 生成日期列表，或 None 表示全部"""
    if start is None and end is None:
        return None
    import duckdb

    from analysis_v2.core.config import CACHE_DIR

    con = duckdb.connect()
    try:
        path_glob = str(CACHE_DIR / "market_data" / "daily" / "stock_daily" / "**")
        where = []
        if start:
            where.append(f"date >= '{start}'")
        if end:
            where.append(f"date <= '{end}'")
        sql = f"SELECT DISTINCT date::VARCHAR FROM '{path_glob}/*.parquet'"
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY date"
        dates = [r[0] for r in con.execute(sql).fetchall()]
    finally:
        con.close()
    return dates


# ═══ backfill raw ════════════════════════════════════════════


def _cmd_backfill(args: argparse.Namespace) -> int:
    try:
        from analysis_v2.factor_compute.backfill import run_backfill
    except ImportError:
        print("Error: backfill module not available")
        return 1

    dates = args.dates
    if not dates and args.start and args.end:
        from analysis_v2.core.cache import FactorStore
        from analysis_v2.core.config import FACTOR_CACHE_DIR

        store = FactorStore(FACTOR_CACHE_DIR)
        all_dates = store.list_dates()
        dates = [d for d in all_dates if args.start <= d <= args.end]
    elif not dates:
        print("Error: specify --dates or --start + --end")
        return 1

    if args.dry_run:
        print(f"[DRY RUN] Would backfill {len(dates)} dates")
        for d in dates[:5]:
            print(f"  {d}")
        if len(dates) > 5:
            print(f"  ... and {len(dates) - 5} more")
        return 0

    result = run_backfill(dates)
    print(f"Backfill: {result['ok']} ok, {result['skipped']} skipped / {result['total']} total")
    return 0


# ═══ backfill sequential ═══════════════════════════════════


def _cmd_sequential_backfill(args: argparse.Namespace) -> int:
    try:
        from analysis_v2.factor_compute.backfill import run_sequential_backfill
    except ImportError:
        print("Error: backfill module not available")
        return 1

    dates = args.dates if args.dates else _generate_dates_from_range(args.start, args.end)

    if args.dry_run:
        print(f"[DRY RUN] Sequential backfill would process {len(dates)} dates ({dates[0]} ~ {dates[-1]})")
        return 0

    result = run_sequential_backfill(
        dates=dates,
        symbols=None,
        preload_session=not args.no_preload,
        retries=args.retries,
    )
    print(
        f"Sequential backfill: {result['processed']} processed, "
        f"{result['skipped']} skipped, {result['failed']} failed"
    )
    return 0


# ═══ backfill batch ═════════════════════════════════════════


def _cmd_batch_backfill(args: argparse.Namespace) -> int:
    try:
        from analysis_v2.factor_compute.backfill import run_batch_backfill
    except ImportError:
        print("Error: backfill module not available")
        return 1

    result = run_batch_backfill(
        start_date=args.start,
        end_date=args.end,
        batch_size=args.batch_size,
        retries=args.retries,
        dry_run=args.dry_run,
    )
    print(
        f"Batch backfill: {result['dates']} dates, {result['batches']} batches "
        f"in {result['total_time']:.0f}s"
    )
    return 0


# ═══ backfill financial ═══════════════════════════════════


def _cmd_backfill_financial(args: argparse.Namespace) -> int:
    try:
        from analysis_v2.factor_compute.complete_financial import backfill_missing_financial
    except ImportError:
        print("Error: complete_financial module not available")
        return 1

    result = backfill_missing_financial(date_filter=args.date, dry_run=args.dry_run)
    print(f"Financial backfill: {result['ok']} ok, {result['skip']} skip, {result['fail']} fail")
    return 0


# ═══ backfill complete ══════════════════════════════════════


def _cmd_complete_financial(args: argparse.Namespace) -> int:
    from analysis_v2.factor_compute.complete_financial import (
        get_dates_for_month,
        run_complete_financial,
    )

    dates = []
    if args.all_month:
        dates = get_dates_for_month(args.all_month)
        print(
            f"Month {args.all_month}: {len(dates)} dates: "
            f"{dates[0] if dates else 'N/A'} ~ {dates[-1] if dates else 'N/A'}"
        )
    elif args.date:
        dates = [args.date]
    else:
        import pandas as pd

        dates = [pd.Timestamp.now().strftime("%Y-%m-%d")]

    if args.dry_run:
        print(f"[DRY RUN] Would process {len(dates)} dates")
        for d in dates:
            print(f"  {d}")
        return 0

    result = run_complete_financial(dates, workers=args.workers, dry_run=args.dry_run)
    print(
        f"Complete: {result['dates']} dates, {result['ok']} factors ok, "
        f"{result['errors']} errors, {result['empty']} empty"
    )
    return 0


# ═══ backfill vectorized ═════════════════════════════════════


def _cmd_vectorized_financial(args: argparse.Namespace) -> int:
    try:
        from analysis_v2.factor_compute.complete_financial import run_vectorized_financial
    except ImportError:
        print("Error: complete_financial module not available")
        return 1

    result = run_vectorized_financial(
        date=args.date,
        all_dates=args.all_dates,
        dry_run=args.dry_run,
    )
    print(
        f"Vectorized financial: {result['dates_processed']} dates, "
        f"{result['symbols_with_data']} symbols, "
        f"{result['total_factors']} factors, {result['total_values']} values"
    )
    return 0


# ═══ Dispatch ══════════════════════════════════════════════


def _cmd_backfill_dispatch(args: argparse.Namespace) -> int:
    mode = args.mode
    if mode == "sequential":
        return _cmd_sequential_backfill(args)
    if mode == "batch":
        return _cmd_batch_backfill(args)
    if mode == "financial":
        return _cmd_backfill_financial(args)
    if mode == "complete":
        return _cmd_complete_financial(args)
    if mode == "vectorized":
        return _cmd_vectorized_financial(args)
    return _cmd_backfill(args)


# ═══ Register subparsers ═══════════════════════════════════


def register(sub: argparse._SubParsersAction) -> None:
    # ── backfill ─────────────────────────────────────────────
    pcb = sub.add_parser("backfill", help="回填因子（--mode 选择策略）")
    pcb.add_argument(
        "--mode",
        choices=["raw", "sequential", "batch", "financial", "complete", "vectorized"],
        default="raw",
        help="回填策略: raw=默认回填, sequential=逐日期, batch=按股票分批, "
        "financial=只补财务, complete=补齐parquet, vectorized=向量化财务",
    )
    pcb.add_argument("--start", default=None, help="起始日期 YYYY-MM-DD")
    pcb.add_argument("--end", default=None, help="结束日期 YYYY-MM-DD")
    pcb.add_argument("--date", default=None, help="单个日期 YYYY-MM-DD")
    pcb.add_argument("--dates", type=str, nargs="+", help="指定日期列表")
    pcb.add_argument("--all-month", default=None, help="指定月份所有日期, 如 2026-04")
    pcb.add_argument("--all-dates", action="store_true", help="处理所有日期")
    pcb.add_argument("--batch-size", type=int, default=200, help="每批股票数")
    pcb.add_argument("--workers", type=int, default=2, help="并发 worker 数")
    pcb.add_argument("--no-preload", action="store_true", help="不预加载 SessionDataSource")
    pcb.add_argument("--dry-run", action="store_true", help="只预览，不执行")
    pcb.add_argument("--retries", type=int, default=0, help="每日期失败重试次数 (0=不重试)")
    pcb.set_defaults(handler=_cmd_backfill_dispatch)