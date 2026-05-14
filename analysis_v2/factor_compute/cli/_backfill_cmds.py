"""Factor CLI — backfill commands: raw, sequential, batch, financial, complete."""

from __future__ import annotations

import argparse
import logging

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
    print(
        f"Backfill: {result['ok']} ok, {result['skipped']} skipped / {result['total']} total"
    )
    return 0


# ═══ backfill sequential ═══════════════════════════════════


def _cmd_sequential_backfill(args: argparse.Namespace) -> int:
    try:
        from analysis_v2.factor_compute.backfill import run_sequential_backfill
        from analysis_v2.factors.base import FactorRegistry
    except ImportError:
        print("Error: backfill module not available")
        return 1

    dates = (
        args.dates if args.dates else _generate_dates_from_range(args.start, args.end)
    )

    # 解析 factor_names 参数（支持 --factors 和 --factor-category）
    factor_names = None
    if getattr(args, "factors", None):
        factor_names = [f.strip() for f in args.factors.split(",") if f.strip()]
    elif getattr(args, "factor_category", None):
        # 根据类别获取因子列表
        import analysis_v2.factors.guosheng  # 确保因子注册
        factor_names = [
            f for f in FactorRegistry.list_factors(category=args.factor_category)
            if not f.startswith("alpha")
            and not f.startswith("ai_")
            and not f.startswith("qlib_alpha")
        ]

    # 解析 skip_factors 参数
    skip_factors = None
    if getattr(args, "skip_factors", None):
        skip_factors = {f.strip() for f in args.skip_factors.split(",") if f.strip()}

    if args.dry_run:
        n_factors = len(factor_names) if factor_names else "all"
        print(
            f"[DRY RUN] Sequential backfill would process {len(dates)} dates ({dates[0]} ~ {dates[-1]}), {n_factors} factors"
        )
        return 0

    result = run_sequential_backfill(
        dates=dates,
        symbols=None,
        preload_session=not args.no_preload,
        retries=args.retries,
        factor_names=factor_names,
        skip_factors=skip_factors,
        force=args.force,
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
        from analysis_v2.factors.base import FactorRegistry
    except ImportError:
        print("Error: backfill module not available")
        return 1

    # 解析 factor_names 参数（支持 --factors 和 --factor-category）
    factor_names = None
    if getattr(args, "factors", None):
        factor_names = [f.strip() for f in args.factors.split(",") if f.strip()]
    elif getattr(args, "factor_category", None):
        # 根据类别获取因子列表
        import analysis_v2.factors.guosheng  # 确保因子注册
        factor_names = [
            f for f in FactorRegistry.list_factors(category=args.factor_category)
            if not f.startswith("alpha")
            and not f.startswith("ai_")
            and not f.startswith("qlib_alpha")
        ]

    # 解析 output_dir 参数
    output_dir = None
    if getattr(args, "output_dir", None):
        from pathlib import Path
        output_dir = Path(args.output_dir)

    # 解析 data_dir 参数
    data_dir = None
    if getattr(args, "data_dir", None):
        from pathlib import Path
        data_dir = Path(args.data_dir)

    # 解析 skip_factors 参数
    skip_factors = None
    if getattr(args, "skip_factors", None):
        skip_factors = {f.strip() for f in args.skip_factors.split(",") if f.strip()}

    result = run_batch_backfill(
        start_date=args.start,
        end_date=args.end,
        batch_size=args.batch_size,
        retries=args.retries,
        dry_run=args.dry_run,
        factor_names=factor_names,
        factor_category=getattr(args, "factor_category", None),
        output_dir=output_dir,
        data_dir=data_dir,
        skip_factors=skip_factors,
    )
    print(
        f"Batch backfill: {result['dates']} dates, {result['batches']} batches "
        f"in {result['total_time']:.0f}s"
    )
    return 0


# ═══ backfill financial ═══════════════════════════════════


def _cmd_backfill_financial(args: argparse.Namespace) -> int:
    try:
        from analysis_v2.factor_compute.complete_financial import (
            backfill_missing_financial,
        )
    except ImportError:
        print("Error: complete_financial module not available")
        return 1

    result = backfill_missing_financial(date_filter=args.date, dry_run=args.dry_run)
    print(
        f"Financial backfill: {result['ok']} ok, {result['skip']} skip, {result['fail']} fail"
    )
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
        from analysis_v2.factor_compute.complete_financial import (
            run_vectorized_financial,
        )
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


def _cmd_backfill_dispatch_internal(args: argparse.Namespace) -> int:
    """Backfill dispatch (shared impl for sync and background paths)."""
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


def _run_backfill_dispatch_impl(**kwargs) -> int:
    """Run backfill dispatch from kwargs (for --background support)."""
    import argparse

    ns = argparse.Namespace(**kwargs)
    return _cmd_backfill_dispatch_internal(ns)


def _cmd_backfill_dispatch(args: argparse.Namespace) -> int:
    if getattr(args, "background", False):
        from analysis_v2.pipeline import submit_callable

        task_id = submit_callable(
            name=f"factor:backfill:{args.mode}",
            fn=_run_backfill_dispatch_impl,
            kwargs={k: getattr(args, k) for k in vars(args) if k != "handler"},
            timeout=getattr(args, "timeout", 7200),
        )
        print(f"Task submitted: {task_id}")
        return 0
    return _cmd_backfill_dispatch_internal(args)
