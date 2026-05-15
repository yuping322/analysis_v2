"""Factor CLI — compute commands: run, recompute, pool, composite, backfill, api, series, expr."""

from __future__ import annotations

import argparse
import logging
import re

logger = logging.getLogger(__name__)


# ═══ compute run ═════════════════════════════════════════════


def _run_compute_impl(
    date: str | None = None,
    start: str | None = None,
    end: str | None = None,
    symbols: str | None = None,
    scope: str | None = None,
    isolate: bool = False,
    fast: bool = False,
    force: bool = False,
    hot_update: bool = False,
    retries: int = 0,
    data_dir: str | None = None,
) -> int:
    """Run factor computation (extracted for --background support)."""
    try:
        from analysis_v2.core.config import CACHE_DIR
        from analysis_v2.data.abstract_data_source import DataSourceContext
        from analysis_v2.factor_compute.data import init_data_source
        from analysis_v2.factor_compute.runner import (
            _generate_date_range,
            compute_batch_fast,
            compute_factors,
            compute_isolated,
            get_commercial_symbols,
            resolve_symbol_scope,
        )

        data_dir = str(data_dir or CACHE_DIR / "market_data")
        init_data_source(data_dir)

        if scope:
            symbols_resolved = resolve_symbol_scope(scope)
        elif symbols:
            symbols_resolved = [s.strip() for s in symbols.split(",")]
        else:
            symbols_resolved = get_commercial_symbols()
        if not symbols_resolved:
            logger.error("No symbols resolved")
            return 1

        if date:
            dates = [date]
        elif start and end:
            dates = _generate_date_range(start, end)
        else:
            ds = DataSourceContext.get_data_source()
            cal = ds.get_trading_calendar(count=1)
            if len(cal) == 0:
                print("Error: 交易日历为空，无法确定最近交易日")
                return 1
            dates = [str(cal[-1].date())]
            logger.info("自动检测到最近交易日: %s", dates[0])

        if isolate:
            result = compute_isolated(
                dates,
                symbols_resolved,
                force=force,
                data_dir=data_dir,
                hot_update=hot_update,
            )
        elif fast:
            result = compute_batch_fast(dates, symbols_resolved)
        else:
            success = 0
            for dt in dates:
                res = compute_factors(
                    dt,
                    symbols_resolved,
                    force=force,
                    data_dir=data_dir,
                    hot_update=hot_update,
                    retries=retries,
                )
                if res["status"] == "success":
                    success += 1
            logger.info("Done: success=%d/%d", success, len(dates))
            return 0 if success > 0 else 1

        logger.info("Result: %s", result)
        return 0 if result.get("status") == "success" else 1
    except ImportError as e:
        print(f"Error: factor_compute module not available: {e}")
        return 1
    except Exception as e:
        logger.error("Factor compute failed: %s", e)
        print(f"Error: {e}")
        return 1


def _cmd_compute(args: argparse.Namespace) -> int:
    if getattr(args, "background", False):
        from analysis_v2.pipeline import submit_callable

        kwargs = {
            "date": args.date,
            "start": args.start,
            "end": args.end,
            "symbols": args.symbols,
            "scope": args.scope,
            "isolate": getattr(args, "isolate", False),
            "fast": getattr(args, "fast", False),
            "force": args.force,
            "hot_update": args.hot_update,
            "retries": args.retries,
            "data_dir": args.data_dir,
        }
        label = args.date or f"{args.start}_{args.end}" if args.start else "auto"
        task_id = submit_callable(
            name=f"compute:{label}",
            fn=_run_compute_impl,
            kwargs=kwargs,
            timeout=getattr(args, "timeout", 7200),
        )
        print(f"Task submitted: {task_id}")
        return 0

    return _run_compute_impl(
        date=args.date,
        start=args.start,
        end=args.end,
        symbols=args.symbols,
        scope=args.scope,
        isolate=getattr(args, "isolate", False),
        fast=getattr(args, "fast", False),
        force=args.force,
        hot_update=args.hot_update,
        retries=args.retries,
        data_dir=args.data_dir,
    )


# ═══ recompute ══════════════════════════════════════════════


def _run_recompute_impl(
    start_date: str = "2022-06-01",
    end_date: str = "2026-05-04",
    workers: int = 4,
    force: bool = False,
    min_days: int = 300,
    symbols: list[str] | None = None,
    limit_dates: int = 0,
    skip_alpha: bool = False,
    max_symbols: int = 0,
) -> int:
    """Run factor recompute (extracted for --background support)."""
    try:
        from analysis_v2.factor_compute.recompute import run_recompute
    except ImportError as e:
        print(f"Error: factor_compute.recompute module not available: {e}")
        return 1

    result = run_recompute(
        start_date=start_date,
        end_date=end_date,
        workers=workers,
        force=force,
        min_days=min_days,
        symbols=symbols,
        limit_dates=limit_dates,
        skip_alpha=skip_alpha,
        max_symbols=max_symbols,
    )
    print(
        f"Recompute done: {result.get('success', 0)} dates ok, {result.get('error', 0)} errors"
    )
    return 0


def _cmd_recompute(args: argparse.Namespace) -> int:
    if getattr(args, "background", False):
        from analysis_v2.pipeline import submit_callable

        kwargs = {
            "start_date": args.start_date,
            "end_date": args.end_date,
            "workers": args.workers,
            "force": args.force,
            "min_days": args.min_days,
            "symbols": args.symbols,
            "limit_dates": args.limit_dates,
            "skip_alpha": args.skip_alpha,
            "max_symbols": args.max_symbols,
        }
        task_id = submit_callable(
            name=f"recompute:{args.start_date}_{args.end_date}",
            fn=_run_recompute_impl,
            kwargs=kwargs,
            timeout=getattr(args, "timeout", 7200),
        )
        print(f"Task submitted: {task_id}")
        return 0

    return _run_recompute_impl(
        start_date=args.start_date,
        end_date=args.end_date,
        workers=args.workers,
        force=args.force,
        min_days=args.min_days,
        symbols=args.symbols,
        limit_dates=args.limit_dates,
        skip_alpha=args.skip_alpha,
        max_symbols=args.max_symbols,
    )


# ═══ pool ════════════════════════════════════════════════════


def _run_pool_impl(
    cache_dir: str = "data_cache",
    start: str = "2025-05-01",
    end: str = "2026-04-30",
    min_dates: int = 20,
    min_stocks: int = 50,
    output_dir: str | None = None,
) -> int:
    """Run factor pool evaluation (extracted for --background support)."""
    try:
        from analysis_v2.evaluation.pool import run_factor_pool
    except ImportError as e:
        print(f"Error: evaluation.pool module not available: {e}")
        return 1

    result = run_factor_pool(
        cache_dir,
        start,
        end,
        min_dates,
        min_stocks,
        output_dir=output_dir,
    )
    print(f"\nFactor pool done: {len(result)} factors evaluated")
    print(f"  Positive IC_IR: {(result.ic_ir > 0).sum()}")
    print(f"  |IC_IR|>0.05:   {(result.ic_ir.abs() > 0.05).sum()}")
    return 0


def _cmd_pool(args: argparse.Namespace) -> int:
    if getattr(args, "background", False):
        from analysis_v2.pipeline import submit_callable

        kwargs = {
            "cache_dir": args.cache_dir,
            "start": args.start,
            "end": args.end,
            "min_dates": args.min_dates,
            "min_stocks": args.min_stocks,
            "output_dir": args.output_dir,
        }
        task_id = submit_callable(
            name="factor-pool",
            fn=_run_pool_impl,
            kwargs=kwargs,
            timeout=getattr(args, "timeout", 7200),
        )
        print(f"Task submitted: {task_id}")
        return 0

    return _run_pool_impl(
        cache_dir=args.cache_dir,
        start=args.start,
        end=args.end,
        min_dates=args.min_dates,
        min_stocks=args.min_stocks,
        output_dir=args.output_dir,
    )


# ═══ composite ═══════════════════════════════════════════════


def _run_composite_impl(
    cache_dir: str = "data_cache",
    start: str = "2025-05-01",
    end: str = "2026-04-30",
    icir_threshold: float = 0.1,
    corr_threshold: float = 0.5,
    max_factors: int = 30,
) -> int:
    """Run composite research (extracted for --background support)."""
    try:
        from analysis_v2.evaluation.composite import run_composite_research
    except ImportError as e:
        print(f"Error: evaluation.composite module not available: {e}")
        return 1

    run_composite_research(
        cache_dir,
        start,
        end,
        icir_threshold,
        corr_threshold,
        max_k=max_factors,
    )
    print("\nComposite research complete.")
    return 0


def _cmd_composite(args: argparse.Namespace) -> int:
    if getattr(args, "background", False):
        from analysis_v2.pipeline import submit_callable

        kwargs = {
            "cache_dir": args.cache_dir,
            "start": args.start,
            "end": args.end,
            "icir_threshold": args.icir_threshold,
            "corr_threshold": args.corr_threshold,
            "max_factors": args.max_factors,
        }
        task_id = submit_callable(
            name="factor-composite",
            fn=_run_composite_impl,
            kwargs=kwargs,
            timeout=getattr(args, "timeout", 7200),
        )
        print(f"Task submitted: {task_id}")
        return 0

    return _run_composite_impl(
        cache_dir=args.cache_dir,
        start=args.start,
        end=args.end,
        icir_threshold=args.icir_threshold,
        corr_threshold=args.corr_threshold,
        max_factors=args.max_factors,
    )


# ═══ expr ═══════════════════════════════════════════════════


def _cmd_expr(args: argparse.Namespace) -> int:
    from analysis_v2.data import _ensure_initialized, get_stock_daily
    from analysis_v2.factor_compute.cli._utils import _to_human, _to_json
    from analysis_v2.factors.expression import (
        compile_formula,
        compute_formula,
        get_available_functions,
        validate_formula,
    )

    expr_action = getattr(args, "expr_action", None)
    if expr_action == "compile":
        if not args.formula:
            print("Error: formula required")
            return 1
        valid, errors, _ = validate_formula(args.formula, strict=True)
        if not valid:
            for e in errors:
                print(f"Error: {e}")
            return 1
        ast = compile_formula(args.formula)
        print(f"OK: {ast}")
        return 0
    if expr_action == "compute":
        if not args.formula or not args.symbol:
            print("Error: --formula and --symbol required")
            return 1
        simple_match = re.match(r"^([a-z]+)_(\d+)$", args.formula.lower())
        if simple_match:
            func_name = simple_match.group(1).upper()
            window = simple_match.group(2)
            if func_name in {"MA", "SMA", "EMA", "STD"}:
                print(
                    f"Hint: '{args.formula}' is a factor name. To use it as an expression, try:"
                )
                print(f"  --formula '{func_name}(CLOSE, {window})'")
                return 1
        _ensure_initialized()
        ohlcv = get_stock_daily(args.symbol, end_date=args.end, count=args.count)
        if ohlcv is None or ohlcv.empty:
            print(f"No OHLCV data for {args.symbol}")
            return 1
        result = compute_formula(args.formula, ohlcv)
        if args.json:
            print(_to_json(result))
        else:
            _to_human(result, f"Expr: {args.formula}")
        return 0
    if expr_action == "functions":
        funcs = get_available_functions()
        print(f"\nFunctions ({len(funcs)}):")
        for name in sorted(funcs):
            print(f"  {name}")
        return 0
    print("Use: compile, compute, functions")
    return 1


# ═══ Register subparsers ════════════════════════════════════


def register(sub: argparse._SubParsersAction) -> None:
    """Register 'compute' subparser with nested subcommands (run, recompute, ...)."""
    from analysis_v2.core.config import DEFAULT_COUNT

    # ── compute (with nested subparsers) ─────────────────────
    pc = sub.add_parser("compute", help="计算因子")
    sub_c = pc.add_subparsers(dest="compute_action", required=True)

    # ── run ──────────────────────────────────────────────────
    pcr = sub_c.add_parser("run", help="离线批量计算")
    pcr.add_argument("--date", type=str)
    pcr.add_argument("--start", type=str)
    pcr.add_argument("--end", type=str)
    pcr.add_argument("--symbols", type=str)
    pcr.add_argument(
        "--scope",
        choices=["900", "commercial", "all"],
        help="股票范围快捷方式: 900只/商业列表/全部",
    )
    pcr.add_argument(
        "--isolate", action="store_true", help="进程隔离：每日期启子进程，防内存泄漏"
    )
    pcr.add_argument(
        "--fast", action="store_true", help="使用 FR.compute_factors_batch 备选路径"
    )
    pcr.add_argument("--data-dir", type=str)
    pcr.add_argument("--min-days", type=int, default=60)
    pcr.add_argument("--force", action="store_true")
    pcr.add_argument("--hot-update", action="store_true")
    pcr.add_argument("--retries", type=int, default=0, help="失败重试次数 (0=不重试)")
    pcr.add_argument(
        "--background", action="store_true", help="作为后台任务提交（返回 task_id）"
    )
    pcr.add_argument(
        "--timeout", type=int, default=7200, help="后台任务超时秒数（默认 7200）"
    )
    pcr.set_defaults(handler=_cmd_compute)

    # ── recompute ────────────────────────────────────────────
    pcrr = sub_c.add_parser("recompute", help="增量补算缺失因子列")
    pcrr.add_argument("--start-date", default="2022-06-01")
    pcrr.add_argument("--end-date", default="2026-05-04")
    pcrr.add_argument("--workers", type=int, default=4)
    pcrr.add_argument("--force", action="store_true")
    pcrr.add_argument("--min-days", type=int, default=300)
    pcrr.add_argument("--symbols", nargs="*")
    pcrr.add_argument("--limit-dates", type=int, default=0)
    pcrr.add_argument("--skip-alpha", action="store_true")
    pcrr.add_argument("--max-symbols", type=int, default=0)
    pcrr.add_argument(
        "--background", action="store_true", help="作为后台任务提交（返回 task_id）"
    )
    pcrr.add_argument(
        "--timeout", type=int, default=7200, help="后台任务超时秒数（默认 7200）"
    )
    pcrr.set_defaults(handler=_cmd_recompute)

    # ── pool ─────────────────────────────────────────────────
    pcp = sub_c.add_parser("pool", help="因子池：向量化算90+因子+IC评估")
    pcp.add_argument("--cache-dir", default="data_cache")
    pcp.add_argument("--start", default="2025-05-01")
    pcp.add_argument("--end", default="2026-04-30")
    pcp.add_argument("--min-dates", type=int, default=20)
    pcp.add_argument("--min-stocks", type=int, default=50)
    pcp.add_argument(
        "--output-dir",
        type=str,
        help="输出目录（默认 data_cache/temp/evaluation/factor_pool_scan/）",
    )
    pcp.add_argument(
        "--background", action="store_true", help="作为后台任务提交（返回 task_id）"
    )
    pcp.add_argument(
        "--timeout", type=int, default=7200, help="后台任务超时秒数（默认 7200）"
    )
    pcp.set_defaults(handler=_cmd_pool)

    # ── composite ────────────────────────────────────────────
    pcc = sub_c.add_parser("composite", help="因子组合：聚类去重+枚举寻优")
    pcc.add_argument("--cache-dir", default="data_cache")
    pcc.add_argument("--start", default="2025-05-01")
    pcc.add_argument("--end", default="2026-04-30")
    pcc.add_argument("--icir-threshold", type=float, default=0.1)
    pcc.add_argument("--corr-threshold", type=float, default=0.5)
    pcc.add_argument("--max-factors", type=int, default=30)
    pcc.add_argument(
        "--background", action="store_true", help="作为后台任务提交（返回 task_id）"
    )
    pcc.add_argument(
        "--timeout", type=int, default=7200, help="后台任务超时秒数（默认 7200）"
    )
    pcc.set_defaults(handler=_cmd_composite)

    # ── backfill ─────────────────────────────────────────────
    pcb = sub_c.add_parser("backfill", help="回填因子（--mode 选择策略）")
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
    pcb.add_argument(
        "--no-preload", action="store_true", help="不预加载 SessionDataSource"
    )
    pcb.add_argument("--dry-run", action="store_true", help="只预览，不执行")
    pcb.add_argument(
        "--retries", type=int, default=0, help="每日期失败重试次数 (0=不重试)"
    )
    pcb.add_argument(
        "--factor-category",
        type=str,
        default=None,
        help="只计算指定类别的因子 (如 guosheng, technical, financial)",
    )
    pcb.add_argument(
        "--factors",
        type=str,
        default=None,
        help="只计算指定的因子列表，逗号分隔",
    )
    pcb.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="自定义因子输出目录 (默认 FACTOR_CACHE_DIR)",
    )
    pcb.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="自定义行情数据目录 (默认 CACHE_DIR/market_data)",
    )
    pcb.add_argument(
        "--skip-factors",
        type=str,
        default=None,
        help="跳过指定的因子，逗号分隔（如 mom_1y,return_max_1m）",
    )
    pcb.add_argument(
        "--force", action="store_true", help="强制重新计算（覆盖已有数据）"
    )
    pcb.add_argument(
        "--background", action="store_true", help="作为后台任务提交（返回 task_id）"
    )
    pcb.add_argument(
        "--timeout", type=int, default=7200, help="后台任务超时秒数（默认 7200）"
    )
    from ._backfill_cmds import _cmd_backfill_dispatch

    pcb.set_defaults(handler=_cmd_backfill_dispatch)

    # ── api ──────────────────────────────────────────────────
    pca = sub_c.add_parser("api", help="FactorAPI实时查询")
    pca.add_argument("--symbols", type=str, required=True)
    pca.add_argument("--factors", type=str, required=True)
    pca.add_argument("--start", type=str)
    pca.add_argument("--end", type=str)
    pca.add_argument("--count", type=int, default=DEFAULT_COUNT)
    pca.add_argument("--winsorize", action="store_true")
    pca.add_argument("--standardize", action="store_true")
    from ._meta_cmds import _cmd_api

    pca.set_defaults(handler=_cmd_api)

    # ── series ──────────────────────────────────────────────
    pcs = sub_c.add_parser("series", help="单因子时序")
    pcs.add_argument("--name", type=str, required=True)
    pcs.add_argument("--symbol", type=str, required=True)
    pcs.add_argument("--end", type=str)
    pcs.add_argument("--count", type=int, default=DEFAULT_COUNT)
    pcs.add_argument("--timeout", type=float, help="数据源调用超时(秒)")
    from ._meta_cmds import _cmd_series

    pcs.set_defaults(handler=_cmd_series)

    # ── expr ─────────────────────────────────────────────────
    pce = sub_c.add_parser("expr", help="表达式引擎 (compile/compute/functions)")
    pce.add_argument("expr_action", choices=["compile", "compute", "functions"])
    pce.add_argument("formula", type=str, nargs="?", default=None, help="公式表达式")
    pce.add_argument("--symbol", type=str)
    pce.add_argument("--end", type=str)
    pce.add_argument("--count", type=int, default=DEFAULT_COUNT)
    pce.set_defaults(handler=_cmd_expr)
