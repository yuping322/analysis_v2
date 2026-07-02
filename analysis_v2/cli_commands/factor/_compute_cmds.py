"""Factor CLI — compute commands: pool, composite, api, series, expr."""

from __future__ import annotations

import argparse
import logging
import re

from analysis_v2.core.cli_utils import _to_human, _to_json
from analysis_v2.core.config import TEMP_EVALUATION_DIR
from analysis_v2.core.run_context import get_run_context, has_run_context

logger = logging.getLogger(__name__)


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
        from analysis_v2.evaluation.statistics.fast_batch_evaluator import run_factor_pool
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
    # Use RunContext output dir when no explicit --output-dir is given
    if not getattr(args, "output_dir", None) and has_run_context():
        ctx = get_run_context()
        args.output_dir = str(ctx.output_dir(TEMP_EVALUATION_DIR / "factor_pool_scan"))

    if getattr(args, "background", False):
        from ..pipeline import submit_callable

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
        from analysis_v2.evaluation.statistics.composite import run_composite_research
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
        from ..pipeline import submit_callable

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
        from analysis_v2.core.field_mapping import normalize_symbol
        from analysis_v2.data import _ensure_initialized, get_stock_daily

        _ensure_initialized()
        ohlcv = get_stock_daily(normalize_symbol(args.symbol), end_date=args.end, count=args.count)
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
    """Register 'compute' subparser with nested subcommands."""
    from analysis_v2.core.config import DEFAULT_COUNT

    # ── compute (with nested subparsers) ─────────────────────
    pc = sub.add_parser("compute", help="计算因子（pool/composite/api/series/expr）")
    sub_c = pc.add_subparsers(dest="compute_action", required=True)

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
