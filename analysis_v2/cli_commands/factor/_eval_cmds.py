"""Factor CLI — eval commands: ic, stability, compare, diff, full."""

from __future__ import annotations

import argparse
import datetime
import logging
from pathlib import Path
from typing import NamedTuple

logger = logging.getLogger(__name__)


# ═══ expression file parser ══════════════════════════════════


class ParsedExpr(NamedTuple):
    """Parsed expression from file or CLI."""

    name: str
    expr: str


def parse_expr_file(path: str | Path) -> list[ParsedExpr]:
    """
    Parse expression file.

    Each line format:
      - ``factor_name = expression``  (named expression)
      - ``expression``                (anonymous, auto-numbered)

    Lines starting with ``#`` are comments.
    Empty lines are skipped.

    Returns:
        list[ParsedExpr]
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Expression file not found: {path}")

    results: list[ParsedExpr] = []
    counter = 1

    with open(path, encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue

            if "=" in line:
                name, expr = line.split("=", 1)
                name = name.strip()
                expr = expr.strip()
                if not name or not expr:
                    logger.warning("Skipping malformed line: %s", raw_line.rstrip())
                    continue
            else:
                name = f"expr_{counter}"
                expr = line
                counter += 1

            results.append(ParsedExpr(name=name, expr=expr))

    return results


def parse_expr_string(expr_str: str) -> list[ParsedExpr]:
    """
    Parse comma-separated expression string from CLI --expr argument.

    Handles commas inside parentheses by counting depth.

    Args:
        expr_str: comma-separated expressions,
            e.g. "rank(volume), close / sma(close, 20)"

    Returns:
        list[ParsedExpr]
    """
    results: list[ParsedExpr] = []
    parts = _split_by_top_level_commas(expr_str)
    for i, part in enumerate(parts):
        part = part.strip()
        if not part:
            continue
        results.append(ParsedExpr(name=f"expr_{i + 1}", expr=part))
    return results


def _split_by_top_level_commas(s: str) -> list[str]:
    """Split string by commas that are not inside parentheses."""
    parts: list[str] = []
    depth = 0
    start = 0
    for i, ch in enumerate(s):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append(s[start:i])
            start = i + 1
    parts.append(s[start:])
    return parts


# ═══ eval ic ════════════════════════════════════════════════


def _run_evaluate_regular_impl(
    factors: str | None = None,
    periods: str | None = None,
    workers: int = 0,
    output: str = "csv",
    output_dir: str | None = None,
    start: str | None = None,
    end: str | None = None,
    quick: bool = False,
    top: int | None = None,
    config: str | None = None,
) -> int:
    """Regular factor IC evaluation (extracted for --background support)."""
    if factors:
        factors_list = [f.strip() for f in factors.split(",")]
    else:
        factors_list = None
    if periods:
        periods_list = [int(p.strip()) for p in periods.split(",")]
    else:
        periods_list = None
    w = "auto" if workers == 0 else workers
    import argparse

    from analysis_v2.evaluation.cli.cmd_evaluate import cmd_evaluate

    ns = argparse.Namespace(
        factors=factors_list,
        periods=periods_list,
        workers=w,
        output=output,
        output_dir=output_dir,
        start=start,
        end=end,
        quick=quick,
        top=top,
        config=config,
    )
    return cmd_evaluate(ns)


def _cmd_evaluate(args: argparse.Namespace) -> int:
    expr_file = getattr(args, "expr_file", None)
    expr_str = getattr(args, "expr", None)

    if getattr(args, "background", False):
        from analysis_v2.pipeline import submit_callable

        if expr_file or expr_str:
            kwargs = {
                "expr_file": expr_file,
                "expr": expr_str,
                "output_dir": getattr(args, "output_dir", None),
                "output": getattr(args, "output", "csv"),
                "start": getattr(args, "start", None),
                "end": getattr(args, "end", None),
                "periods": getattr(args, "periods", None),
            }
            task_id = submit_callable(
                name=f"eval-expr:{Path(expr_file).stem if expr_file else 'inline'}",
                fn=_run_evaluate_expr_impl,
                kwargs=kwargs,
                timeout=getattr(args, "timeout", 7200),
            )
            print(f"Task submitted: {task_id}")
            return 0

        kwargs = {
            "factors": args.factors,
            "periods": args.periods,
            "workers": args.workers,
            "output": args.output,
            "output_dir": getattr(args, "output_dir", None),
            "start": getattr(args, "start", None),
            "end": getattr(args, "end", None),
            "quick": getattr(args, "quick", False),
            "top": getattr(args, "top", None),
            "config": getattr(args, "config", None),
        }
        task_id = submit_callable(
            name=f"eval-ic:{args.factors or 'all'}",
            fn=_run_evaluate_regular_impl,
            kwargs=kwargs,
            timeout=getattr(args, "timeout", 7200),
        )
        print(f"Task submitted: {task_id}")
        return 0

    # ── expression file / --expr mode ─────────────────────────────────────────
    if expr_file or expr_str:
        return _cmd_evaluate_expr(args, expr_file, expr_str)

    # ── regular factor evaluation ─────────────────────────────────────────────
    if args.factors:
        args.factors = [f.strip() for f in args.factors.split(",")]
    if args.periods:
        args.periods = [int(p.strip()) for p in args.periods.split(",")]
    if args.workers == 0:
        args.workers = "auto"
    from analysis_v2.evaluation.cli.cmd_evaluate import cmd_evaluate

    return cmd_evaluate(args)


def _run_evaluate_expr_impl(
    expr_file: str | None = None,
    expr: str | None = None,
    output_dir: str | None = None,
    output: str = "csv",
    start: str | None = None,
    end: str | None = None,
    periods: str | None = None,
) -> int:
    """Evaluate expressions as background task."""
    import argparse

    ns = argparse.Namespace(
        expr_file=expr_file,
        expr=expr,
        output_dir=output_dir,
        output=output,
        start=start,
        end=end,
        periods=periods,
    )
    return _cmd_evaluate_expr(ns, expr_file, expr)


def _cmd_evaluate_expr(
    args: argparse.Namespace,
    expr_file: str | None,
    expr_str: str | None,
) -> int:
    """
    Evaluate expressions from file or CLI string using safe_eval + IC computation.

    Loads raw market data, evaluates each expression, computes IC series,
    and prints a summary table.
    """
    # ── 1. Parse expressions ─────────────────────────────────────────────────
    parsed: list[ParsedExpr] = []
    if expr_file:
        try:
            parsed = parse_expr_file(expr_file)
        except FileNotFoundError:
            print(f"Error: expression file not found: {expr_file}")
            return 1
        except Exception as e:
            print(f"Error reading expression file: {e}")
            return 1
    if expr_str:
        parsed.extend(parse_expr_string(expr_str))

    if not parsed:
        print("Error: no expressions provided (use --expr-file or --expr)")
        return 1

    print(f"Evaluating {len(parsed)} expression(s) ...")

    # ── 2. Load market data panel ─────────────────────────────────────────────
    try:
        # Lazy import to avoid matplotlib dependency (evaluation.__init__ imports reporting)
        import importlib

        loader_mod = importlib.import_module("analysis_v2.evaluation.cli.loader")
        config_mod = importlib.import_module("analysis_v2.evaluation.cli.config")
        DataLoader = loader_mod.DataLoader
        EvaluationConfig = config_mod.EvaluationConfig

        config = EvaluationConfig.defaults()
        loader = DataLoader(
            factor_dir=config.data.factor_dir,
            market_dir=config.data.market_dir,
        )
        start = getattr(args, "start", None) or None
        end = getattr(args, "end", None) or None
        close_panel = loader.load_extended_panel(start_date=start, end_date=end)
        raw_columns = loader._raw_columns if hasattr(loader, "_raw_columns") else {}
    except Exception as e:
        print(f"Error loading market data: {e}")
        return 1

    if close_panel.empty:
        print("Error: no market data loaded")
        return 1

    print(
        f"Market data: {close_panel.shape[0]} dates \xd7 {close_panel.shape[1]} symbols"
    )

    # ── 3. Build returns panel ─────────────────────────────────────────────────
    periods_raw = getattr(args, "periods", None)
    if periods_raw:
        eval_periods = [int(p.strip()) for p in periods_raw.split(",")]
    else:
        eval_periods = [1, 5, 10, 20]

    from analysis_v2.evaluation.data import build_returns_panel

    returns_dict = build_returns_panel(close_panel, periods=eval_periods)

    # ── 4. Evaluate each expression ────────────────────────────────────────────
    from analysis_v2.core.ic_core import cross_sectional_ic, ic_summary
    from analysis_v2.factors.expression.safe_eval import (
        eval_on_extended_panel,
        is_safe,
    )

    rows: list[dict] = []
    for pe in parsed:
        if not is_safe(pe.expr):
            logger.warning("Expression '%s' is not safe — skipping", pe.expr)
            continue

        try:
            factor_panel = eval_on_extended_panel(pe.expr, close_panel, raw_columns)
            if factor_panel.empty or factor_panel.isna().all():
                logger.warning("Expression '%s' produced all-NaN — skipping", pe.expr)
                continue

            # Convert to DataFrame for cross_sectional_ic
            factor_df = factor_panel.to_frame(name=pe.name)

            # Use period=1 returns for primary IC
            rp = returns_dict.get(1, close_panel.pct_change().shift(-1))
            ic_series = cross_sectional_ic(factor_df, rp, method="rank", min_stocks=10)
            stats_dict = ic_summary(ic_series)

            row = {
                "factor": pe.name,
                "expression": pe.expr,
                "ic_mean": stats_dict["ic_mean"],
                "ic_std": stats_dict["ic_std"],
                "ic_ir": stats_dict["ic_ir"],
                "ic_pos_ratio": stats_dict["ic_positive_ratio"],
                "ic_pvalue": stats_dict["ic_significance"],
                "ic_decay": stats_dict["ic_decay"],
                "ic_half_life": stats_dict["ic_half_life"],
                "n_dates": stats_dict["n_dates"],
            }
            rows.append(row)
            print(
                f"  [{pe.name}] IC_mean={stats_dict['ic_mean']:.4f}, "
                f"IC_IR={stats_dict['ic_ir']:.2f}, n_dates={stats_dict['n_dates']}"
            )
        except Exception as e:
            logger.error("Expression '%s' failed: %s", pe.expr, e)
            continue

    if not rows:
        print("No expressions produced valid IC results")
        return 1

    # ── 5. Print summary table ────────────────────────────────────────────────
    import pandas as pd

    df = pd.DataFrame(rows)
    df = df.sort_values("ic_mean", ascending=False).reset_index(drop=True)

    print("\n" + "=" * 90)
    print("Expression IC Evaluation Summary")
    print("=" * 90)
    print(
        df[
            ["factor", "ic_mean", "ic_std", "ic_ir", "ic_pos_ratio", "n_dates"]
        ].to_string(index=False)
    )
    print("=" * 90)

    # Save if output dir specified
    output_dir = getattr(args, "output_dir", None)
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / "expr_ic_results.csv"
        df.to_csv(out_path, index=False)
        print(f"\nResults saved to {out_path}")

    # Print format
    fmt = getattr(args, "output", "csv")
    if fmt != "csv" and fmt != "all":
        # Only CSV currently supported for expr mode
        pass

    return 0


# ═══ eval stability ═════════════════════════════════════════


def _run_stability_impl() -> int:
    """Run IC stability analysis (extracted for --background support)."""
    try:
        from analysis_v2.evaluation.ic_stability import run_ic_stability_analysis
    except ImportError as e:
        print(f"Error: ic_stability module not available: {e}")
        return 1

    result = run_ic_stability_analysis()
    print(
        f"IC stability analysis done: {len(result.get('ensemble', result))} candidates"
    )
    return 0


def _cmd_stability(args: argparse.Namespace) -> int:
    if getattr(args, "background", False):
        from analysis_v2.pipeline import submit_callable

        task_id = submit_callable(
            name="stability",
            fn=_run_stability_impl,
            kwargs={},
            timeout=getattr(args, "timeout", 7200),
        )
        print(f"Task submitted: {task_id}")
        return 0

    return _run_stability_impl()


# ═══ eval compare ══════════════════════════════════════════


def _run_compare_impl(
    dates: list[str],
    lookback: str = "2025-06-01",
    batch_size: int = 400,
    workers: int = 6,
    no_save: bool = False,
    no_compare: bool = False,
) -> int:
    """Run compute-and-compare (extracted for --background support)."""
    try:
        from analysis_v2.evaluation.commercial_compare import (
            run_compute_and_compare,
        )
    except ImportError as e:
        print(f"Error: evaluation.commercial_compare module not available: {e}")
        return 1

    combined_metrics = []
    for date in dates:
        result = run_compute_and_compare(
            date=date,
            lookback_start=lookback,
            symbols_per_batch=batch_size,
            n_workers=workers,
            save=not no_save,
            compare=not no_compare,
        )
        if isinstance(result, dict) and "metrics" in result:
            combined_metrics.append(result["metrics"])

    if len(dates) > 1:
        print(f"\n{'=' * 90}")
        print(f"Multi-date summary ({len(dates)} dates):")
        print(f"{'=' * 90}")
        for m in combined_metrics:
            print(
                f"  {m['date']}: {m['symbols']} symbols, {m['elapsed_s']}s, "
                f"{m['result_rows']} rows \xd7 {m['result_cols']} cols"
            )
        cache_dir = (
            Path(__file__).resolve().parents[4] / "data_cache" / "temp" / "compare"
        )
        cache_dir.mkdir(parents=True, exist_ok=True)
        import pandas as pd

        pd.DataFrame(combined_metrics).to_csv(
            str(cache_dir / f"compare_metrics_{dates[0]}_{dates[-1]}.csv"), index=False
        )
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    if getattr(args, "background", False):
        from analysis_v2.pipeline import submit_callable

        # Expand date ranges upfront (needs to be serializable)
        dates = []
        for d in args.dates:
            if ".." in d:
                parts = d.split("..")
                start = datetime.date.fromisoformat(parts[0])
                end = datetime.date.fromisoformat(parts[1])
                cur = start
                while cur <= end:
                    dates.append(cur.isoformat())
                    cur += datetime.timedelta(days=1)
            else:
                dates.append(d)

        kwargs = {
            "dates": dates,
            "lookback": args.lookback,
            "batch_size": args.batch_size,
            "workers": args.workers,
            "no_save": args.no_save,
            "no_compare": args.no_compare,
        }
        task_id = submit_callable(
            name=f"compare:{dates[0]}_{dates[-1]}" if dates else "compare",
            fn=_run_compare_impl,
            kwargs=kwargs,
            timeout=getattr(args, "timeout", 7200),
        )
        print(f"Task submitted: {task_id}")
        return 0

    dates = []
    for d in args.dates:
        if ".." in d:
            parts = d.split("..")
            start = datetime.date.fromisoformat(parts[0])
            end = datetime.date.fromisoformat(parts[1])
            cur = start
            while cur <= end:
                dates.append(cur.isoformat())
                cur += datetime.timedelta(days=1)
        else:
            dates.append(d)

    return _run_compare_impl(
        dates=dates,
        lookback=args.lookback,
        batch_size=args.batch_size,
        workers=args.workers,
        no_save=args.no_save,
        no_compare=args.no_compare,
    )


# ═══ eval diff ══════════════════════════════════════════════


def _run_factor_diff_impl(
    dates: str | None = None,
    all_dates: bool = False,
    output: str | None = None,
) -> int:
    """Run factor diff comparison (extracted for --background support)."""
    try:
        from analysis_v2.evaluation.factor_quality import (
            run_multi_date_comparison,
        )
    except ImportError:
        print("Error: evaluation.factor_quality module not available")
        return 1

    if all_dates:
        date_list = None
    elif dates:
        date_list = [d.strip() for d in dates.split(",")]
    else:
        date_list = None

    result = run_multi_date_comparison(
        dates=date_list, output_path=output, verbose=True
    )
    if result.empty:
        print("No factor comparison results")
        return 1
    return 0


def _cmd_factor_diff(args: argparse.Namespace) -> int:
    if getattr(args, "background", False):
        from analysis_v2.pipeline import submit_callable

        kwargs = {
            "dates": args.dates,
            "all_dates": args.all,
            "output": args.output,
        }
        task_id = submit_callable(
            name="factor-diff",
            fn=_run_factor_diff_impl,
            kwargs=kwargs,
            timeout=getattr(args, "timeout", 7200),
        )
        print(f"Task submitted: {task_id}")
        return 0

    return _run_factor_diff_impl(
        dates=args.dates,
        all_dates=args.all,
        output=args.output,
    )


# ═══ eval full ═══════════════════════════════════════════════


def _run_full_compare_impl(
    date: str = "2026-04-29",
    tolerance: float = 0.01,
    output: str | None = None,
) -> int:
    """Run full factor comparison (extracted for --background support)."""
    try:
        from analysis_v2.evaluation.full_compare import run_full_compare
    except ImportError:
        print("Error: full_compare module not available")
        return 1

    result = run_full_compare(date, tolerance=tolerance, output=output)
    print(f"\nFull compare for {date}:")
    print(f"  Overlapping: {result['total_overlapping']}")
    print(
        f"  MATCH: {result['match']} | DIFF: {result['diff']} | NO_DATA: {result['no_data']}"
    )
    print(f"  Our-only: {result['our_only']} | Comm-only: {result['comm_only']}")
    if output:
        print(f"  Report: {output}")
    return 0


def _cmd_full_compare(args: argparse.Namespace) -> int:
    if getattr(args, "background", False):
        from analysis_v2.pipeline import submit_callable

        kwargs = {
            "date": args.date,
            "tolerance": args.tolerance,
            "output": args.output,
        }
        task_id = submit_callable(
            name=f"full-compare:{args.date}",
            fn=_run_full_compare_impl,
            kwargs=kwargs,
            timeout=getattr(args, "timeout", 7200),
        )
        print(f"Task submitted: {task_id}")
        return 0

    return _run_full_compare_impl(
        date=args.date,
        tolerance=args.tolerance,
        output=args.output,
    )


# ═══ Register subparsers ════════════════════════════════════


def register(sub: argparse._SubParsersAction) -> None:
    # ── eval (with nested subparsers) ─────────────────────────
    pe = sub.add_parser("eval", help="评估因子")
    sub_e = pe.add_subparsers(dest="eval_action", required=True)

    # ── validate ─────────────────────────────────────────────
    pev = sub_e.add_parser("validate", help="因子校验（--check-type 选择类型）")
    pev.add_argument(
        "--check-type",
        choices=["default", "comprehensive", "mapping", "quality", "cleaning"],
        default="default",
        help="校验类型: default=标准校验, comprehensive=跨日稳定性+IC+分布, "
        "mapping=单日映射验证, quality=财报数据质量, cleaning=清洗前后对比",
    )
    pev.add_argument("--random", type=int, default=20, help="随机因子数 (default)")
    pev.add_argument("--dates", type=int, default=3, help="日期数 (default)")
    pev.add_argument("--stability", action="store_true", help="稳定性审计 (default)")
    pev.add_argument("--api", action="store_true", help="API 审计 (default)")
    pev.add_argument(
        "--mode",
        choices=["mock", "real", "auto"],
        default="auto",
        help="mock=模拟外部依赖, real=真实数据, auto=自动",
    )
    pev.add_argument("--date", default=None, help="日期 YYYY-MM-DD (mapping/cleaning)")
    pev.add_argument("--date1", default="2026-04-28", help="第一天 (comprehensive)")
    pev.add_argument("--date2", default="2026-04-29", help="第二天 (comprehensive)")
    pev.add_argument("--symbols", type=int, default=90, help="采样股票数量 (quality)")
    pev.add_argument("--tolerance", type=float, default=0.05, help="比对容差 (quality)")
    pev.add_argument(
        "--tables",
        nargs="+",
        choices=["income", "balance", "cashflow"],
        default=["income", "balance", "cashflow"],
        help="财报表 (quality)",
    )
    pev.add_argument(
        "--output", type=str, default=None, help="报告输出路径 (quality/cleaning)"
    )
    pev.add_argument(
        "--no-clean", action="store_true", help="跳过商业端清洗 (cleaning)"
    )
    pev.add_argument(
        "--start", type=str, default=None, help="日期范围起始 (用于并发验证)"
    )
    pev.add_argument(
        "--end", type=str, default=None, help="日期范围结束 (用于并发验证)"
    )
    pev.add_argument(
        "--workers", type=int, default=1, help="并发进程数 (默认=1=不并发)"
    )
    pev.add_argument(
        "--background", action="store_true", help="作为后台任务提交（返回 task_id）"
    )
    pev.add_argument(
        "--timeout", type=int, default=7200, help="后台任务超时秒数（默认 7200）"
    )
    from ._validate_cmds import _cmd_validate_dispatch

    pev.set_defaults(handler=_cmd_validate_dispatch)

    # ── ic / evaluate ───────────────────────────────────────
    pei = sub_e.add_parser(
        "ic",
        help="IC评估打分（支持因子文件或表达式）",
    )
    pei.add_argument(
        "--expr-file",
        type=str,
        default=None,
        help="表达式文件路径，每行一个表达式，支持 '#' 注释和 '因子名 = 表达式' 格式",
    )
    pei.add_argument(
        "--expr",
        type=str,
        default=None,
        help="逗号分隔的表达式列表，e.g. 'rank(volume), close / ma(close, 20)'",
    )
    pei.add_argument("--factors", type=str)
    pei.add_argument("--periods", type=str)
    pei.add_argument("--workers", type=int, default=0)
    pei.add_argument(
        "--output", type=str, choices=["csv", "json", "html", "all"], default="csv"
    )
    pei.add_argument(
        "--output-dir", type=str, help="输出目录（默认 data_cache/temp/evaluation/）"
    )
    pei.add_argument("--start", type=str)
    pei.add_argument("--end", type=str)
    pei.add_argument("--quick", action="store_true")
    pei.add_argument("--top", type=int)
    pei.add_argument("--config", type=str)
    pei.add_argument(
        "--background", action="store_true", help="作为后台任务提交（返回 task_id）"
    )
    pei.add_argument(
        "--timeout", type=int, default=7200, help="后台任务超时秒数（默认 7200）"
    )
    pei.set_defaults(handler=_cmd_evaluate)

    # ── stability ────────────────────────────────────────────
    pes = sub_e.add_parser("stability", help="多年滚动IC_IR稳定性分析")
    pes.add_argument(
        "--background", action="store_true", help="作为后台任务提交（返回 task_id）"
    )
    pes.add_argument(
        "--timeout", type=int, default=7200, help="后台任务超时秒数（默认 7200）"
    )
    pes.set_defaults(handler=_cmd_stability)

    # ── compare ──────────────────────────────────────────────
    peco = sub_e.add_parser("compare", help="分批并发算因子 + 与商业数据对比")
    peco.add_argument(
        "dates",
        type=str,
        nargs="+",
        help="日期(s) 如 2026-03-04 或 2026-03-01..2026-03-07",
    )
    peco.add_argument("--lookback", default="2025-06-01", help="回看起始日期")
    peco.add_argument("--batch-size", type=int, default=400, help="每批股票数")
    peco.add_argument("--workers", type=int, default=6, help="并发进程数")
    peco.add_argument("--no-save", action="store_true", help="不保存因子结果")
    peco.add_argument("--no-compare", action="store_true", help="不与商业数据对比")
    peco.add_argument(
        "--background", action="store_true", help="作为后台任务提交（返回 task_id）"
    )
    peco.add_argument(
        "--timeout", type=int, default=7200, help="后台任务超时秒数（默认 7200）"
    )
    peco.set_defaults(handler=_cmd_compare)

    # ── diff ────────────────────────────────────────────────
    ped = sub_e.add_parser("diff", help="对比A/B两套因子数据质量")
    ped.add_argument(
        "--dates",
        type=str,
        default=None,
        help='逗号分隔日期, 如 "2026-01-05,2026-03-05"',
    )
    ped.add_argument("--all", action="store_true", help="对比所有公共日期")
    ped.add_argument("--output", type=str, default=None, help="自定义CSV输出路径")
    ped.add_argument(
        "--background", action="store_true", help="作为后台任务提交（返回 task_id）"
    )
    ped.add_argument(
        "--timeout", type=int, default=7200, help="后台任务超时秒数（默认 7200）"
    )
    ped.set_defaults(handler=_cmd_factor_diff)

    # ── full ────────────────────────────────────────────────
    pef = sub_e.add_parser(
        "full", help="全面因子对比（我方 vs 商业 CSV），含 Markdown 报告"
    )
    pef.add_argument("--date", default="2026-04-29", help="日期 YYYY-MM-DD")
    pef.add_argument("--tolerance", type=float, default=0.01, help="匹配容差")
    pef.add_argument("--output", default=None, help="报告输出路径")
    pef.add_argument(
        "--background", action="store_true", help="作为后台任务提交（返回 task_id）"
    )
    pef.add_argument(
        "--timeout", type=int, default=7200, help="后台任务超时秒数（默认 7200）"
    )
    pef.set_defaults(handler=_cmd_full_compare)
