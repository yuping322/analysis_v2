"""Factor CLI — eval 全面评估：校验 + IC + 稳定性 + 商业对比。"""

from __future__ import annotations

import argparse
import datetime
import logging
import shutil
import tempfile
from pathlib import Path
from typing import NamedTuple

import pandas as pd

from analysis_v2.core.config import TEMP_EVALUATION_DIR
from analysis_v2.core.run_context import get_run_context, has_run_context

logger = logging.getLogger(__name__)


# ═══ expression file parser ══════════════════════════════════


class ParsedExpr(NamedTuple):
    """Parsed expression from file or CLI."""

    name: str
    expr: str


def parse_expr_file(path: str | Path) -> list[ParsedExpr]:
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
    results: list[ParsedExpr] = []
    parts = _split_by_top_level_commas(expr_str)
    for i, part in enumerate(parts):
        part = part.strip()
        if not part:
            continue
        results.append(ParsedExpr(name=f"expr_{i + 1}", expr=part))
    return results


def _split_by_top_level_commas(s: str) -> list[str]:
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


# ═══ IC evaluation (parquet factors) ═════════════════════════


def _run_ic_impl(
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
    factor_dir: str | None = None,
) -> int:
    """Regular factor IC evaluation."""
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
        factor_dir=factor_dir,
    )
    return cmd_evaluate(ns)


# ═══ IC evaluation (expressions) ═════════════════════════════


def _run_expr_impl(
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

    try:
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

    periods_raw = getattr(args, "periods", None)
    if periods_raw:
        eval_periods = [int(p.strip()) for p in periods_raw.split(",")]
    else:
        eval_periods = [1, 5, 10, 20]

    from analysis_v2.evaluation.data import build_returns_panel

    returns_dict = build_returns_panel(close_panel, periods=eval_periods)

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

            factor_df = factor_panel.to_frame(name=pe.name)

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

    output_dir = getattr(args, "output_dir", None)
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / "expr_ic_results.csv"
        df.to_csv(out_path, index=False)
        print(f"\nResults saved to {out_path}")

    fmt = getattr(args, "output", "csv")
    if fmt != "csv" and fmt != "all":
        pass

    return 0


# ═══ IC stability analysis ═════════════════════════════════


def _run_stability_impl() -> int:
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


# ═══ Commercial comparison (compute + compare) ════════════════


def _run_compare_impl(
    dates: list[str],
    lookback: str = "2025-06-01",
    batch_size: int = 400,
    workers: int = 6,
    no_save: bool = False,
    no_compare: bool = False,
) -> int:
    """Batch compute factors then compare with commercial data."""
    try:
        from analysis_v2.evaluation.factor_comparison.commercial_compare import (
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


def _run_factor_diff_impl(
    dates: str | None = None,
    all_dates: bool = False,
    output: str | None = None,
) -> int:
    """Multi-date factor quality comparison (A/B grading)."""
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


def _run_full_compare_impl(
    date: str = "2026-04-29",
    tolerance: float = 0.01,
    output: str | None = None,
) -> int:
    """Single-date categorized factor comparison with Markdown report."""
    try:
        from analysis_v2.evaluation.factor_comparison.full_compare import (
            run_full_compare,
        )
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


# ═══ Shared data loading (Phases 2b / 5) ═══════════════════════


def _load_panels(
    date: str,
    factors_filter: str | None = None,
    start: str | None = None,
    end: str | None = None,
    factor_dir: str | None = None,
    max_factors: int = 300,
) -> tuple[dict[str, pd.DataFrame] | None, pd.DataFrame | None]:
    """Load factor panels and forward-returns panel for Phases 2b/5.

    Discovers all available factor names, loads factor panels via DataLoader,
    and builds a 1-period forward returns panel from close prices.
    """
    from analysis_v2.evaluation.cli.discovery import FactorDiscovery
    from analysis_v2.evaluation.cli.loader import DataLoader
    from analysis_v2.evaluation.data import build_returns_panel

    fdir = factor_dir or str(
        Path(__file__).resolve().parents[3] / "data_cache" / "factors"
    )
    mdir = str(
        Path(__file__).resolve().parents[3]
        / "data_cache"
        / "market_data"
        / "daily"
        / "stock_daily"
    )

    discovery = FactorDiscovery(fdir)
    if factors_filter:
        names = discovery.filter_by_name(
            [f.strip() for f in factors_filter.split(",")]
        )
    else:
        names = discovery.get_all_factor_names()
        if len(names) > max_factors:
            names = names[:max_factors]
            logger.info("Limiting factor panels to %d factors", max_factors)

    if not names:
        print("  No factors found.")
        return None, None

    loader = DataLoader(factor_dir=fdir, market_dir=mdir)
    d_start = start or str(pd.Timestamp(date) - pd.Timedelta(days=365))
    d_end = end or date

    factor_panels = loader.load_factor_panels(names, start_date=d_start, end_date=d_end)
    if not factor_panels:
        print("  No factor data loaded.")
        return None, None

    loaded = sum(1 for p in factor_panels.values() if not p.empty)
    print(f"  Loaded {loaded} / {len(names)} factor panels")

    close_panel = loader.load_close_panel(start_date=d_start, end_date=d_end)
    returns_dict = build_returns_panel(close_panel, periods=[1])
    returns_panel = returns_dict.get(1)

    if returns_panel is None or returns_panel.empty:
        print("  No returns data available.")
        return factor_panels, None

    return factor_panels, returns_panel


# ═══ Orchestrator ════════════════════════════════════════════


def _eval_and_cache_exprs(
    expr_file: str | None,
    expr_str: str | None,
    start: str | None,
    end: str | None,
) -> str:
    """Evaluate expressions and write factor panels to a temp directory.

    Returns the path to the temp factor directory (caller must clean up).
    """
    parsed: list[ParsedExpr] = []
    if expr_file:
        parsed.extend(parse_expr_file(expr_file))
    if expr_str:
        parsed.extend(parse_expr_string(expr_str))
    if not parsed:
        raise ValueError("No expressions provided")

    from analysis_v2.evaluation.cli.loader import DataLoader
    from analysis_v2.evaluation.cli.config import EvaluationConfig
    from analysis_v2.factors.expression.evaluator import evaluate_panel_expression, is_safe

    config = EvaluationConfig.defaults()
    loader = DataLoader(
        factor_dir=config.data.factor_dir,
        market_dir=config.data.market_dir,
    )
    close_panel = loader.load_extended_panel(start_date=start, end_date=end)
    raw_columns: dict = getattr(loader, "_raw_columns", {})

    if close_panel.empty:
        raise RuntimeError("No market data loaded")

    # Evaluate each expression to a (date × symbol) panel
    factor_panels: dict[str, pd.DataFrame] = {}
    for pe in parsed:
        if not is_safe(pe.expr):
            logger.warning("Expression '%s' is not safe — skipping", pe.expr)
            continue
        series = evaluate_panel_expression(pe.expr, close_panel, raw_columns)
        if series.isna().all():
            logger.warning("Expression '%s' produced all NaN — skipping", pe.expr)
            continue
        factor_panels[pe.name] = series.unstack("symbol")

    if not factor_panels:
        raise RuntimeError("All expressions produced invalid results")

    # Write to a temp factor directory (same layout as data_cache/factors)
    tmp_dir = Path(tempfile.mkdtemp(prefix="expr_eval_"))
    category = "expr"

    # Build one parquet per date with all expression factors as columns
    all_dates = sorted({d for p in factor_panels.values() for d in p.index})
    for date_str in all_dates:
        date_stamp = str(date_str)[:10]
        out_dir = tmp_dir / category / date_stamp
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "factors.parquet"

        combined = None
        for name, panel in factor_panels.items():
            if date_str in panel.index:
                row = panel.loc[date_str].dropna().to_frame(name)
                if combined is None:
                    combined = row
                else:
                    combined = combined.join(row, how="outer")

        if combined is not None and not combined.empty:
            combined.index.name = "symbol"
            combined = combined.reset_index()
            combined.insert(0, "date", date_stamp)
            combined.to_parquet(out_path, index=False)

    logger.info(
        "Expression factors written to %s (%d factors, %d dates)",
        tmp_dir,
        len(factor_panels),
        len(all_dates),
    )
    return str(tmp_dir)


def _run_eval_impl(
    date: str | None = None,
    start: str | None = None,
    end: str | None = None,
    full: bool = False,
    stability: bool = False,
    compare: bool = False,
    factors: str | None = None,
    periods: str = "1,5,10,20",
    tolerance: float = 0.01,
    output: str | None = None,
    expr_file: str | None = None,
    expr: str | None = None,
    correlation: bool = False,
    skip_returns: bool = False,
) -> int:
    """Factor evaluation pipeline.

    Phases: validate → IC → returns → (opt) stability → (opt) compare → (opt) correlation.

    Both cached factors and ad-hoc expressions go through the same pipeline.
    """
    eval_date = date or datetime.date.today().isoformat()

    tmp_factor_dir: str | None = None
    try:
        # ── Expression evaluation → temp factor cache ──
        if expr_file or expr:
            tmp_factor_dir = _eval_and_cache_exprs(expr_file, expr, start, end)
            factors = None  # evaluate all expression factors
            # Override factor_dir so the pipeline reads from temp cache
            # We pass it via _run_ic_impl / _run_eval_impl parameters

        print(f"\n{'=' * 60}")
        print(f"Factor Evaluation — {eval_date}")
        print(f"{'=' * 60}")

        # Phase 1: Validate
        print("\n[Phase 1/6] Validation")
        print("-" * 40)
        try:
            from analysis_v2.evaluation.factor_quality import run_basic_validation

            report = run_basic_validation(
                random_count=20, date_count=3, date=eval_date
            )
            print(report)
        except ImportError as e:
            print(f"  [SKIP] validation module not available: {e}")

        # Phase 2: IC
        print("\n[Phase 2/6] IC Evaluation")
        print("-" * 40)
        _run_ic_impl(
            factors=factors,
            periods=periods,
            workers=0,
            output="csv",
            output_dir=output,
            start=start,
            end=end,
            quick=False,
            top=None,
            config=None,
            factor_dir=tmp_factor_dir,
        )

        # Phase 2b: Factor Returns
        if not skip_returns:
            print("\n[Phase 2b/6] Factor Returns (Long-Short)")
            print("-" * 40)
            factor_panels, returns_panel = _load_panels(
                eval_date,
                factors_filter=factors,
                start=start,
                end=end,
                factor_dir=tmp_factor_dir,
            )
            if factor_panels:
                # Filter out empty/all-NaN panels
                factor_panels = {
                    k: v for k, v in factor_panels.items()
                    if not v.empty and not v.isna().all().all()
                }
            if factor_panels and returns_panel is not None:
                from analysis_v2.evaluation.factor_returns import (
                    compute_factor_returns,
                    print_returns_report,
                )

                ret_df = compute_factor_returns(factor_panels, returns_panel)
                print_returns_report(ret_df)
                if output and not ret_df.empty:
                    out_path = Path(output) / "factor_returns.csv"
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    ret_df.to_csv(out_path, index=False)
            else:
                print("  [SKIP] No factor/return data available.")
        else:
            print("\n[Phase 2b/6] Factor Returns — skipped (--skip-returns)")
            factor_panels = None

        # Phase 3: Stability
        run_stab = full or stability
        if run_stab:
            print("\n[Phase 3/6] IC Stability Analysis")
            print("-" * 40)
            _run_stability_impl()
        else:
            print("\n[Phase 3/6] IC Stability — skipped (use --stability or --full)")

        # Phase 4: Compare
        run_cmp = full or compare
        if run_cmp:
            print("\n[Phase 4/6] Commercial Data Comparison")
            print("-" * 40)
            _run_full_compare_impl(date=eval_date, tolerance=tolerance, output=output)
        else:
            print(
                "\n[Phase 4/6] Commercial Comparison — skipped"
                " (use --compare or --full)"
            )

        # Phase 5: Correlation
        run_corr = full or correlation
        if run_corr:
            print("\n[Phase 5/6] Factor Correlation")
            print("-" * 40)
            if factor_panels is None:
                factor_panels, _ = _load_panels(
                    eval_date,
                    factors_filter=factors,
                    start=start,
                    end=end,
                    factor_dir=tmp_factor_dir,
                )
                if factor_panels:
                    factor_panels = {
                        k: v for k, v in factor_panels.items()
                        if not v.empty and not v.isna().all().all()
                    }
            if factor_panels and len(factor_panels) >= 2:
                from analysis_v2.evaluation.factor_correlation import (
                    run_correlation_report,
                )

                run_correlation_report(factor_panels)
            else:
                print("  [SKIP] Insufficient factor panels for correlation.")
        else:
            print(
                "\n[Phase 5/6] Factor Correlation — skipped"
                " (use --correlation or --full)"
            )

        print(f"\n{'=' * 60}")
        print(f"Evaluation complete — {eval_date}")
        print(f"{'=' * 60}")
        return 0

    finally:
        if tmp_factor_dir:
            shutil.rmtree(tmp_factor_dir, ignore_errors=True)


def _cmd_eval(args: argparse.Namespace) -> int:
    if not getattr(args, "output", None) and has_run_context():
        ctx = get_run_context()
        args.output = str(ctx.output_dir(TEMP_EVALUATION_DIR))

    if getattr(args, "background", False):
        from ..pipeline import submit_callable

        kwargs = {
            k: getattr(args, k)
            for k in (
                "date",
                "start",
                "end",
                "full",
                "stability",
                "compare",
                "factors",
                "periods",
                "tolerance",
                "output",
                "expr_file",
                "expr",
                "correlation",
                "skip_returns",
            )
        }
        task_id = submit_callable(
            name=f"eval:{args.date or 'today'}",
            fn=_run_eval_impl,
            kwargs=kwargs,
            timeout=getattr(args, "timeout", 7200),
        )
        print(f"Task submitted: {task_id}")
        return 0

    return _run_eval_impl(
        date=args.date,
        start=args.start,
        end=args.end,
        full=args.full,
        stability=args.stability,
        compare=args.compare,
        factors=args.factors,
        periods=args.periods,
        tolerance=args.tolerance,
        output=args.output,
        expr_file=getattr(args, "expr_file", None),
        expr=getattr(args, "expr", None),
        correlation=getattr(args, "correlation", False),
        skip_returns=getattr(args, "skip_returns", False),
    )


# ═══ Register ════════════════════════════════════════════════


def register(sub: argparse._SubParsersAction) -> None:
    pe = sub.add_parser("eval", help="因子全面评估：校验 + IC + 多空收益 + 稳定性 + 商业对比 + 相关性")

    pe.add_argument("--date", type=str, default=None,
                    help="评估日期 YYYY-MM-DD（默认今天）")
    pe.add_argument("--start", type=str, default=None, help="日期范围起始")
    pe.add_argument("--end", type=str, default=None, help="日期范围结束")

    pe.add_argument("--full", action="store_true",
                    help="完整评估（含稳定性 + 商业对比 + 相关性）")
    pe.add_argument("--stability", action="store_true",
                    help="包含多年滚动IC_IR稳定性分析")
    pe.add_argument("--compare", action="store_true", help="包含商业数据对比")
    pe.add_argument("--correlation", action="store_true", help="包含因子间相关性分析")

    pe.add_argument("--skip-returns", action="store_true",
                    help="跳过多空收益分析")

    pe.add_argument("--expr-file", type=str, default=None, help="表达式文件路径")
    pe.add_argument("--expr", type=str, default=None, help="逗号分隔的表达式列表")

    pe.add_argument("--factors", type=str, help="逗号分隔因子名")
    pe.add_argument("--periods", type=str, default="1,5,10,20", help="远期收益周期")

    pe.add_argument("--tolerance", type=float, default=0.01, help="商业数据比对容差")
    pe.add_argument("--output", type=str, help="输出目录")

    pe.add_argument("--background", action="store_true", help="作为后台任务提交")
    pe.add_argument("--timeout", type=int, default=7200, help="后台任务超时秒数")

    pe.set_defaults(handler=_cmd_eval)
