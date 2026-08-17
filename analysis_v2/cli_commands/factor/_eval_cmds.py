"""Factor CLI — eval 全面评估：校验 + IC + 稳定性 + 商业对比。"""

from __future__ import annotations

import datetime
import logging
import shutil
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import pandas as pd

# ═══ cluster subcommand lives in stock_cluster.py ═══════════
from analysis_v2.core.config import TEMP_EVALUATION_DIR
from analysis_v2.core.run_context import get_run_context, has_run_context

if TYPE_CHECKING:
    import argparse

logger = logging.getLogger(__name__)


# ═══ expression file parser ══════════════════════════════════


class ParsedExpr(NamedTuple):
    """Parsed expression from file or CLI."""

    name: str
    expr: str


def parse_expr_file(path: str | Path) -> list[ParsedExpr]:
    path = Path(path)
    if not path.exists():
        msg = f"Expression file not found: {path}"
        raise FileNotFoundError(msg)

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
    chunk_days: int = 0,
) -> int:
    """Regular factor IC evaluation."""
    factors_list = [f.strip() for f in factors.split(",")] if factors else None
    periods_list = [int(p.strip()) for p in periods.split(",")] if periods else None
    w = "auto" if workers == 0 else workers
    import argparse

    from analysis_v2.evaluation.pipeline.cmd_evaluate import cmd_evaluate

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
        chunk_days=chunk_days,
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
            return 1
        except Exception:
            return 1
    if expr_str:
        parsed.extend(parse_expr_string(expr_str))

    if not parsed:
        return 1

    try:
        import importlib

        loader_mod = importlib.import_module("analysis_v2.evaluation.pipeline.loader")
        config_mod = importlib.import_module("analysis_v2.evaluation.pipeline.config")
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
    except Exception:
        return 1

    if close_panel.empty:
        return 1

    periods_raw = getattr(args, "periods", None)
    if periods_raw:
        eval_periods = [int(p.strip()) for p in periods_raw.split(",")]
    else:
        eval_periods = [1, 5, 10, 20]

    from analysis_v2.core.panel import build_returns_panel

    returns_dict = build_returns_panel(close_panel, periods=eval_periods)

    from analysis_v2.core.ic_core import cross_sectional_ic, ic_summary
    from analysis_v2.factors.expression import evaluate_panel_expression, is_safe

    rows: list[dict] = []
    for pe in parsed:
        if not is_safe(pe.expr):
            logger.warning("Expression '%s' is not safe — skipping", pe.expr)
            continue

        try:
            factor_panel = evaluate_panel_expression(pe.expr, close_panel, raw_columns)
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
        except Exception as e:
            logger.exception("Expression '%s' failed: %s", pe.expr, e)
            continue

    if not rows:
        return 1

    import pandas as pd

    df = pd.DataFrame(rows)
    df = df.sort_values("ic_mean", ascending=False).reset_index(drop=True)

    output_dir = getattr(args, "output_dir", None)
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / "expr_ic_results.csv"
        df.to_csv(out_path, index=False)

    fmt = getattr(args, "output", "csv")
    if fmt not in {"csv", "all"}:
        pass

    return 0


# ═══ IC stability analysis ═════════════════════════════════


def _run_stability_impl(start: str | None = None, end: str | None = None) -> int:
    try:
        from analysis_v2.evaluation.statistics.ic.ic_stability import (
            run_ic_stability_analysis,
        )
    except ImportError:
        return 1

    try:
        run_ic_stability_analysis(start=start, end=end)
    except ValueError as e:
        logger = logging.getLogger(__name__)
        logger.warning("Stability analysis skipped: %s", e)
        return 2
    return 0


def _run_factor_diff_impl(
    dates: str | None = None,
    all_dates: bool = False,
    output: str | None = None,
) -> int:
    """Multi-date factor quality comparison (A/B grading)."""
    try:
        from analysis_v2.evaluation.statistics.factor_quality import (
            run_multi_date_comparison,
        )
    except ImportError:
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
        return 1
    return 0


def _run_full_compare_impl(
    date: str = "2026-04-29",
    tolerance: float = 0.01,
    output: str | None = None,
) -> int:
    """Single-date categorized factor comparison with Markdown report."""
    try:
        from analysis_v2.evaluation.statistics.factor_comparison.full_compare import (
            run_full_compare,
        )
    except ImportError:
        return 1

    run_full_compare(date, tolerance=tolerance, output=output)
    if output:
        pass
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
    from analysis_v2.core.panel import build_returns_panel
    from analysis_v2.evaluation.pipeline.discovery import FactorDiscovery
    from analysis_v2.evaluation.pipeline.loader import DataLoader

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
        names = discovery.filter_by_name([f.strip() for f in factors_filter.split(",")])
    else:
        names = discovery.get_all_factor_names()
        if len(names) > max_factors:
            names = names[:max_factors]
            logger.info("Limiting factor panels to %d factors", max_factors)

    if not names:
        return None, None

    loader = DataLoader(factor_dir=fdir, market_dir=mdir)
    d_start = start or str(pd.Timestamp(date) - pd.Timedelta(days=365))
    d_end = end or date

    factor_panels = loader.load_factor_panels(names, start_date=d_start, end_date=d_end)

    # Fallback: 若 DataLoader 在指定 factor_dir 找不到（如该因子仅存在于 FactorCache
    # 注册的 consolidated_v3 中），尝试从 FactorCache 读
    if not factor_panels and factors_filter:
        try:
            from analysis_v2.core import FactorCache

            cache = FactorCache()
            requested = [f.strip() for f in factors_filter.split(",")]
            factor_panels = {}
            for n in requested:
                try:
                    fp = cache.get(n, d_start, d_end)
                    if fp is not None and not fp.empty:
                        factor_panels[n] = fp
                except Exception as e:
                    logger.warning("FactorCache fallback for '%s' failed: %s", n, e)
        except Exception as e:
            logger.warning("FactorCache fallback unavailable: %s", e)

    if not factor_panels:
        return None, None

    sum(1 for p in factor_panels.values() if not p.empty)

    close_panel = loader.load_close_panel(start_date=d_start, end_date=d_end)
    returns_dict = build_returns_panel(close_panel, periods=[1])
    returns_panel = returns_dict.get(1)

    if returns_panel is None or returns_panel.empty:
        return factor_panels, None

    # 与 factor_panels 对齐：columns 大写（loader._load_factor_panels_from_parquet
    # 把因子列名 upper() 了，但 close_panel 走 FactorCache.load_market_panel 不 upper()，
    # 导致 returns/factor columns 大小写不匹配 → IC 算不出）
    returns_panel.columns = returns_panel.columns.str.upper().str.strip()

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
        msg = "No expressions provided"
        raise ValueError(msg)

    from analysis_v2.evaluation.pipeline.config import EvaluationConfig
    from analysis_v2.evaluation.pipeline.loader import DataLoader
    from analysis_v2.factors.expression import evaluate_panel_expression, is_safe

    config = EvaluationConfig.defaults()
    loader = DataLoader(
        factor_dir=config.data.factor_dir,
        market_dir=config.data.market_dir,
    )
    close_panel = loader.load_extended_panel(start_date=start, end_date=end)
    raw_columns: dict = getattr(loader, "_raw_columns", {})

    if close_panel.empty:
        msg = "No market data loaded"
        logger.warning("All expressions produced invalid results - nothing to evaluate")
        return None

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
        logger.warning("All expressions produced invalid results - nothing to evaluate")
        return None

    # Write to a temp factor directory (same layout as data_cache/factors)
    tmp_dir = Path(tempfile.mkdtemp(prefix="expr_eval_"))
    category = "expr"

    # Build one parquet per date with all expression factors as columns
    all_dates = sorted({d for p in factor_panels.values() for d in p.index})
    for date_str in all_dates:
        date_stamp = str(date_str)[:10]
        out_dir = tmp_dir / category / date_stamp
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "factors_expr.parquet"

        combined = None
        for name, panel in factor_panels.items():
            if date_str in panel.index:
                row = panel.loc[date_str].dropna().to_frame(name)
                combined = row if combined is None else combined.join(row, how="outer")

        if combined is not None and not combined.empty:
            combined.index.name = "symbol"
            combined.to_parquet(out_path, index=True)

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
    factor_dir: str | None = None,
    workers: int = 4,
    chunk_days: int = 0,
    quick: bool = False,
) -> int:
    """Factor evaluation pipeline.

    Phases: validate → IC → returns → (opt) stability → (opt) compare → (opt) correlation.

    Both cached factors and ad-hoc expressions go through the same pipeline.
    """
    # No args at all → show usage
    if not factors and not expr_file and not expr and date is None:
        print("Error: specify --factors, --expr, --expr-file or --date")
        print(
            "Usage: analysis-v2 eval run --factors <factor1,factor2> [--start YYYY-MM-DD] [--end YYYY-MM-DD]"
        )
        return 2

    eval_date = date or datetime.date.today().isoformat()

    if start is None and end is None:
        end = datetime.date.today().isoformat()
        start = (datetime.date.today() - datetime.timedelta(days=90)).isoformat()
    elif start is not None and end is None:
        end = datetime.date.today().isoformat()

    tmp_factor_dir: str | None = None
    try:
        # ── Expression evaluation → temp factor cache ──
        if expr_file or expr:
            tmp_factor_dir = _eval_and_cache_exprs(expr_file, expr, start, end)
            factors = None  # evaluate all expression factors
            # Override factor_dir so the pipeline reads from temp cache

        # CLI-supplied factor_dir beats default; temp dir beats CLI dir
        effective_factor_dir = tmp_factor_dir or factor_dir or None

        if tmp_factor_dir is None and (expr_file or expr):
            logger.warning(
                "Expression evaluation produced no valid factors - skipping full evaluation"
            )
            return 1

        # Phase 1: Validate
        try:
            from analysis_v2.evaluation.statistics.factor_quality import (
                run_basic_validation,
            )

            run_basic_validation(random_count=20, date_count=3, date=eval_date)
        except ImportError:
            pass

        # Phase 2: IC
        _run_ic_impl(
            factors=factors,
            periods=periods,
            workers=0 if workers == 1 else workers,  # workers=1 means auto-detect
            output="csv",
            output_dir=output,
            start=start,
            end=end,
            quick=quick,
            top=None,
            config=None,
            factor_dir=effective_factor_dir,
            chunk_days=chunk_days,
        )

        # Phase 2b: Factor Returns
        if not skip_returns:
            factor_panels, returns_panel = _load_panels(
                eval_date,
                factors_filter=factors,
                start=start,
                end=end,
                factor_dir=effective_factor_dir,
            )
            if factor_panels:
                factor_panels = {
                    k: v
                    for k, v in factor_panels.items()
                    if not v.empty and not v.isna().all().all()
                }
            if factor_panels and returns_panel is not None:
                from analysis_v2.evaluation.statistics.ic.factor_returns import (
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
                pass
        else:
            factor_panels = None

        # Phase 3: Stability
        run_stab = full or stability
        if run_stab:
            _run_stability_impl(start=start, end=end)
        else:
            pass

        # Phase 4: Compare
        run_cmp = full or compare
        if run_cmp:
            _run_full_compare_impl(date=eval_date, tolerance=tolerance, output=output)
        else:
            pass

        # Phase 5: Correlation
        run_corr = full or correlation
        if run_corr:
            if factor_panels is None:
                factor_panels, _ = _load_panels(
                    eval_date,
                    factors_filter=factors,
                    start=start,
                    end=end,
                    factor_dir=effective_factor_dir,
                )
                if factor_panels:
                    factor_panels = {
                        k: v
                        for k, v in factor_panels.items()
                        if not v.empty and not v.isna().all().all()
                    }
            if factor_panels and len(factor_panels) >= 2:
                from analysis_v2.evaluation.statistics.ic.factor_correlation import (
                    run_correlation_report,
                )

                run_correlation_report(factor_panels)
            else:
                pass
        else:
            pass

        return 0

    finally:
        if tmp_factor_dir:
            shutil.rmtree(tmp_factor_dir, ignore_errors=True)


def _cmd_eval(args: argparse.Namespace) -> int:
    if not getattr(args, "output", None) and has_run_context():
        ctx = get_run_context()
        args.output = str(ctx.output_dir(TEMP_EVALUATION_DIR))

    out_dir = Path(args.output) if getattr(args, "output", None) else None
    sentinel = out_dir / ".started" if out_dir is not None else None
    if sentinel is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        sentinel.touch()
    try:
        if getattr(args, "background", False):
            from analysis_v2.cli_commands.pipeline import submit_callable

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
                    "factor_dir",
                    "workers",
                    "chunk_days",
                    "quick",
                )
            }
            submit_callable(
                name=f"eval:{args.date or 'today'}",
                fn=_run_eval_impl,
                kwargs=kwargs,
                timeout=getattr(args, "timeout", 7200),
            )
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
            factor_dir=getattr(args, "factor_dir", None),
            workers=getattr(args, "workers", 1),
            chunk_days=getattr(args, "chunk_days", 0),
            quick=getattr(args, "quick", False),
        )
    except BaseException:
        if out_dir is not None:
            try:
                if not any(out_dir.iterdir()):
                    out_dir.rmdir()
                elif sentinel is not None:
                    sentinel.unlink(missing_ok=True)
            except OSError:
                pass
        raise


# ═══ Register ════════════════════════════════════════════════


def register(sub: argparse._SubParsersAction) -> None:
    pe = sub.add_parser(
        "eval", help="因子全面评估：校验 + IC + 多空收益 + 稳定性 + 商业对比 + 相关性"
    )

    pe.add_argument(
        "--date", type=str, default=None, help="评估日期 YYYY-MM-DD（默认今天）"
    )
    pe.add_argument(
        "--start", type=str, default=None, help="日期范围起始（默认最近3个月）"
    )
    pe.add_argument("--end", type=str, default=None, help="日期范围结束（默认今天）")

    pe.add_argument(
        "--full", action="store_true", help="完整评估（含稳定性 + 商业对比 + 相关性）"
    )
    pe.add_argument(
        "--stability", action="store_true", help="包含多年滚动IC_IR稳定性分析"
    )
    pe.add_argument("--compare", action="store_true", help="包含商业数据对比")
    pe.add_argument("--correlation", action="store_true", help="包含因子间相关性分析")

    pe.add_argument("--skip-returns", action="store_true", help="跳过多空收益分析")

    pe.add_argument("--expr-file", type=str, default=None, help="表达式文件路径")
    pe.add_argument("--expr", type=str, default=None, help="逗号分隔的表达式列表")

    pe.add_argument(
        "--quick",
        action="store_true",
        help="快速评估模式（仅 IC + 分组收益，跳过详细评分）",
    )
    pe.add_argument(
        "--factor-dir",
        type=str,
        default=None,
        help="因子数据目录（默认 data_cache/factors）",
    )
    pe.add_argument("--factors", type=str, help="逗号分隔因子名")
    pe.add_argument("--periods", type=str, default="1,5,10,20", help="远期收益周期")
    pe.add_argument(
        "--workers", type=int, default=4, help="并行 worker 数（默认 4，设为 1 则串行）"
    )
    pe.add_argument(
        "--chunk-days",
        type=int,
        default=0,
        help="按日期分块评估（0=不分块，建议值 100-200）",
    )

    pe.add_argument("--tolerance", type=float, default=0.01, help="商业数据比对容差")
    pe.add_argument("--output", type=str, help="输出目录")

    pe.add_argument("--background", action="store_true", help="作为后台任务提交")
    pe.add_argument("--timeout", type=int, default=7200, help="后台任务超时秒数")

    pe.set_defaults(handler=_cmd_eval)

    register_eval_by_index(sub)


# ═══ eval-by-index ════════════════════════════════════════════


def _cmd_eval_by_index(args: argparse.Namespace) -> int:
    """按指数分组全面评估因子"""
    from pathlib import Path

    from analysis_v2.cli_commands.factor.eval_by_index import evaluate_index
    from analysis_v2.core.config import CACHE_DIR
    from analysis_v2.core.run_context import get_run_context

    indices = getattr(args, "indices", None)
    if not indices:
        return 1

    from analysis_v2.core.symbols import get_known_pools

    index_list = [i.strip().upper() for i in indices.split(",")]
    if "ALL" in index_list:
        index_list = get_known_pools()
    start = getattr(args, "start", None) or "2026-02-01"
    end = getattr(args, "end", None) or "2026-05-15"
    factor_names_str = getattr(args, "factors", None)
    factor_names = (
        [f.strip() for f in factor_names_str.split(",")] if factor_names_str else None
    )
    periods_str = getattr(args, "periods", "1,5,10,20")
    periods = [int(p.strip()) for p in periods_str.split(",")]

    run_id = get_run_context().run_id

    base_dir = getattr(args, "output", None)
    if base_dir:
        output_path = Path(base_dir)
    else:
        base_dir = CACHE_DIR / "temp" / "evaluation" / "by_index"
        output_path = base_dir / run_id

    all_results = []
    for idx in index_list:
        print(f"\n{'=' * 60}\nEvaluating: {idx}\n{'=' * 60}")
        result = evaluate_index(
            pool_name=idx,
            start_date=start,
            end_date=end,
            factor_names=factor_names,
            output_dir=output_path,
            periods=periods,
        )
        if not result.empty:
            all_results.append(result)
            sort_col = "total_score" if "total_score" in result.columns else "ic_ir"
            print(f"\nTop 5 by {sort_col}:")
            print(result.head(5).to_string(index=False))
        else:
            print(f"No results for {idx}")

    if all_results:
        combined = pd.concat(all_results, ignore_index=True)
        if "ic_ir" in combined.columns:
            pivot = combined.pivot_table(
                index="factor",
                columns="pool",
                values="ic_ir",
                aggfunc="mean",
            )
            matrix_path = output_path / "ic_ir_matrix.csv"
            pivot.to_csv(matrix_path)
            print(f"\nSaved IC_IR matrix to {matrix_path}")

    return 0


def register_eval_by_index(sub: argparse._SubParsersAction) -> None:
    """注册 eval-by-index 子命令"""
    pe = sub.add_parser(
        "eval-by-index",
        help="按指数分组评估因子（支持 HS300, ZZ500, ZZ1000 等）",
    )
    pe.add_argument(
        "--indices",
        type=str,
        required=True,
        help="逗号分隔的指数名称（如 HS300,ZZ500,ZZ1000），或 all（全部）",
    )
    pe.add_argument(
        "--start", type=str, default="2026-02-01", help="起始日期 YYYY-MM-DD"
    )
    pe.add_argument("--end", type=str, default="2026-05-15", help="截止日期 YYYY-MM-DD")
    pe.add_argument(
        "--factors", type=str, default=None, help="逗号分隔的因子名（默认全部）"
    )
    pe.add_argument(
        "--periods", type=str, default="1,5,10,20", help="远期收益周期（逗号分隔）"
    )
    pe.add_argument("--output", type=str, default=None, help="输出目录")
    pe.set_defaults(handler=_cmd_eval_by_index)
