"""Factor full-report CLI — 单因子完整评估报告 (FactorReport 的 CLI 入口)。

Usage:
    analysis-v2 factor full-report --name momentum_20d --start 2025-01-01 --end 2025-12-31
    analysis-v2 factor full-report --expr "close_20d / close_60d" --start 2025-01-01 --end 2025-12-31
    analysis-v2 factor full-report --name alpha001,alpha002 --pool HS300 --start 2025-01-01 --end 2025-05-01
"""

from __future__ import annotations

import json
import logging
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from analysis_v2.backtesting.types import BacktestConfig
from analysis_v2.cli_commands.factor._eval_cmds import (
    parse_expr_file,
    parse_expr_string,
)
from analysis_v2.core.config import FACTOR_CACHE_DIR, MARKET_DATA_DIR, TEMP_REPORTS_DIR
from analysis_v2.core.eval_config import QualityGateConfig
from analysis_v2.core.run_context import get_run_context, has_run_context
from analysis_v2.core.symbols import get_known_pools
from analysis_v2.core.stock_pools import get_stock_pool
from analysis_v2.evaluation.pipeline.discovery import FactorDiscovery
from analysis_v2.evaluation.pipeline.loader import DataLoader
from analysis_v2.evaluation.reporting.factor_report import FactorReport
from analysis_v2.evaluation.unified_types import UnifiedConfig
from analysis_v2.factors.expression import evaluate_panel_expression, is_safe

if TYPE_CHECKING:
    import argparse

logger = logging.getLogger(__name__)

# Default paths
_DEFAULT_FACTOR_DIR = FACTOR_CACHE_DIR
_DEFAULT_MARKET_DIR = MARKET_DATA_DIR / "daily" / "stock_daily"


def _resolve_known_pools(pool_names: list[str]) -> list[str]:
    known = set(get_known_pools())
    result = []
    for name in pool_names:
        name_upper = name.upper()
        if name_upper == "ALL":
            return list(known)
        if name_upper in known:
            result.append(name_upper)
        else:
            logger.warning(
                "Unknown pool '%s' — skipping (known: %s)", name, sorted(known)
            )
    return result


def _filter_by_pool(panel: pd.DataFrame, pool_name: str, date: str) -> pd.DataFrame:
    symbols = get_stock_pool(pool_name, date)
    symbol_set_upper = {s.upper() for s in symbols}
    keep = [c for c in panel.columns if c.upper() in symbol_set_upper]
    if keep:
        return panel[keep]
    return panel


def _dedup_cols_best(df: pd.DataFrame) -> pd.DataFrame:
    """Deduplicate columns by uppercase name, keeping the column with most non-NA values."""
    if df.columns.dtype != object:
        return df
    orig_cols = df.columns.tolist()
    upper_map = {c: c.upper() for c in orig_cols}
    seen_upper: dict[str, str] = {}
    cols_to_drop: list[str] = []
    for col in orig_cols:
        upper = upper_map[col]
        if upper in seen_upper:
            existing = seen_upper[upper]
            existing_non_na = df[existing].notna().sum()
            current_non_na = df[col].notna().sum()
            if current_non_na > existing_non_na:
                cols_to_drop.append(existing)
                seen_upper[upper] = col
            else:
                cols_to_drop.append(col)
        else:
            seen_upper[upper] = col
    result = df.drop(columns=cols_to_drop)
    result.columns = [upper_map[c] for c in result.columns]
    return result


def _default_market_dir() -> Path:
    return _DEFAULT_MARKET_DIR


def _default_factor_dir() -> Path:
    return _DEFAULT_FACTOR_DIR


def _generate_run_id() -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return f"full_report_{ts}"


# ── Command handler ──────────────────────────────────────────────


def _cmd_full_report(args: argparse.Namespace) -> int:
    start = args.start
    end = args.end
    factor_dir = Path(args.factor_dir) if args.factor_dir else _default_factor_dir()
    market_dir = Path(args.market_dir) if args.market_dir else _default_market_dir()
    n_quantiles = args.n_quantiles
    run_backtest = not args.no_backtest
    run_trace = not args.no_trace

    # Parse factor names and expressions
    factor_names: list[str] = []
    if args.name:
        factor_names = [n.strip() for n in args.name.split(",") if n.strip()]

    expressions: list[tuple[str, str]] = []  # (name, expression)
    if args.expr:
        expressions.extend((pe.name, pe.expr) for pe in parse_expr_string(args.expr))
    if args.expr_file:
        expressions.extend((pe.name, pe.expr) for pe in parse_expr_file(args.expr_file))

    if not factor_names and not expressions:
        logger.error("No factors specified. Use --name, --expr, or --expr-file")
        return 1

    # Resolve pools
    pool_names: list[str] = []
    if args.pool:
        raw_pools = [p.strip() for p in args.pool.split(",") if p.strip()]
        pool_names = _resolve_known_pools(raw_pools)

    # ── Phase 1: Load price data ──
    loader = DataLoader(factor_dir=str(factor_dir), market_dir=str(market_dir))
    logger.info("Loading close panel: %s -> %s", start, end)
    close_panel = loader.load_close_panel(start_date=start, end_date=end)
    if close_panel.empty:
        logger.error("No market data loaded from %s", market_dir)
        return 1
    # Normalize symbol case + deduplicate (parquet source may have mixed-case columns)
    dup_before = close_panel.shape[1]
    close_panel = _dedup_cols_best(close_panel)
    if close_panel.shape[1] < dup_before:
        logger.info(
            "Deduplicated close columns: %d -> %d", dup_before, close_panel.shape[1]
        )
    logger.info(
        "Close panel loaded: %s (dates=%d, stocks=%d)",
        close_panel.shape,
        close_panel.shape[0],
        close_panel.shape[1],
    )

    # ── Phase 2: Load factor data ──
    # Discover available factors from cache (for name-based lookup)
    discovery = FactorDiscovery(factor_dir=factor_dir)
    available_names = set(discovery.get_all_factor_names())

    # Load pre-computed factors from cache
    cache_names = [n for n in factor_names if n in available_names]
    missing_names = [n for n in factor_names if n not in available_names]

    if missing_names:
        warnings.warn(f"Factors not found in cache: {missing_names}", stacklevel=2)

    loaded_cache: dict[str, pd.DataFrame] = {}
    if cache_names:
        logger.info("Loading factor panels from cache: %s", cache_names)
        loaded_cache = loader.load_factor_panels(
            cache_names, start_date=start, end_date=end
        )
        for name in cache_names:
            if name not in loaded_cache:
                logger.warning(
                    "Factor '%s' could not be loaded (no data in range %s~%s)",
                    name,
                    start,
                    end,
                )
    # Normalize factor columns to uppercase + deduplicate
    for name in list(loaded_cache.keys()):
        loaded_cache[name] = _dedup_cols_best(loaded_cache[name])

    # Compute expressions
    loaded_expr: dict[str, pd.DataFrame] = {}
    if expressions:
        logger.info("Evaluating %d expressions ...", len(expressions))
        ext_panel = loader.load_extended_panel(start_date=start, end_date=end)
        raw_columns: dict = getattr(loader, "_raw_columns", {})
        for expr_name, expr in expressions:
            if not is_safe(expr):
                logger.warning(
                    "Expression '%s' (%s) is not safe — skipping", expr_name, expr
                )
                continue
            try:
                series = evaluate_panel_expression(expr, ext_panel, raw_columns)
                if series is None or series.isna().all():
                    logger.warning(
                        "Expression '%s' produced all NaN — skipping", expr_name
                    )
                    continue
                df = series.unstack("symbol")
                loaded_expr[expr_name] = _dedup_cols_best(df)
                logger.info(
                    "  Evaluated '%s' -> shape %s",
                    expr_name,
                    loaded_expr[expr_name].shape,
                )
            except Exception as e:
                logger.warning("Expression '%s' failed: %s — skipping", expr_name, e)

    # Combine all factor data
    all_factor_data: dict[str, pd.DataFrame] = {}
    all_factor_data.update(loaded_cache)
    all_factor_data.update(loaded_expr)

    if not all_factor_data:
        logger.error("No factor data could be loaded or computed")
        return 1

    # Create output directory (deferred until after all validation passes)
    output_dir = Path(args.output) if args.output else _compute_output_dir()
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Output directory: %s", output_dir)

    # If a list of pools is requested, run each pool separately
    if pool_names:
        return _run_with_pools(
            all_factor_data=all_factor_data,
            close_panel=close_panel,
            pool_names=pool_names,
            output_dir=output_dir,
            n_quantiles=n_quantiles,
            run_backtest=run_backtest,
            run_trace=run_trace,
            end=end,
        )

    # Otherwise, run on full universe
    return _run_factors(
        all_factor_data=all_factor_data,
        close_panel=close_panel,
        output_dir=output_dir,
        n_quantiles=n_quantiles,
        run_backtest=run_backtest,
        run_trace=run_trace,
        end=end,
        pool_name=None,
    )


def _compute_output_dir() -> Path:
    """计算输出目录路径（不创建目录）。"""
    if has_run_context():
        ctx = get_run_context()
        return TEMP_REPORTS_DIR / ctx.run_id
    return TEMP_REPORTS_DIR / _generate_run_id()


def _resolve_output_dir() -> Path:
    """计算并创建输出目录。"""
    d = _compute_output_dir()
    d.mkdir(parents=True, exist_ok=True)
    return d


def _run_with_pools(
    all_factor_data: dict[str, pd.DataFrame],
    close_panel: pd.DataFrame,
    pool_names: list[str],
    output_dir: Path,
    n_quantiles: int,
    run_backtest: bool,
    run_trace: bool,
    end: str,
) -> int:
    all_summaries: list[dict[str, Any]] = []
    first_date_str = str(close_panel.index[0].date())
    for pool_name in pool_names:
        # Filter close panel first (before creating directory)
        pool_symbols = set(get_stock_pool(pool_name, end or first_date_str))
        pool_close = close_panel[[c for c in close_panel.columns if c in pool_symbols]]
        if pool_close.empty or pool_close.shape[1] < 10:
            logger.warning(
                "Pool '%s' has only %d stocks — skipping",
                pool_name,
                pool_close.shape[1],
            )
            continue

        pool_dir = output_dir / pool_name.lower()
        pool_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Evaluating pool: %s", pool_name)

        # Filter factor data for this pool
        pool_factor_data = {
            name: panel[[c for c in panel.columns if c in pool_symbols]]
            for name, panel in all_factor_data.items()
        }

        summaries = _run_factors(
            all_factor_data=pool_factor_data,
            close_panel=pool_close,
            output_dir=pool_dir,
            n_quantiles=n_quantiles,
            run_backtest=run_backtest,
            run_trace=run_trace,
            end=end,
            pool_name=pool_name,
        )
        all_summaries.extend(summaries)

    # Save cross-pool summary
    if all_summaries:
        df = pd.DataFrame(all_summaries)
        df.to_csv(output_dir / "all_summary.csv", index=False)
        logger.info("Cross-pool summary saved: %s/all_summary.csv", output_dir)
    return 0


def _run_factors(
    all_factor_data: dict[str, pd.DataFrame],
    close_panel: pd.DataFrame,
    output_dir: Path,
    n_quantiles: int,
    run_backtest: bool,
    run_trace: bool,
    end: str,
    pool_name: str | None,
) -> list[dict[str, Any]]:
    all_summaries: list[dict[str, Any]] = []
    skipped_count = 0
    failed_count = 0

    qg_config = QualityGateConfig()

    qg_config.group.n_quantiles = n_quantiles  # type: ignore[attr-defined]
    config = UnifiedConfig(quality_gate=qg_config)

    bt_config = BacktestConfig()

    for factor_name, factor_df in all_factor_data.items():
        logger.info("Processing factor: %s (shape: %s)", factor_name, factor_df.shape)

        # Check for data gaps
        if factor_df.empty:
            logger.warning("Factor '%s' has no data — skipping", factor_name)
            skipped_count += 1
            continue

        actual_start = factor_df.index.min()
        actual_end = factor_df.index.max()
        n_dates = len(factor_df)
        n_stocks = factor_df.shape[1]

        if n_dates < 10:
            logger.warning(
                "Factor '%s' only has %d dates (<10) — skipping", factor_name, n_dates
            )
            skipped_count += 1
            continue
        if n_stocks < 5:
            logger.warning(
                "Factor '%s' only has %d stocks (<5) — skipping", factor_name, n_stocks
            )
            skipped_count += 1
            continue

        # Align with close panel
        aligned = DataLoader.align_panels(
            factor_df, close_panel, min_dates=10, min_stocks=5
        )
        if aligned[0] is None or aligned[0].empty or aligned[0].shape[0] < 5:
            logger.warning(
                "Factor '%s' insufficient aligned data — skipping", factor_name
            )
            skipped_count += 1
            continue
        aligned_factor, aligned_close = aligned

        # Trace date: default to last date in aligned data
        if len(aligned_close.index) > 0:
            trace_date = str(aligned_close.index[-1].date())
        else:
            trace_date = end or str(close_panel.index[-1].date())

        # Build and run report
        try:
            report = FactorReport(
                factor_data=aligned_factor,
                price_data=aligned_close,
                factor_name=factor_name,
                config=config,
                backtest_config=bt_config,
            )
            result = report.run(
                run_backtest=run_backtest, run_trace=run_trace, trace_date=trace_date
            )
        except Exception:
            logger.exception("Factor '%s' evaluation failed", factor_name)
            failed_count += 1
            continue

        # Save HTML report
        try:
            html_path = output_dir / f"{factor_name.lower()}_report.html"
            report.to_html(str(html_path))
            logger.info("  Report saved: %s", html_path)
        except Exception as e:
            logger.warning("  Failed to generate HTML for '%s': %s", factor_name, e)

        # Save comprehensive JSON
        try:
            json_path = output_dir / f"{factor_name}_summary.json"
            json_path.write_text(
                json.dumps(result.to_dict(), indent=2, default=str, ensure_ascii=False)
            )
        except Exception as e:
            logger.warning("  Failed to save JSON for '%s': %s", factor_name, e)

        # Export time series data as CSV
        try:
            csv_files = report.export_data(str(output_dir))
            for cf in csv_files:
                logger.debug("  Data exported: %s", cf)
        except Exception as e:
            logger.warning("  Failed to export CSV data for '%s': %s", factor_name, e)

        # Collect summary row
        summary_row = result.to_dict()
        summary_row["pool"] = pool_name or "all"
        summary_row["n_dates"] = n_dates
        summary_row["n_stocks"] = n_stocks
        summary_row["actual_start"] = (
            str(actual_start.date())
            if hasattr(actual_start, "date")
            else str(actual_start)
        )
        summary_row["actual_end"] = (
            str(actual_end.date()) if hasattr(actual_end, "date") else str(actual_end)
        )
        all_summaries.append(summary_row)

        # Print one-line summary
        score = result.score
        grade = score.grade if score else "N/A"
        total = score.total_score if score else 0.0
        logger.info(
            "  [%s] grade=%s score=%.2f dates=%d stocks=%d",
            factor_name,
            grade,
            total,
            n_dates,
            n_stocks,
        )

    # Save summary
    if all_summaries:
        df = pd.DataFrame(all_summaries)
        df.to_csv(output_dir / "summary.csv", index=False)
        logger.info("Summary saved: %s/summary.csv", output_dir)

    # Report failures and skips
    if failed_count:
        logger.error("%d factor(s) failed during evaluation", failed_count)
    if skipped_count:
        logger.warning("%d factor(s) skipped (insufficient data)", skipped_count)

    return all_summaries


# ── CLI Registration ──────────────────────────────────────────────


def register(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser(
        "full-report",
        help="单因子完整报告：评估 + 回测 + Plotly HTML 仪表盘",
        description="生成单个因子的完整评估报告，包括 IC 分析、收益分析、回测结果和截面快照。"
        "支持从缓存加载预计算因子或直接传入表达式。",
    )

    # Factor source (mutually exclusive groups, but enforced by handler)
    p.add_argument(
        "--name",
        type=str,
        default=None,
        help="因子名称（逗号分隔，从缓存加载。如 momentum_20d,alpha101_001）",
    )
    p.add_argument(
        "--expr",
        type=str,
        default=None,
        help="因子表达式（如 'close_20d / close_60d'）",
    )
    p.add_argument(
        "--expr-file",
        type=str,
        default=None,
        help="表达式文件路径（每行一个表达式，支持 name=expr 格式）",
    )

    # Date range
    p.add_argument("--start", type=str, required=True, help="开始日期 YYYY-MM-DD")
    p.add_argument("--end", type=str, required=True, help="结束日期 YYYY-MM-DD")

    # Optional paths
    p.add_argument(
        "--factor-dir",
        type=str,
        default=None,
        help=f"因子缓存目录（默认 {_DEFAULT_FACTOR_DIR}）",
    )
    p.add_argument(
        "--market-dir",
        type=str,
        default=None,
        help=f"行情数据目录（默认 {_DEFAULT_MARKET_DIR}）",
    )
    p.add_argument(
        "--output",
        type=str,
        default=None,
        help="输出目录（默认 data_cache/temp/reports/<run_id>/）",
    )

    # Pool filtering
    p.add_argument(
        "--pool",
        type=str,
        default=None,
        help="股票池过滤（逗号分隔，如 HS300,ZZ500,ZZ1000）",
    )

    # Evaluation parameters
    p.add_argument(
        "--n-quantiles",
        type=int,
        default=5,
        help="分位数数量（默认 5）",
    )

    # Backtest and trace
    p.add_argument(
        "--no-backtest",
        action="store_true",
        help="跳过回测（默认开启回测）",
    )
    p.add_argument(
        "--no-trace",
        action="store_true",
        help="关闭 Trace 截面诊断（默认开启）",
    )

    p.set_defaults(handler=_cmd_full_report)
