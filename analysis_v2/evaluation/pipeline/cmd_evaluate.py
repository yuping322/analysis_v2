"""
cmd_evaluate — CLI evaluate 子命令入口

整合 FactorDiscovery, DataLoader, EvaluationEngine, ReportGenerator
"""

from __future__ import annotations

import argparse
import logging
import time

from .config import EvaluationConfig
from .discovery import FactorDiscovery
from .engine import EvaluationEngine
from .reporter import ReportGenerator

logger = logging.getLogger(__name__)


def _log_empty_results_error(
    engine: EvaluationEngine,
    factor_names: list[str],
    is_quick: bool,
    config: EvaluationConfig,
) -> None:
    """Diagnose why evaluation produced empty results and log a specific error.

    Distinguishes between three root causes so the user knows which fix to apply:
      A) Factors not found in cache (none of the requested names mapped to cached files).
      B) Market / close panel data missing for the date range.
      C) Evaluation ran but produced no rows (e.g. all-NAN factors, date mismatch).
    """
    requested = set(config.evaluation.factors or [])
    if requested:
        cached = set(getattr(engine, "available_factors", set()) or set())
        missing = requested - cached
        if missing and not cached.intersection(requested):
            logger.error(
                "Evaluation empty: %d requested factor(s) not found in cache: %s",
                len(missing),
                sorted(missing)[:10],
            )
            logger.error(
                "Fix: pre-compute via `analysis-v2 factor pool` or "
                "`analysis-v2 factor-batch`, then re-run."
            )
            return

    try:
        has_close = bool(getattr(engine, "has_close_panel", lambda: False)())
    except Exception:
        has_close = False
    if is_quick and not has_close:
        logger.error(
            "Evaluation empty: quick mode requires a close panel for IC+spread, "
            "but no close panel data is available for range [%s, %s].",
            config.data.start_date,
            config.data.end_date,
        )
        logger.error(
            "Fix: run `analysis-v2 data sync daily` to populate market data, "
            "or re-run without --quick to use returns-based evaluation."
        )
        return

    if is_quick:
        logger.error(
            "Evaluation empty: quick mode produced no rows for %d factor(s) on "
            "range [%s, %s]. Likely causes: all-NaN factor values, date mismatch "
            "between factor and close panels, or empty intersection of symbols.",
            len(factor_names),
            config.data.start_date,
            config.data.end_date,
        )
    else:
        logger.error(
            "Evaluation empty: engine produced no rows for %d factor(s) on "
            "range [%s, %s]. Likely causes: factor or returns data missing for "
            "this range, all-NaN values, or empty symbol intersection.",
            len(factor_names),
            config.data.start_date,
            config.data.end_date,
        )
    logger.error(
        "Fix: verify `data_cache/factors/` and `data_cache/market_data/` contain "
        "data for the requested range; check factor list via `analysis-v2 factor list`."
    )


def cmd_evaluate(args: argparse.Namespace) -> int:
    """
    evaluate 子命令主入口。

    流程:
    1. 加载/合并配置
    2. 发现因子
    3. 加载数据
    4. 执行评估
    5. 生成报告
    """
    t_start = time.time()

    # 1. 配置
    if hasattr(args, "config") and args.config:
        config = EvaluationConfig.from_yaml(args.config)
        logger.info("Loaded config from %s", args.config)
    else:
        config = EvaluationConfig.defaults()

    config = config.merge_cli(args)
    n_workers = config.parallel.effective_workers()

    # 2. 因子发现
    discovery = FactorDiscovery(config.data.factor_dir)
    if config.evaluation.factors:
        factor_names = discovery.filter_by_name(config.evaluation.factors)
        logger.info("Filtered to %d factors: %s", len(factor_names), factor_names)
    else:
        factor_names = discovery.get_all_factor_names()

    logger.info("Found %d factors to evaluate", len(factor_names))
    if not factor_names:
        if config.evaluation.factors:
            logger.error(
                "Requested factors not in cache: %s", config.evaluation.factors
            )
            logger.error(
                "To pre-compute: analysis-v2 factor-batch or analysis-v2 factor pool"
            )
            logger.info(
                "Available cached factors: %d (use --quick to scan all)",
                len(discovery.get_all_factor_names()),
            )
        else:
            logger.error(
                "No factors found in cache. Check data_cache path: %s",
                config.data.factor_dir,
            )
        return 1

    # 打印类别分布
    try:
        cat_summary = discovery.summary()
        logger.info("Factor categories:\n%s", cat_summary.to_string(index=False))
    except Exception as exc:
        logger.debug("Factor category summary unavailable: %s", exc)

    # 3. 执行评估
    engine = EvaluationEngine(config)
    is_quick = config.evaluation.quick

    if is_quick:
        logger.info("Quick evaluation mode (IC + spread only)")
        results_df = engine.run_quick(factor_names=factor_names)
    elif config.evaluation.chunk_days > 0:
        logger.info(
            "Chunked evaluation mode (chunk_days=%d)", config.evaluation.chunk_days
        )
        results_df = engine.run_chunked(
            factor_names=factor_names,
            chunk_days=config.evaluation.chunk_days,
        )
    else:
        results_df = engine.run(factor_names=factor_names)

    if results_df.empty:
        _log_empty_results_error(engine, factor_names, is_quick, config)
        return 1

    # 如果是 top_n 模式，截取前 N 个
    top_n = config.evaluation.top_n
    if top_n and len(results_df) > top_n:
        results_df = results_df.head(top_n)
        logger.info("Top %d factors selected", top_n)

    runtime = time.time() - t_start

    # 4. 生成报告
    reporter = ReportGenerator(
        output_dir=config.output.directory,
        filename_prefix=config.output.filename_prefix,
    )

    metadata = {
        "n_factors": len(results_df),
        "n_requested": len(factor_names),
        "runtime": runtime,
        "n_workers": n_workers,
        "quick_mode": is_quick,
    }

    outputs = []
    formats = config.output.formats
    if "all" in formats:
        formats = ["csv", "json", "html"]

    if "csv" in formats:
        path = reporter.to_csv(results_df)
        outputs.append(path)
        logger.info("CSV saved to %s", path)

    if "json" in formats:
        path = reporter.to_json(results_df, metadata=metadata)
        outputs.append(path)
        logger.info("JSON saved to %s", path)

    if "html" in formats:
        path = reporter.to_html(results_df, metadata=metadata)
        outputs.append(path)
        logger.info("HTML saved to %s", path)

    # 5. 终端摘要
    reporter.print_summary(results_df, runtime)

    print("\nOutputs:")
    for p in outputs:
        print(f"  {p}")

    return 0
