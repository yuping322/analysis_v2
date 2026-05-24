"""CLI 适配器 — factor-batch 子命令

提供 `register(subparsers)` 函数供主 CLI 集成。

完整流程:
  1. 确保市场数据 (OHLCV) 缓存存在，不存在则自动下载
  2. 调用 pipeline.run() 计算因子 (Phase 0-5)
  3. 自动回填慢变因子 (Phase 6)
"""

from __future__ import annotations

import argparse
import logging
import os
import time
from datetime import datetime

from analysis_v2.core.logging_config import setup_logging
from analysis_v2.core.run_context import get_run_context, has_run_context

from .pipeline import run
from .types import BatchConfig

logger = logging.getLogger(__name__)


LOG_DIR = "logs/factor_batch"


def main() -> None:
    """独立入口 — python -m analysis_v2.factor_batch。"""
    parser = argparse.ArgumentParser(description="因子离线批量计算（新引擎）")
    parser.add_argument(
        "--start-date", default=None, help="起始日期 YYYY-MM-DD（默认今天）"
    )
    parser.add_argument(
        "--end-date", default=None, help="结束日期 YYYY-MM-DD（默认今天）"
    )
    parser.add_argument(
        "--categories",
        nargs="+",
        default=None,
        help="按 category 过滤（其他参数在 factor_batch/config.py 中配置）",
    )
    parser.add_argument(
        "--pool",
        default=None,
        help="命名池 HS300/ZZ500/ZZ800/CYBZ/ZXBZ/A/AA/SMALL/SMALL_25",
    )
    parser.add_argument("--symbols", type=str, default=None, help="股票代码，逗号分隔")
    parser.add_argument("--output-dir", type=str, default=None, help="因子输出目录")
    parser.add_argument(
        "--chunk-days",
        type=int,
        default=None,
        help="Phase1 OHLCV 分块窗口（交易日），调小降内存（默认 100）",
    )
    parser.add_argument(
        "--lookback-days",
        type=int,
        default=None,
        help="回溯交易日数，调小降内存（默认 250）",
    )

    parser.add_argument(
        "--skip-batch",
        action="store_true",
        help="跳过 PanelContext 向量化，逐 symbol 调用 compute()（慢但内存低、易调试）",
    )
    parser.add_argument(
        "--duckdb-memory",
        type=str,
        default=None,
        help="DuckDB 内存上限，如 1GB / 512MB（默认 4GB）",
    )
    args = parser.parse_args()
    _run_cli(args)


def register(subparsers) -> None:
    """注册 factor-batch 子命令到主 CLI。"""
    parser = subparsers.add_parser(
        "factor-batch",
        help="因子离线批量计算（新引擎）",
    )
    parser.set_defaults(handler=_run_cli)

    parser.add_argument(
        "--start-date", default=None, help="起始日期 YYYY-MM-DD（默认今天）"
    )
    parser.add_argument(
        "--end-date", default=None, help="结束日期 YYYY-MM-DD（默认今天）"
    )
    parser.add_argument(
        "--categories",
        nargs="+",
        default=None,
        help="按 category 过滤（其他参数在 factor_batch/config.py 中配置）",
    )
    parser.add_argument(
        "--pool",
        default=None,
        help="命名池 HS300/ZZ500/ZZ800/CYBZ/ZXBZ/A/AA/SMALL/SMALL_25",
    )
    parser.add_argument("--symbols", type=str, default=None, help="股票代码，逗号分隔")
    parser.add_argument("--output-dir", type=str, default=None, help="因子输出目录")
    parser.add_argument(
        "--chunk-days",
        type=int,
        default=None,
        help="Phase1 OHLCV 分块窗口（交易日），调小降内存（默认 100）",
    )
    parser.add_argument(
        "--lookback-days",
        type=int,
        default=None,
        help="回溯交易日数，调小降内存（默认 250）",
    )

    parser.add_argument(
        "--skip-batch",
        action="store_true",
        help="跳过 PanelContext 向量化，逐 symbol 调用 compute()（慢但内存低、易调试）",
    )
    parser.add_argument(
        "--duckdb-memory",
        type=str,
        default=None,
        help="DuckDB 内存上限，如 1GB / 512MB（默认 4GB）",
    )


def _expand_categories(categories: list[str] | None) -> list[str] | None:
    """展开逗号分隔的分类为列表，支持空格和逗号两种分隔方式。"""
    if not categories:
        return categories
    expanded: list[str] = []
    for c in categories:
        expanded.extend(c.strip().split(","))
    return [c.strip() for c in expanded if c.strip()]


def _run_cli(args: argparse.Namespace) -> None:
    """CLI 入口。"""
    t_wall_start = time.time()
    cli_timings: dict[str, float] = {}

    today = datetime.now().strftime("%Y-%m-%d")
    end_date = args.end_date or today
    start_date = args.start_date or today

    # ── DuckDB 内存限制 ──
    # 必须在 get_shared_connection() 首次调用前设置，否则连接已用默认值创建
    if args.duckdb_memory:
        os.environ["ANALYSIS_DUCKDB_MEMORY"] = args.duckdb_memory
        from . import duckdb_parquet as _dp  # noqa: PLC0415

        _dp._SHARED_MEMORY = args.duckdb_memory

    # ── 日志设置 ──
    task_name = _generate_task_name(args)
    if has_run_context():
        # Called from main CLI — logging already set up via RunContext
        ctx = get_run_context()
        logger.info("Task: %s | run_id: %s", task_name, ctx.run_id)
    else:
        # Standalone invocation — set up own log file
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_filename = f"{task_name}_{timestamp}.log"
        setup_logging(log_dir=LOG_DIR, single_file=log_filename)
        logger.info("Task: %s | Log: %s", task_name, log_filename)

    # ── 解析 symbols ──
    t = time.time()
    symbols = _resolve_symbols(args, end_date)
    cli_timings["cli/resolve_symbols"] = time.time() - t

    # ── Step 1: 确保市场数据缓存存在 ──
    t = time.time()
    _ensure_market_data(start_date, end_date, symbols)
    cli_timings["cli/ensure_market_data"] = time.time() - t

    # ── 构建 BatchConfig ──
    categories = _expand_categories(args.categories)

    config_kwargs: dict = {
        "symbols": symbols,
        "start_date": start_date,
        "end_date": end_date,
        "categories": categories,
        "output_dir": args.output_dir,
    }
    if args.chunk_days is not None:
        config_kwargs["chunk_days"] = args.chunk_days
    if args.lookback_days is not None:
        config_kwargs["lookback_days"] = args.lookback_days
    if args.skip_batch:
        config_kwargs["skip_batch"] = True
    config = BatchConfig(**config_kwargs)

    from ..data.abstract_data_source import DataSourceContext
    from ..data.session_cache import SessionDataSource
    from ..data.storage import StorageDataSource

    t = time.time()
    base_ds = StorageDataSource()
    session_ds = SessionDataSource(base_ds, config.symbols, config.end_date)
    DataSourceContext.set_data_source(session_ds)
    cli_timings["cli/setup_datasource"] = time.time() - t

    result = run(config)

    # Merge CLI timings into result for unified phase_timings
    result.phase_timings.update(cli_timings)

    t_print_start = time.time()
    _print_result(result)
    cli_timings["cli/print_result"] = time.time() - t_print_start

    # ── Wall-clock summary ──
    total_wall = time.time() - t_wall_start
    cli_setup_total = sum(cli_timings.values())
    pipeline_elapsed = result.elapsed_seconds
    unaccounted = total_wall - cli_setup_total - pipeline_elapsed
    logger.info("═══ Wall Clock ═══")
    logger.info("  %-30s %6.1fs", "CLI setup", cli_setup_total)
    for k, v in cli_timings.items():
        label = k.replace("cli/", "    └─ ")
        logger.info("  %-30s %6.1fs", label, v)
    logger.info("  %-30s %6.1fs", "Pipeline", pipeline_elapsed)
    if abs(unaccounted) > 0.05:
        logger.info("  %-30s %6.1fs", "Unaccounted", unaccounted)
    logger.info("  %s", "─" * 30)
    logger.info("  %-30s %6.1fs", "TOTAL", total_wall)


def _resolve_symbols(args: argparse.Namespace, date: str) -> list[str]:
    """解析股票池。

    优先级: --symbols > --pool > config.DEFAULT_SYMBOLS > all_symbols.txt
    """
    if args.symbols:
        return [s.strip() for s in args.symbols.split(",") if s.strip()]

    if args.pool:
        from ..core.symbols import get_stock_pool

        return get_stock_pool(args.pool, date=date)

    from .config import DEFAULT_SYMBOLS

    if DEFAULT_SYMBOLS is not None:
        return list(DEFAULT_SYMBOLS)
    return _load_default_symbols()


def _load_default_symbols() -> list[str]:
    """从 all_symbols.txt 加载默认股票池。"""
    from ..core.config import ALL_SYMBOLS_FILE

    try:
        with open(ALL_SYMBOLS_FILE) as f:
            return [line.strip() for line in f if line.strip()]
    except Exception:
        return ["000001.SZ", "002415.SZ", "002594.SZ"]


def _ensure_market_data(start_date: str, end_date: str, symbols: list[str]) -> None:
    """确保 OHLCV 原始行情数据存在，不存在则自动下载。

    通过快速扫描 parquet 分区检测数据是否存在。
    缺失时调用 DataFetcher 补拉 stock_daily 表。
    """
    import glob
    import os

    from ..core.config import CACHE_DIR

    data_path = os.path.join(CACHE_DIR, "market_data", "daily", "stock_daily")
    parquet_files = glob.glob(
        os.path.join(data_path, "**/data.parquet"), recursive=True
    )
    if parquet_files:
        logger.debug("Market data cache found: %d parquet files", len(parquet_files))
        return

    logger.info("Market data cache empty, auto-downloading stock_daily...")
    try:
        from ..data_download.fetcher import DataFetcher

        fetcher = DataFetcher()
        fetcher.fetch(
            symbols=symbols,
            start_date=start_date,
            end_date=end_date,
            tables=["stock_daily"],
            force=False,
        )
        logger.info("Market data download complete")
    except ImportError:
        logger.warning(
            "data_download module not available, "
            "skipping auto-download. Run 'analysis-v2 data sync' manually."
        )
    except Exception as e:
        logger.warning("Auto-download failed: %s", e)


def _generate_task_name(args: argparse.Namespace) -> str:
    """根据 CLI 参数生成任务名（用于日志文件名）。

    命名规则:
        - pool → 追加（如 HS300）
        - 基础名 → factor_batch
    """
    parts: list[str] = ["factor_batch"]

    if args.pool:
        parts.append(args.pool)

    return "_".join(parts)


def _print_result(result) -> None:
    """打印 BatchResult 摘要。"""
    logger.info("Status: %s", result.status)
    logger.info(
        "Dates: %s/%s (skipped=%s, failed=%s)",
        result.dates_processed,
        result.dates_total,
        result.dates_skipped,
        result.dates_failed,
    )
    logger.info(
        "Factors: %s (batch=%s, individual=%s)",
        result.factors_total,
        result.factors_batch,
        result.factors_individual,
    )
    logger.info("Rows written: %s", result.rows_written)
    logger.info("Elapsed: %.1fs", result.elapsed_seconds)
    if result.errors:
        logger.info("Errors (%s):", len(result.errors))
        for err in result.errors[:5]:
            logger.info("  - %s", err)

    # Phase timings
    if result.phase_timings:
        TOP_LEVEL_STAGES = [
            "stage1_prepare",
            "stage2_file_groups",
            "stage2_raw",
            "stage2_cross_sectional",
            "stage2_postprocess",
            "stage3_write",
        ]

        children: dict[str, dict[str, float]] = {}
        for k, v in result.phase_timings.items():
            if "/" in k:
                parent, child = k.split("/", 1)
                children.setdefault(parent, {})[child] = v

        logger.info("Phase timings:")
        for stage in TOP_LEVEL_STAGES:
            total = result.phase_timings.get(stage)
            if total is None:
                continue
            logger.info("  %-35s %6.1fs", stage, total)
            for child, elapsed in sorted(children.get(stage, {}).items()):
                logger.info("    \u2514\u2500 %-31s %6.1fs", child, elapsed)

        total_phases = sum(result.phase_timings.get(s, 0.0) for s in TOP_LEVEL_STAGES)
        logger.info("  %s", "─" * 35)
        logger.info("  %-35s %6.1fs", "TOTAL", total_phases)

        # I/O vs Compute breakdown
        read_ops = {
            "detect_corruption",
            "resolve_dates",
            "init_session",
            "read",
            "nan_detect",
        }
        write_ops = {"write"}
        compute_ops = {
            "validate_config",
            "classify_factors",
            "compute",
            "fillna",
            "format",
            "merge",
            "transform",
            "normalize",
        }

        read_io = sum(
            v
            for k, v in result.phase_timings.items()
            if "/" in k and k.split("/", 1)[1] in read_ops
        )
        write_io = sum(
            v
            for k, v in result.phase_timings.items()
            if "/" in k and k.split("/", 1)[1] in write_ops
        )
        compute = sum(
            v
            for k, v in result.phase_timings.items()
            if "/" in k and k.split("/", 1)[1] in compute_ops
        )
        other = total_phases - read_io - write_io - compute

        logger.info("  %s", "─" * 35)
        logger.info("  %-35s ~%6.1fs", "Read I/O", read_io)
        logger.info("  %-35s ~%6.1fs", "Write I/O", write_io)
        logger.info("  %-35s ~%6.1fs", "Compute", compute)
        if other > 0.1:
            logger.info("  %-35s ~%6.1fs", "Other", other)

    # Phase 2 category timings
    if result.category_results:
        sorted_cats = sorted(
            result.category_results, key=lambda x: -x.get("elapsed", 0)
        )
        logger.info("Phase 2 category timings:")
        for cr in sorted_cats:
            ok = cr.get("ok", 0)
            dates_n = cr.get("dates", 0)
            fail = cr.get("fail", 0)
            elapsed = cr.get("elapsed", 0)
            category = cr.get("category", "?")
            logger.info("  %-20s %6.1fs (ok=%s/%s, fail=%s)", category, elapsed, ok, dates_n, fail)
