"""CLI 适配器 — factor-batch 子命令

提供 `register(subparsers)` 函数供主 CLI 集成。

完整流程:
   1. 确保市场数据 (OHLCV) 缓存存在，不存在则报错退出
  2. 调用 pipeline.run() 计算因子 (Phase 0-5)
  3. 自动回填慢变因子 (Phase 6)
"""

from __future__ import annotations

import argparse
import gc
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
        "--adjust",
        choices=("none", "qfq", "hfq"),
        default=None,
        help="行情复权类型；全市场批算默认使用 none，避免多复权分区混用",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="忽略已有分区，强制重算并覆盖目标日期的因子文件",
    )

    parser.add_argument(
        "--window-months",
        type=int,
        default=None,
        help="回填分窗月数（如 6=半年一段），每窗独立加载数据降低峰值内存",
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="文件组并行度，默认 max(4, cpu_count/2)，加大可提速",
    )
    parser.add_argument(
        "--skip-batch",
        action="store_true",
        help="跳过 PanelContext 向量化，逐 symbol 调用 compute()（慢但内存低、易调试）",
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
        "--adjust",
        choices=("none", "qfq", "hfq"),
        default=None,
        help="行情复权类型；全市场批算默认使用 none，避免多复权分区混用",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="忽略已有分区，强制重算并覆盖目标日期的因子文件",
    )

    parser.add_argument(
        "--window-months",
        type=int,
        default=None,
        help="回填分窗月数（如 6=半年一段），每窗独立加载数据降低峰值内存",
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="文件组并行度，默认 max(4, cpu_count/2)，加大可提速",
    )
    parser.add_argument(
        "--skip-batch",
        action="store_true",
        help="跳过 PanelContext 向量化，逐 symbol 调用 compute()（慢但内存低、易调试）",
    )


def _expand_categories(categories: list[str] | None) -> list[str] | None:
    """展开逗号分隔的分类为列表，支持空格和逗号两种分隔方式。"""
    if not categories:
        return categories
    expanded: list[str] = []
    for c in categories:
        expanded.extend(c.strip().split(","))
    return [c.strip() for c in expanded if c.strip()]


def _compute_date_windows(
    start_date: str, end_date: str, window_months: int | None
) -> list[tuple[str, str]]:
    """将日期范围按 window_months 分为多个窗口。

    每窗口独立预加载数据，降低峰值内存。
    window_months=None 或区间小于窗口时返回 [(start_date, end_date)]。
    """
    if window_months is None or window_months <= 0:
        return [(start_date, end_date)]

    import pandas as _pd

    start = _pd.Timestamp(start_date)
    end = _pd.Timestamp(end_date)

    # 计算区间总月数，如果小于 window_months 直接返回单窗口
    total_months = (end.year - start.year) * 12 + (end.month - start.month)
    if total_months <= window_months:
        return [(start_date, end_date)]

    windows: list[tuple[str, str]] = []
    current = start
    while current < end:
        window_end = (
            current + _pd.DateOffset(months=window_months) - _pd.Timedelta(days=1)
        )
        window_end = min(window_end, end)
        windows.append((current.strftime("%Y-%m-%d"), window_end.strftime("%Y-%m-%d")))
        current = window_end + _pd.Timedelta(days=1)

    logger.info(
        "Date range %s ~ %s split into %d windows (~%d months each)",
        start_date,
        end_date,
        len(windows),
        window_months,
    )
    return windows


def _run_cli(args: argparse.Namespace) -> int:
    """CLI 入口。"""
    t_wall_start = time.time()
    cli_timings: dict[str, float] = {}

    today = datetime.now().strftime("%Y-%m-%d")
    end_date = args.end_date or today
    start_date = args.start_date or today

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
    # 提前过滤无效 symbol：SessionDataSource 在 run() 里的 _validate_config
    # 之前构建，不过滤会把全部退市/无效 symbol 塞进 session 缓存（~2x 内存）
    from ._pipeline_helpers import filter_valid_symbols
    from .data import DEFAULT_DATA_DIR as _DEFAULT_DATA_DIR

    valid_symbols = filter_valid_symbols(symbols, str(_DEFAULT_DATA_DIR))
    if 0 < len(valid_symbols) < len(symbols):
        logger.info(
            "Pre-filtered %d invalid symbols before SessionDataSource: %d remain",
            len(symbols) - len(valid_symbols),
            len(valid_symbols),
        )
        symbols = valid_symbols
    cli_timings["cli/resolve_symbols"] = time.time() - t

    # ── Step 1: 确保市场数据缓存存在 ──
    from ..core.config import CACHE_DIR

    data_path = os.path.join(CACHE_DIR, "market_data", "daily", "stock_daily")
    if not os.path.isdir(data_path) or not os.listdir(data_path):
        logger.error(
            "Market data not found at %s. Run 'analysis-v2 data sync' first.",
            data_path,
        )
        raise SystemExit(1)

    # ── 分类 & 窗口 ──
    categories = _expand_categories(args.categories)
    windows = _compute_date_windows(
        start_date, end_date, getattr(args, "window_months", None)
    )

    all_results: list = []
    for win_idx, (ws, we) in enumerate(windows):
        is_multi = len(windows) > 1
        if is_multi:
            logger.info(
                "═══ Window %d/%d: %s ~ %s ═══", win_idx + 1, len(windows), ws, we
            )

        # ── 构建 BatchConfig（每窗口独立） ──
        config_kwargs: dict = {
            "symbols": symbols,
            "start_date": ws,
            "end_date": we,
            "categories": categories,
            "output_dir": args.output_dir,
            "adjust": args.adjust or "none",
            "force": bool(args.force),
        }
        if args.chunk_days is not None:
            config_kwargs["chunk_days"] = args.chunk_days
        if args.lookback_days is not None:
            config_kwargs["lookback_days"] = args.lookback_days
        if args.skip_batch:
            config_kwargs["skip_batch"] = True
        if args.workers is not None:
            config_kwargs["workers"] = args.workers
        config = BatchConfig(**config_kwargs)

        # ── 内存检查（在加载 SessionDataSource 之前，避免大象进屋后再查票） ──
        from ..factor_batch._phase_compute import (
            _check_memory_available as _check_pre_mem,
        )

        can_dispatch, avail_mb, mem_msg = _check_pre_mem()
        logger.info("Pre-load memory check: %s", mem_msg)
        if not can_dispatch:
            logger.warning(
                "Insufficient memory (%dMB available) for window %s~%s, skipping",
                int(avail_mb),
                ws,
                we,
            )
            all_results.append(None)
            continue

        # ── 数据源（每窗口独立 SessionDataSource，数据量被窗口范围限定） ──
        from ..data import build_production_view
        from ..data.context import DataSourceContext
        from ..data.session_cache import SessionDataSource

        t = time.time()
        base_ds = build_production_view()
        from datetime import datetime as _datetime
        from datetime import timedelta as _timedelta

        lookback_days_val = (
            args.lookback_days if args.lookback_days is not None else 120
        )
        lb_start = (
            _datetime.strptime(ws, "%Y-%m-%d") - _timedelta(days=lookback_days_val * 2)
        ).strftime("%Y-%m-%d")
        total_days = (
            _datetime.strptime(we, "%Y-%m-%d")
            - _datetime.strptime(lb_start, "%Y-%m-%d")
        ).days
        session_ds = SessionDataSource(
            base_ds,
            config.symbols,
            config.end_date,
            max_daily_count=total_days + 100,
            lookback_start=lb_start,
        )
        DataSourceContext.set_data_source(session_ds)
        cli_timings["cli/setup_datasource"] = time.time() - t

        # ── 运行流水线 ──
        result = run(config)
        result.phase_timings.update(cli_timings)

        # ── 清理窗口（close 释放全部内存 + 碎片还给 OS） ──
        session_ds.close()
        DataSourceContext.set_data_source(None)
        gc.collect()

        # ── 多窗口时每窗打印一次 ──
        if is_multi:
            _print_result(result)

        all_results.append(result)

    # ── 完成汇总 ──
    #
    # `r is not None` 只排除了"内存不足被跳过"的窗口。跑完但 `status == "error"`
    # 的窗口（例如日期全被交易日历滤空、行情缺口）原来也算进 n_ok，于是
    # **一个因子都没算出来照样 return 0**。
    #
    # 实测（2026-08-14）：trading_calendar 只有 2026 年，跑 2025 全年 →
    # 日志里明明白白 `ERROR 行情里有 261 个日期…但都不在交易日历里`，
    # 退出码却是 0，脚本/CI 完全看不出这次批算是空转。
    n_ok = sum(1 for r in all_results if r is not None and r.status != "error")
    n_err = sum(1 for r in all_results if r is not None and r.status == "error")
    n_skipped = sum(1 for r in all_results if r is None)
    n_total = len(all_results)
    logger.info("═══ All windows done: %d/%d completed ═══", n_ok, n_total)
    if n_ok == 0:
        logger.error(
            "没有任何窗口算出因子（%d 个内存不足跳过，%d 个执行出错）——"
            "上面的 ERROR 行是真实原因",
            n_skipped,
            n_err,
        )
        return 1

    # ── Wall-clock summary ──
    total_wall = time.time() - t_wall_start
    logger.info("═══ Wall Clock ═══")
    for i, r in enumerate(all_results):
        if r is not None:
            logger.info(
                "  Window %d: %s, %d dates, %.1fs",
                i + 1,
                r.status,
                r.dates_processed,
                r.elapsed_seconds,
            )
    logger.info("  %-30s %6.1fs", "TOTAL", total_wall)

    return 0


def _resolve_symbols(args: argparse.Namespace, date: str) -> list[str]:
    """解析股票池。

    优先级: --symbols > --pool > config.DEFAULT_SYMBOLS > all_symbols.txt
    """
    if args.symbols:
        return [s.strip() for s in args.symbols.split(",") if s.strip()]

    if args.pool:
        from ..data.stock_pools import get_stock_pool

        return get_stock_pool(args.pool, date=date)

    from .config import DEFAULT_SYMBOLS

    if DEFAULT_SYMBOLS is not None:
        return list(DEFAULT_SYMBOLS)
    return _load_default_symbols()


def _load_default_symbols() -> list[str]:
    """从 all_symbols.txt 加载默认股票池。"""
    from ..core.config import ALL_SYMBOLS_FILE
    from ..core.symbols import resolve_symbol_scope

    # 优先复用统一股票池解析器，从现有行情缓存读取 canonical symbols。
    try:
        symbols = resolve_symbol_scope("all")
        if symbols:
            return symbols
    except Exception as exc:
        logger.warning("Failed to resolve symbols from market data: %s", exc)

    try:
        with ALL_SYMBOLS_FILE.open() as file:
            symbols = [
                line.strip()
                for line in file
                if line.strip() and not line.startswith("#")
            ]
        if symbols:
            return symbols
    except OSError as exc:
        logger.warning("Failed to read %s: %s", ALL_SYMBOLS_FILE, exc)

    return ["000001.SZ", "002415.SZ", "002594.SZ"]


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
            logger.info(
                "  %-20s %6.1fs (ok=%s/%s, fail=%s)",
                category,
                elapsed,
                ok,
                dates_n,
                fail,
            )
