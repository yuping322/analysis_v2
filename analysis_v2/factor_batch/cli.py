"""CLI 适配器 — factor-batch 子命令

提供 `register(subparsers)` 函数供主 CLI 集成。
"""

from __future__ import annotations

import argparse
import logging

from .pipeline import run
from .types import BatchConfig

logger = logging.getLogger(__name__)


def register(subparsers) -> None:
    """注册 factor-batch 子命令到主 CLI。"""
    parser = subparsers.add_parser(
        "factor-batch",
        help="因子离线批量计算（新引擎）",
    )
    parser.set_defaults(func=_run_cli)

    parser.add_argument("--symbols", nargs="+", default=None,
                        help="股票池（默认读 all_symbols.txt）")
    parser.add_argument("--start-date", required=True,
                        help="起始日期 YYYY-MM-DD")
    parser.add_argument("--end-date", required=True,
                        help="结束日期 YYYY-MM-DD")
    parser.add_argument("--factors", nargs="+", default=None,
                        help="因子列表，未指定则全量")
    parser.add_argument("--categories", nargs="+", default=None,
                        help="按 category 过滤")
    parser.add_argument("--adjust", default="qfq",
                        help="复权类型 (qfq/hfq/none)")
    parser.add_argument("--lookback-days", type=int, default=365,
                        help="回溯天数")
    parser.add_argument("--workers", type=int, default=4,
                        help="路径 B 并发度")
    parser.add_argument("--force", action="store_true",
                        help="覆盖已有文件")
    parser.add_argument("--isolate", action="store_true",
                        help="子进程隔离模式")
    parser.add_argument("--background", action="store_true",
                        help="后台运行")


def _run_cli(args: argparse.Namespace) -> None:
    """CLI 入口。"""
    symbols = args.symbols or _load_default_symbols()

    config = BatchConfig(
        symbols=symbols,
        start_date=args.start_date,
        end_date=args.end_date,
        factors=args.factors,
        categories=args.categories,
        adjust=args.adjust,
        lookback_days=args.lookback_days,
        workers=args.workers,
        force=args.force,
        isolate=args.isolate,
        background=args.background,
    )

    result = run(config)
    _print_result(result)


def _load_default_symbols() -> list[str]:
    """从 all_symbols.txt 加载默认股票池。"""
    from ..core.config import ALL_SYMBOLS_FILE

    try:
        with open(ALL_SYMBOLS_FILE) as f:
            return [line.strip() for line in f if line.strip()]
    except Exception:
        return ["000001.SZ", "002415.SZ", "002594.SZ"]


def _print_result(result) -> None:
    """打印 BatchResult 摘要。"""
    print(f"Status: {result.status}")
    print(f"Dates: {result.dates_processed}/{result.dates_total} "
          f"(skipped={result.dates_skipped}, failed={result.dates_failed})")
    print(f"Factors: {result.factors_total} "
          f"(batch={result.factors_batch}, individual={result.factors_individual})")
    print(f"Rows written: {result.rows_written}")
    print(f"Elapsed: {result.elapsed_seconds:.1f}s")
    if result.errors:
        print(f"Errors ({len(result.errors)}):")
        for err in result.errors[:5]:
            print(f"  - {err}")
