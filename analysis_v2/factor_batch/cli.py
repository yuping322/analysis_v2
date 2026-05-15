"""CLI 适配器 — factor-batch 子命令

提供 `register(subparsers)` 函数供主 CLI 集成。
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime

from analysis_v2.core.logging_config import setup_logging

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
    today = datetime.now().strftime("%Y-%m-%d")
    end_date = args.end_date or today

    # ── 自动生成任务名 + 日志文件 ──
    task_name = _generate_task_name(args)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_filename = f"{task_name}_{timestamp}.log"

    setup_logging(log_dir=LOG_DIR, single_file=log_filename)
    logger.info("Task: %s | Log: %s", task_name, log_filename)

    categories = _expand_categories(args.categories)

    config = BatchConfig(
        symbols=_resolve_symbols(args.pool, end_date),
        start_date=args.start_date or today,
        end_date=end_date,
        categories=categories,
    )

    from ..data.abstract_data_source import DataSourceContext
    from ..data.session_cache import SessionDataSource
    from ..data.storage import StorageDataSource

    base_ds = StorageDataSource()
    session_ds = SessionDataSource(base_ds, config.symbols, config.end_date)
    DataSourceContext.set_data_source(session_ds)

    result = run(config)
    _print_result(result)


def _resolve_symbols(pool: str | None, date: str) -> list[str]:
    """解析股票池。

    Priority: --pool 命名池 → config.py DEFAULT_SYMBOLS → all_symbols.txt
    """
    if pool:
        from ..core.symbols import get_stock_pool

        return get_stock_pool(pool, date=date)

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
    print(f"Status: {result.status}")
    print(
        f"Dates: {result.dates_processed}/{result.dates_total} "
        f"(skipped={result.dates_skipped}, failed={result.dates_failed})"
    )
    print(
        f"Factors: {result.factors_total} "
        f"(batch={result.factors_batch}, individual={result.factors_individual})"
    )
    print(f"Rows written: {result.rows_written}")
    print(f"Elapsed: {result.elapsed_seconds:.1f}s")
    if result.errors:
        print(f"Errors ({len(result.errors)}):")
        for err in result.errors[:5]:
            print(f"  - {err}")
