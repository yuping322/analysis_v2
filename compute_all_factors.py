#!/usr/bin/env python3
"""遍历所有因子类别，依次调用 factor-batch 计算全部因子。

用法:
    # 预览（仅打印类别，不执行）
    python compute_all_factors.py --start-date 2020-02-08 --end-date 2020-02-08 --dry-run

    # 计算全部 28 个类别（包括排除的 9 个）
    python compute_all_factors.py --start-date 2020-02-08 --end-date 2020-02-08 --all

    # 默认只计算非排除的 19 个类别
    python compute_all_factors.py --start-date 2020-02-08 --end-date 2020-02-08
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
import time
from datetime import datetime

from analysis_v2.factor_batch.config import DEFAULT_EXCLUDE_CATEGORIES
from analysis_v2.factors import FactorRegistry

LOG_DIR = "logs"
logger = logging.getLogger(__name__)


def setup_logging() -> str:
    """配置日志：同时输出到终端和日志文件。"""
    import os

    os.makedirs(LOG_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(LOG_DIR, f"compute_all_factors_{timestamp}.log")

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    handler_file = logging.FileHandler(log_file)
    handler_file.setFormatter(fmt)

    handler_console = logging.StreamHandler(sys.stdout)
    handler_console.setFormatter(fmt)

    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.addHandler(handler_file)
    root.addHandler(handler_console)

    return log_file


def get_categories(include_all: bool) -> list[str]:
    """获取要计算的因子类别。"""
    all_cats = FactorRegistry.list_categories()
    if include_all:
        return all_cats
    excluded = set(DEFAULT_EXCLUDE_CATEGORIES)
    return sorted([c for c in all_cats if c not in excluded])


def _stream_output(stream, log_fn, category: str) -> list[str]:
    """逐行读取流并实时输出，返回所有行。"""
    lines: list[str] = []
    for line in iter(stream.readline, ""):
        line = line.rstrip("\n")
        if line:
            log_fn("[%s] %s", category, line)
            lines.append(line)
    return lines


def run_category(
    category: str,
    start_date: str,
    end_date: str,
) -> dict:
    """执行单个类别的 factor-batch 计算，实时输出日志。"""
    import threading

    logger.info("=" * 60)
    logger.info("开始计算类别: %s", category)
    logger.info("=" * 60)

    start_time = time.time()
    cmd = [
        "analysis-v2",
        "factor-batch",
        "--start-date", start_date,
        "--end-date", end_date,
        "--categories", category,
    ]

    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )

    # 用线程并发读取 stdout/stderr，避免 pipe buffer 死锁
    stdout_lines: list[str] = []
    stderr_lines: list[str] = []
    t_out = threading.Thread(
        target=lambda: stdout_lines.extend(_stream_output(proc.stdout, logger.info, category)),
    )
    t_err = threading.Thread(
        target=lambda: stderr_lines.extend(_stream_output(proc.stderr, logger.error, category)),
    )
    t_out.start()
    t_err.start()
    t_out.join()
    t_err.join()

    proc.wait()
    elapsed = time.time() - start_time

    success = proc.returncode == 0
    if success:
        logger.info("[%s] 完成 (%.1fs)", category, elapsed)
    else:
        logger.error("[%s] 失败 (rc=%d)", category, proc.returncode)

    return {
        "category": category,
        "success": success,
        "elapsed": elapsed,
        "returncode": proc.returncode,
    }


def print_summary(results: list[dict]) -> None:
    """打印执行汇总。"""
    success_count = sum(1 for r in results if r["success"])
    total = len(results)

    logger.info("=" * 60)
    logger.info("执行汇总")
    logger.info("=" * 60)
    logger.info("总计: %d  成功: %d  失败: %d", total, success_count, total - success_count)

    for r in results:
        status = "✓" if r["success"] else "✗"
        logger.info("  %s %-20s  %.1fs", status, r["category"], r["elapsed"])

    if any(not r["success"] for r in results):
        failed = [r["category"] for r in results if not r["success"]]
        logger.warning("失败的类别: %s", ", ".join(failed))
        sys.exit(1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="遍历所有因子类别，依次调用 factor-batch 计算",
    )
    parser.add_argument(
        "--start-date",
        default="2020-02-08",
        help="起始日期 YYYY-MM-DD（默认: 2020-02-08）",
    )
    parser.add_argument(
        "--end-date",
        default="2020-02-08",
        help="结束日期 YYYY-MM-DD（默认: 2020-02-08）",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="计算全部类别（包括默认排除的 intraday/ai_gen 等 9 个）",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="仅打印将计算的类别，不实际执行",
    )
    parser.add_argument(
        "--parallel",
        type=int,
        default=1,
        help="并行执行数（默认: 1，串行）",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    log_file = setup_logging()

    categories = get_categories(include_all=args.all)

    logger.info("日期范围: %s → %s", args.start_date, args.end_date)
    logger.info("计算类别 (%d 个):", len(categories))
    for cat in categories:
        logger.info("  - %s", cat)

    if args.dry_run:
        excluded = set(DEFAULT_EXCLUDE_CATEGORIES)
        excluded_in_list = [c for c in FactorRegistry.list_categories() if c in excluded]
        if excluded_in_list:
            logger.info(
                "（9 个类别默认排除: %s，传递 --all 可包含）",
                ", ".join(excluded_in_list),
            )
        logger.info("日志: %s", log_file)
        logger.info("预览模式，未执行任何计算。")
        return

    if args.parallel > 1:
        from concurrent.futures import ThreadPoolExecutor, as_completed

        logger.info("并行执行: %d 个 worker", args.parallel)
        results = []
        with ThreadPoolExecutor(max_workers=args.parallel) as executor:
            futures = {
                executor.submit(run_category, cat, args.start_date, args.end_date): cat
                for cat in categories
            }
            for future in as_completed(futures):
                results.append(future.result())
        results.sort(key=lambda r: categories.index(r["category"]))
    else:
        results = []
        for cat in categories:
            results.append(run_category(cat, args.start_date, args.end_date))

    print_summary(results)


if __name__ == "__main__":
    main()
