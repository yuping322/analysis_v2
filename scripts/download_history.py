"""批量下载历史数据脚本

下载最近3天的交易日数据，使用 run_range 批量处理，共享进程内缓存。

Usage:
    python download_history.py [--days 3] [--force]
"""

import argparse
import atexit
import logging
import multiprocessing
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

from dotenv import load_dotenv

# 加载项目根目录的 .env 文件
project_root = Path(__file__).parent.parent
load_dotenv(project_root / ".env")

from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.daily_job.runner import run_range
from analysis_v2.daily_job.config import DEFAULT_SYMBOLS
from analysis_v2.data import get_trading_calendar

logger = logging.getLogger(__name__)


def _cleanup_qlib_processes():
    """Force terminate any remaining qlib child processes"""
    for child in multiprocessing.active_children():
        try:
            child.terminate()
            child.join(timeout=2)
            if child.is_alive():
                child.kill()
        except Exception:
            pass


atexit.register(_cleanup_qlib_processes)


def main():
    parser = argparse.ArgumentParser(description="批量下载最近历史数据")
    parser.add_argument("--days", type=int, default=3, help="下载最近几天的数据，默认3")
    parser.add_argument("--force", action="store_true", help="强制刷新（忽略缓存）")
    parser.add_argument("--symbols", nargs="*", help="股票代码列表，默认使用配置文件中的")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    end_date = datetime.now()
    start_date = end_date - timedelta(days=args.days)

    start_str = start_date.strftime("%Y-%m-%d")
    end_str = end_date.strftime("%Y-%m-%d")

    logger.info("=" * 60)
    logger.info("开始批量下载历史数据")
    logger.info("日期范围: %s ~ %s", start_str, end_str)
    logger.info("=" * 60)

    calendar = get_trading_calendar(start_date=start_str, end_date=end_str)
    trading_dates = sorted([d.strftime("%Y-%m-%d") for d in calendar])
    logger.info("共找到 %d 个交易日", len(trading_dates))

    if not trading_dates:
        logger.warning("没有找到交易日，退出")
        return 0

    symbols = args.symbols or DEFAULT_SYMBOLS
    logger.info("股票列表: %s", symbols)

    result = run_range(
        start_date=trading_dates[0],
        end_date=trading_dates[-1],
        symbols=symbols,
        force_refresh=args.force,
    )

    logger.info("\n" + "=" * 60)
    logger.info("下载完成!")
    logger.info("状态: %s, 成功: %d, 跳过: %d, 失败: %d, 耗时: %.1fs",
                result.get("status"),
                result.get("success", 0),
                result.get("skipped", 0),
                result.get("errors", 0),
                result.get("elapsed", 0))
    logger.info("=" * 60)

    return 0 if result.get("errors", 0) == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
