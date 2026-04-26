"""批量下载历史数据脚本

下载最近5个月的交易日数据，每天下载一次，每次下载后 sleep 10 分钟。

Usage:
    python download_history.py [--months 5] [--sleep-minutes 10] [--force]
"""

import argparse
import logging
import sys
import time
from datetime import datetime, timedelta

import pandas as pd

from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.data.akshare_adapter import AKShareDataSource
from analysis_v2.daily_job.runner import run_daily
from analysis_v2.daily_job.config import DEFAULT_SYMBOLS

logger = logging.getLogger(__name__)


def get_trading_dates(start_date: str, end_date: str) -> list:
    """获取指定日期范围内的交易日列表"""
    DataSourceContext.set_data_source(AKShareDataSource())
    from analysis_v2.data import get_trading_calendar
    calendar = get_trading_calendar(start_date=start_date, end_date=end_date)
    return sorted([d.strftime("%Y-%m-%d") for d in calendar])


def main():
    parser = argparse.ArgumentParser(description="批量下载历史数据")
    parser.add_argument("--months", type=int, default=5, help="下载最近几个月的数据，默认5")
    parser.add_argument("--sleep-minutes", type=int, default=10, help="每次下载后休眠分钟数，默认10")
    parser.add_argument("--force", action="store_true", help="强制刷新（忽略缓存）")
    parser.add_argument("--symbols", nargs="*", help="股票代码列表，默认使用配置文件中的")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    # 计算日期范围
    end_date = datetime.now()
    start_date = end_date - timedelta(days=args.months * 30)

    start_str = start_date.strftime("%Y-%m-%d")
    end_str = end_date.strftime("%Y-%m-%d")

    logger.info("=" * 60)
    logger.info("开始批量下载历史数据")
    logger.info("日期范围: %s ~ %s", start_str, end_str)
    logger.info("休眠时间: %d 分钟/次", args.sleep_minutes)
    logger.info("=" * 60)

    # 获取交易日列表
    trading_dates = get_trading_dates(start_str, end_str)
    logger.info("共找到 %d 个交易日", len(trading_dates))

    symbols = args.symbols or DEFAULT_SYMBOLS
    logger.info("股票列表: %s", symbols)

    success_count = 0
    fail_count = 0
    skip_count = 0

    for i, date in enumerate(trading_dates, 1):
        logger.info("\n[%d/%d] 下载 %s 的数据...", i, len(trading_dates), date)

        try:
            result = run_daily(date=date, symbols=symbols, force_refresh=args.force)

            status = result.get("status")
            if status == "success":
                logger.info("  下载成功: %s", date)
                success_count += 1
            elif status == "already_exists":
                logger.info("  已存在，跳过: %s", date)
                skip_count += 1
            else:
                logger.warning("  下载失败: %s, 原因: %s", date, result.get("reason", "unknown"))
                fail_count += 1
        except Exception as e:
            logger.error("  下载异常: %s, 错误: %s", date, str(e))
            fail_count += 1

        # 如果不是最后一个交易日，则休眠
        if i < len(trading_dates):
            sleep_seconds = args.sleep_minutes * 60
            logger.info("  休眠 %d 分钟...", args.sleep_minutes)
            time.sleep(sleep_seconds)

    # 打印统计信息
    logger.info("\n" + "=" * 60)
    logger.info("下载完成!")
    logger.info("成功: %d, 跳过: %d, 失败: %d", success_count, skip_count, fail_count)
    logger.info("=" * 60)

    return 0 if fail_count == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
