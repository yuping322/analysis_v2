#!/usr/bin/env python3
"""
补全 2025年12月因子数据
用法: python scripts/data/backfill_dec_factors.py [--start 2025-12-02 --end 2025-12-30]
"""

import warnings
warnings.filterwarnings("ignore")

import sys
import os
import time
import logging
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from analysis_v2.factor_compute.backfill import run_sequential_backfill

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("logs/backfill_dec_factors.log"),
    ],
)
logger = logging.getLogger(__name__)


def main():
    import argparse
    parser = argparse.ArgumentParser(description="补全2025年12月因子数据")
    parser.add_argument("--start", default="2025-12-02", help="开始日期")
    parser.add_argument("--end", default="2025-12-30", help="结束日期")
    args = parser.parse_args()

    logger.info(f"开始补全因子数据: {args.start} ~ {args.end}")
    logger.info("使用腾讯API获取的原始数据...")

    start_time = time.time()

    result = run_sequential_backfill(
        dates=[args.start, args.end],  # 会自动计算范围内的所有日期
        end_date="2025-12-31",
        preload_session=True,
        retries=1
    )

    elapsed = time.time() - start_time

    logger.info(f"完成!")
    logger.info(f"处理: {result.get('processed', 0)}")
    logger.info(f"跳过: {result.get('skipped', 0)}")
    logger.info(f"失败: {result.get('failed', 0)}")
    logger.info(f"耗时: {elapsed/60:.1f} 分钟")


if __name__ == "__main__":
    main()