#!/usr/bin/env python3
"""
补全 2025年12月缺失的因子数据
使用 backfill 预计算功能，只计算技术因子（排除需要外部数据的财务/估值因子）

用法:
    python scripts/data/backfill_dec_factors_simple.py

原理:
    1. 使用 _precompute_batch_columns 预计算所有技术因子
    2. 逐日写入因子数据
    3. 跳过需要外部数据（财务、估值）的因子
"""

import warnings
warnings.filterwarnings("ignore")

import sys
import os
import time
import logging
from datetime import datetime, timedelta

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import pandas as pd
import pyarrow.parquet as pq

from analysis_v2.factor_compute.backfill import _precompute_batch_columns, backfill_date
from analysis_v2.core.cache.store import FactorStore
from analysis_v2.core.config import FACTOR_CACHE_DIR, CACHE_DIR

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("logs/backfill_dec_factors_simple.log"),
    ],
)
logger = logging.getLogger(__name__)


def main():
    # 要计算的日期
    dates = []
    start = datetime(2025, 12, 2)
    end = datetime(2025, 12, 30)
    current = start
    while current <= end:
        if current.weekday() < 5:
            dates.append(current.strftime("%Y-%m-%d"))
        current += timedelta(days=1)

    logger.info(f"日期范围: {dates[0]} ~ {dates[-1]} ({len(dates)} 个交易日)")

    # 检查哪些日期需要计算
    dates_to_compute = []
    for d in dates:
        year_dir = FACTOR_CACHE_DIR / d[:4] / d
        pf_path = year_dir / "factors.parquet"
        if pf_path.exists():
            try:
                pf = pq.ParquetFile(str(pf_path))
                cols = len(pf.read().columns)
                if cols > 1000:
                    logger.info(f"{d}: 已存在 ({cols} 列), 跳过")
                    continue
            except:
                pass
        dates_to_compute.append(d)

    logger.info(f"实际需要计算: {len(dates_to_compute)} 个日期")

    if not dates_to_compute:
        logger.info("无需计算")
        return

    # 预计算所有batch列（只计算一次，覆盖所有日期）
    logger.info("=" * 50)
    logger.info("开始预计算技术因子...")
    t0 = time.time()
    daily, C = _precompute_batch_columns(dates_to_compute)
    logger.info(f"预计算完成: {len(daily)} 行, {len(C)} 列, 耗时 {time.time()-t0:.1f}s")

    # 存储
    store = FactorStore(FACTOR_CACHE_DIR)

    # 逐日写入
    logger.info("=" * 50)
    logger.info("开始写入因子数据...")
    success = 0
    failed = 0

    for date_str in dates_to_compute:
        t0 = time.time()
        try:
            result = backfill_date(date_str, daily, C, FACTOR_CACHE_DIR)
            elapsed = time.time() - t0
            if result["status"] == "ok":
                logger.info(f"{date_str}: ✅ {result['rows']}行 {result['cols']}列 ({elapsed:.1f}s)")
                success += 1
            else:
                logger.warning(f"{date_str}: ⚠️ {result.get('reason', 'unknown')}")
                failed += 1
        except Exception as e:
            logger.error(f"{date_str}: ❌ {e}")
            failed += 1

    logger.info("=" * 50)
    logger.info(f"完成! 成功: {success}, 失败: {failed}")


if __name__ == "__main__":
    main()