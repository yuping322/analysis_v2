#!/usr/bin/env python3
"""
计算 2025年12月缺失的因子数据
只计算缺失的日期和 913 只商业股票
用法: python scripts/data/compute_dec_factors.py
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
from tqdm import tqdm

from analysis_v2.core.cache.store import FactorStore
from analysis_v2.core.config import FACTOR_CACHE_DIR

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("logs/compute_dec_factors.log"),
    ],
)
logger = logging.getLogger(__name__)


def main():
    # 获取商业股票列表
    from analysis_v2.factor_compute.runner import get_commercial_symbols
    symbols = get_commercial_symbols()
    logger.info(f"商业股票数: {len(symbols)}")

    # 需要计算的日期
    dates = []
    start = datetime(2025, 12, 2)
    end = datetime(2025, 12, 30)
    current = start
    while current <= end:
        if current.weekday() < 5:
            dates.append(current.strftime("%Y-%m-%d"))
        current += timedelta(days=1)

    logger.info(f"需要计算的日期: {len(dates)} 个")
    logger.info(f"日期范围: {dates[0]} ~ {dates[-1]}")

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

    # 导入因子计算模块
    from analysis_v2.factor_compute.computer import FactorComputer
    from analysis_v2.factor_compute.config import POSTPROCESS
    from analysis_v2.factors.base import FactorRegistry

    # 排除需要外部数据的因子
    excluded = ["intraday", "northbound", "champion", "ai_gen", "expression", "analyst", "events"]
    core_f = [
        f for f in FactorRegistry.list_factors()
        if FactorRegistry.get(f).category not in excluded
    ]
    logger.info(f"核心因子数: {len(core_f)}")

    store = FactorStore(FACTOR_CACHE_DIR)

    # 初始化计算机（只初始化一次）
    computer = FactorComputer(factor_names=core_f, postprocess=POSTPROCESS)

    success = 0
    failed = 0

    for date_str in tqdm(dates_to_compute, desc="计算因子"):
        t0 = time.time()
        try:
            result = computer.compute(date_str, symbols)
            if not result.df.empty:
                store.merge_and_write(
                    date_str,
                    result.df,
                    {"factor_count": len(result.df.columns) - 2}
                )
                elapsed = time.time() - t0
                logger.info(f"{date_str}: ✅ {len(result.df)}行 {len(result.df.columns)}列 ({elapsed:.1f}s)")
                success += 1
            else:
                logger.warning(f"{date_str}: 返回空数据")
                failed += 1
        except Exception as e:
            logger.error(f"{date_str}: ❌ {e}")
            failed += 1

    logger.info(f"\n完成! 成功: {success}, 失败: {failed}")


if __name__ == "__main__":
    main()