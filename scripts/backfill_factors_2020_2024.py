"""回填 2020-2024 年因子数据到临时目录"""
from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

from analysis_v2.core.config import CACHE_DIR
from analysis_v2.factor_compute.backfill import run_batch_backfill

# 临时输出目录
TEMP_FACTOR_DIR = CACHE_DIR / "temp" / "factors_2020_2024"

logger.info(f"因子输出目录: {TEMP_FACTOR_DIR}")
logger.info(f"市场数据目录: {CACHE_DIR / 'market_data'}")

# 检查市场数据
import duckdb

con = duckdb.connect()
try:
    path_glob = str(CACHE_DIR / "market_data" / "daily" / "stock_daily" / "**")
    result = con.execute(f"""
        SELECT
            substr(date::VARCHAR, 1, 4) as year,
            count(distinct date::VARCHAR) as trading_days
        FROM '{path_glob}/*.parquet'
        WHERE date::VARCHAR >= '2020-01-01' AND date::VARCHAR <= '2024-12-31'
        GROUP BY substr(date::VARCHAR, 1, 4)
        ORDER BY year
    """).fetchall()
    logger.info("市场数据覆盖情况:")
    logger.info("年份 | 交易日数量")
    logger.info("----|----------")
    for row in result:
        logger.info(f"{row[0]} | {row[1]}")
finally:
    con.close()

years = ["2020", "2021", "2022", "2023", "2024"]

for year in years:
    start_date = f"{year}-01-01"
    end_date = f"{year}-12-31"

    logger.info(f"\n{'='*60}")
    logger.info(f"开始处理 {year} 年: {start_date} ~ {end_date}")
    logger.info(f"{'='*60}")

    t0 = time.time()

    result = run_batch_backfill(
        start_date=start_date,
        end_date=end_date,
        batch_size=200,
        retries=1,
        dry_run=False,
        output_dir=TEMP_FACTOR_DIR,
    )

    logger.info(f"{year} 年完成: {result}")
    logger.info(f"耗时: {time.time() - t0:.1f}秒")

logger.info("\n所有年份处理完成!")
logger.info(f"输出目录: {TEMP_FACTOR_DIR}")