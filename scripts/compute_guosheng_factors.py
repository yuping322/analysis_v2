#!/usr/bin/env python
"""计算 guosheng 类别因子并输出到临时目录

Usage:
    python scripts/compute_guosheng_factors.py [--start START_DATE] [--end END_DATE]

Example:
    # 计算最近一个月数据
    python scripts/compute_guosheng_factors.py

    # 指定日期范围
    python scripts/compute_guosheng_factors.py --start 2026-04-01 --end 2026-04-30
"""

import argparse
import logging
import sys
from datetime import datetime, timedelta
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from analysis_v2.core.config import CACHE_DIR
from analysis_v2.factor_compute.backfill import run_batch_backfill
from analysis_v2.factors.base import FactorRegistry

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="计算 guosheng 类别因子")
    parser.add_argument(
        "--start",
        type=str,
        default=None,
        help="开始日期 (YYYY-MM-DD)，默认一个月前",
    )
    parser.add_argument(
        "--end",
        type=str,
        default=None,
        help="结束日期 (YYYY-MM-DD)，默认今天",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=200,
        help="每批股票数量，默认 200",
    )
    args = parser.parse_args()

    # 导入 guosheng 模块以注册因子
    import analysis_v2.factors.guosheng  # noqa: F401

    # 获取所有 guosheng 相关因子（9个子类别，共59个）
    all_categories = FactorRegistry.list_categories()
    guosheng_cats = [c for c in all_categories if "guosheng" in c]
    guosheng_factors = []
    for cat in guosheng_cats:
        guosheng_factors.extend(FactorRegistry.list_factors(category=cat))
    guosheng_factors = list(set(guosheng_factors))

    # 过滤掉计算特别慢的因子（需要252天数据）
    SKIP_SLOW = {"mom_1y", "return_max_1m"}
    guosheng_factors = [f for f in guosheng_factors if f not in SKIP_SLOW]

    logger.info(f"找到 {len(guosheng_factors)} 个 guosheng 因子 (9个子类别)")

    # 临时输出目录
    output_dir = CACHE_DIR / "temp" / "guosheng_factors"
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"输出目录: {output_dir}")

    # 确定日期范围
    today = datetime.now()
    if args.end:
        end_date = args.end
    else:
        end_date = today.strftime("%Y-%m-%d")

    if args.start:
        start_date = args.start
    else:
        start_date = (today - timedelta(days=30)).strftime("%Y-%m-%d")

    logger.info(f"计算日期范围: {start_date} 至 {end_date}")
    logger.info(f"股票数量: {len(guosheng_factors)} 个因子")

    # 执行批量计算
    logger.info("开始计算 57 个因子...")
    result = run_batch_backfill(
        start_date=start_date,
        end_date=end_date,
        batch_size=50,  # 使用较小批量提高稳定性
        output_dir=output_dir,
        factor_names=guosheng_factors,
    )
    logger.info(f"计算完成: {result}")

    # 打印输出文件信息
    output_files = list(output_dir.rglob("factors.parquet"))
    logger.info(f"输出文件数量: {len(output_files)}")
    for f in output_files[:5]:
        logger.info(f"  - {f}")


if __name__ == "__main__":
    main()
