#!/usr/bin/env python3
"""综合 data_cache 修复脚本

修复清单:
1. stock_valuation 缺失的 07-20, 07-21 日期分区
2. stock_valuation 衍生列 (peg_ratio, pcf_ratio, turnover_ratio) NaN 过高
3. factors 缺失的 07-20, 07-21 (删除后重建)
4. factors_talib 空文件 07-16, 07-17, 07-13 (删除后重建)
5. 检查 dim_scores 2026 覆盖状态

用法:
    uv run python3 scripts/fix/fix_data_cache.py [--phase 1|2|3|4|5|all]
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import sys
import time
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_CACHE = PROJECT_ROOT / "data_cache"


def phase1_download_stock_valuation():
    """下载 07-20, 07-21 的 stock_valuation 原始数据"""
    logger.info("=" * 60)
    logger.info("Phase 1: 下载 stock_valuation 缺失日期")

    for date in ["2026-07-20", "2026-07-21"]:
        dest = DATA_CACHE / "market_data" / "daily" / "stock_valuation" / f"date={date}"
        if dest.exists():
            logger.info(f"  {date}: 目录已存在，删除重建")
            shutil.rmtree(dest)

        logger.info(f"  下载 {date} ...")
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "analysis_v2.data_download.cli",
                "--date",
                date,
                "--table",
                "stock_valuation",
                "--force",
            ],
            capture_output=True,
            text=True,
            timeout=120,
            cwd=str(PROJECT_ROOT),
        )
        if result.returncode == 0:
            logger.info(f"  {date}: 下载成功 OK")
        else:
            logger.error(f"  {date}: 下载失败 (rc={result.returncode})")
            if result.stderr:
                logger.error(f"  stderr: {result.stderr[-500:]}")
        if result.stdout:
            for line in result.stdout.splitlines()[-5:]:
                logger.info(f"    {line}")

    logger.info("Phase 1 完成 OK\n")


def phase2_derived_columns():
    """运行 compute_derived_columns 补全衍生列"""
    logger.info("=" * 60)
    logger.info("Phase 2: 计算衍生列")

    result = subprocess.run(
        [sys.executable, "-m", "analysis_v2.factor_batch.derived_columns"],
        capture_output=True,
        text=True,
        timeout=600,
        cwd=str(PROJECT_ROOT),
    )
    if result.returncode == 0:
        logger.info("衍生列计算成功 OK")
    else:
        logger.error(f"衍生列计算失败 (rc={result.returncode})")
        if result.stderr:
            logger.error(f"stderr: {result.stderr[-500:]}")
    if result.stdout:
        for line in result.stdout.splitlines()[-10:]:
            logger.info(f"  {line}")

    logger.info("Phase 2 完成 OK\n")


def phase3_compute_factors():
    """使用 factor_batch.pipeline 计算 07-20, 07-21 因子"""
    logger.info("=" * 60)
    logger.info("Phase 3: 计算因子 (07-20, 07-21)")

    # 首先删除空目录
    for date in ["2026-07-20", "2026-07-21"]:
        factor_dir = DATA_CACHE / "factors" / "2026" / date
        if factor_dir.exists() and not list(factor_dir.glob("*.parquet")):
            logger.info(f"  删除空目录 {date}")
            shutil.rmtree(factor_dir)

    from analysis_v2.factor_batch.pipeline import run
    from analysis_v2.factor_batch.types import BatchConfig

    config = BatchConfig(
        start_date="2026-07-20",
        end_date="2026-07-21",
        symbols=None,
        workers=4,
        chunk_days=5,
        lookback_days=250,
        force=True,
    )

    logger.info(f"  BatchConfig: {config.start_date} -> {config.end_date}")
    logger.info(f"  workers={config.workers}, chunk_days={config.chunk_days}")

    t0 = time.time()
    result = run(config)
    elapsed = time.time() - t0

    logger.info(f"  耗时: {elapsed:.0f}s")

    for date in ["2026-07-20", "2026-07-21"]:
        factor_dir = DATA_CACHE / "factors" / "2026" / date
        if factor_dir.exists():
            files = list(factor_dir.glob("*.parquet"))
            logger.info(f"  {date}: {len(files)} 个因子文件")
        else:
            logger.warning(f"  {date}: 目录不存在!")

    logger.info("Phase 3 完成 OK\n")


def phase4_fix_talib():
    """删除空 factors_talib 并重建"""
    logger.info("=" * 60)
    logger.info("Phase 4: 修复 factors_talib")

    bad_dates = ["2026-07-13", "2026-07-16", "2026-07-17"]

    for date in bad_dates:
        talib_file = DATA_CACHE / "factors" / "2026" / date / "factors_talib.parquet"
        if talib_file.exists():
            size = talib_file.stat().st_size
            logger.info(f"  {date}: 删除 factors_talib ({size} bytes)")
            talib_file.unlink()
        else:
            logger.info(f"  {date}: factors_talib 不存在")

    logger.info("  重建 factors_talib (category=talib)...")

    from analysis_v2.factor_batch.pipeline import run
    from analysis_v2.factor_batch.types import BatchConfig

    config = BatchConfig(
        start_date="2026-07-13",
        end_date="2026-07-17",
        symbols=None,
        categories=["talib"],
        workers=2,
        chunk_days=5,
        lookback_days=250,
        force=True,
    )
    logger.info(f"  BatchConfig(只算 talib): {config.start_date} -> {config.end_date}")

    t0 = time.time()
    result = run(config)
    elapsed = time.time() - t0
    logger.info(f"  耗时: {elapsed:.0f}s")

    for date in bad_dates:
        talib_file = DATA_CACHE / "factors" / "2026" / date / "factors_talib.parquet"
        if talib_file.exists():
            import pandas as pd

            df = pd.read_parquet(talib_file)
            logger.info(
                f"  {date}: factors_talib {len(df)} 行 x {len(df.columns)} 列 OK"
            )
        else:
            logger.warning(f"  {date}: factors_talib 不存在!")

    logger.info("Phase 4 完成 OK\n")


def phase5_check_dim_scores():
    """检查 dim_scores 覆盖状态"""
    logger.info("=" * 60)
    logger.info("Phase 5: dim_scores 覆盖检查")

    dim_dir = DATA_CACHE / "dim_scores" / "2026"
    if dim_dir.exists():
        files = sorted(dim_dir.glob("*.parquet"))
        logger.info(f"  dim_scores/2026: {len(files)} 个文件")

        if files:
            logger.info(f"  范围: {files[0].stem} -> {files[-1].stem}")

        for y in ["2023", "2024", "2025"]:
            yd = DATA_CACHE / "dim_scores" / y
            if yd.exists():
                cnt = len(list(yd.glob("*.parquet")))
                logger.info(f"  dim_scores/{y}: {cnt} 个文件")
    else:
        logger.warning("  dim_scores/2026 目录不存在!")

    logger.info("Phase 5 完成 OK\n")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="data_cache 修复脚本")
    parser.add_argument(
        "--phase",
        choices=["1", "2", "3", "4", "5", "all"],
        default="all",
        help="修复阶段 (默认: all)",
    )
    args = parser.parse_args()

    phases = {
        "1": phase1_download_stock_valuation,
        "2": phase2_derived_columns,
        "3": phase3_compute_factors,
        "4": phase4_fix_talib,
        "5": phase5_check_dim_scores,
    }

    if args.phase == "all":
        order = ["1", "2", "3", "4", "5"]
    else:
        order = [args.phase]

    for p in order:
        phases[p]()

    logger.info("全部修复完成!")


if __name__ == "__main__":
    main()
