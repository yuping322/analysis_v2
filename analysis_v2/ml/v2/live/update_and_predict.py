from __future__ import annotations

#!/usr/bin/env python3
"""
Live Prediction 完整流程（Python版）

功能：
  1. 更新 DuckDB 行情数据（从 AKShare）
  2. 检查依赖和配置
  3. 下载最新的周因子数据（从OSS + DuckDB）
  4. 运行predictor生成选股结果

用法：
  python update_and_predict.py                    # 完整流程（更新DuckDB + 下载因子 + 预测）
  python update_and_predict.py --start 2026-04-21 # 指定开始日期
  python update_and_predict.py --skip-duckdb      # 跳过DuckDB更新
  python update_and_predict.py --skip-download    # 跳过因子下载
  python update_and_predict.py --skip-all         # 只运行预测
"""

import argparse
import logging
import os
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# 路径配置
BASE_DIR = Path(__file__).parent.parent.parent
PROJECT_ROOT = BASE_DIR.parent.parent
CACHE_DIR = PROJECT_ROOT / "data_cache"
DATA_DIR = BASE_DIR / "data" / "weekly_factors"       # symlink → data_cache/ml_data/factors_weekly
OUTPUT_DIR = CACHE_DIR / "ml" / "output" / "live"
SNAPSHOT_PATH = BASE_DIR / "output" / "phase2" / "run_snapshot_phase2.json"
DUCKDB_PATH = Path(os.environ.get("ANALYSIS_DUCKDB_PATH", "data/market.duckdb"))
DUCKDB_UPDATE_SCRIPT = Path(os.environ.get("ANALYSIS_DUCKDB_UPDATE_SCRIPT", "code/duckdb_update.py"))


def print_header(text: str):
    """打印带颜色的标题"""
    print(f"\n{'='*60}")
    print(f"  {text}")
    print(f"{'='*60}\n")


def print_step(step: int, text: str):
    """打印步骤标题"""
    print(f"\n[步骤{step}] {text}")
    print("-" * 60)


def check_dependencies(local: bool = False) -> bool:
    """检查依赖和配置文件"""
    print_step(1, "检查依赖")
    
    if not local:
        # DuckDB 模式：检查 DuckDB 文件
        if not DUCKDB_PATH.exists():
            logger.error(f"✗ DuckDB 文件不存在: {DUCKDB_PATH}")
            logger.info("  请先确保 DuckDB 数据库已准备好，或使用 --local 模式")
            return False
        
        size_mb = DUCKDB_PATH.stat().st_size / (1024 * 1024)
        logger.info(f"✓ DuckDB 文件存在: {size_mb:.1f} MB")
        
        if not DUCKDB_UPDATE_SCRIPT.exists():
            logger.warning(f"⚠ DuckDB 更新脚本不存在: {DUCKDB_UPDATE_SCRIPT}")
            logger.info("  将跳过 DuckDB 更新步骤")
        else:
            logger.info(f"✓ DuckDB 更新脚本存在")
    else:
        # 本地模式：检查本地行情目录
        market_dir = Path("data_cache/market_data/daily/stock_daily")
        if not market_dir.exists():
            logger.error(f"✗ 本地行情目录不存在: {market_dir}")
            return False
        n_dates = len(list(market_dir.glob("date=*")))
        logger.info(f"✓ 本地行情目录存在: {n_dates} 个交易日")
    
    # 检查 Python 依赖
    try:
        import pandas
        import numpy
        if not local:
            import duckdb
            logger.info("✓ Python 依赖完整 (pandas, numpy, duckdb)")
        else:
            logger.info("✓ Python 依赖完整 (pandas, numpy)")
    except ImportError as e:
        logger.error(f"✗ Python 依赖缺失: {e}")
        logger.info("  请运行: pip install pandas numpy duckdb")
        return False
    
    # 检查配置文件
    if not SNAPSHOT_PATH.exists():
        logger.error(f"✗ 配置文件不存在: {SNAPSHOT_PATH}")
        return False
    logger.info("✓ 配置文件存在")
    
    return True


def find_latest_data_date() -> str:
    """查找最新的 weekly factors 文件日期"""
    files = sorted(DATA_DIR.glob("factors_*_all.csv"))
    if not files:
        raise FileNotFoundError(f"未找到任何 weekly factors 文件: {DATA_DIR}")
    
    latest_file = files[-1]
    # 从文件名提取日期: factors_20260420_all.csv -> 20260420
    date_str = latest_file.stem.replace("factors_", "").replace("_all", "")
    return date_str


def calculate_date_range(latest_date_str: str, start_date: str = None) -> tuple[str, str]:
    """
    计算需要下载的日期范围
    
    Args:
        latest_date_str: 最新数据日期，格式 YYYYMMDD
        start_date: 指定的开始日期，格式 YYYY-MM-DD（可选）
    
    Returns:
        (start_date, end_date) 格式 YYYY-MM-DD
    """
    # 转换最新日期为 datetime
    latest_dt = datetime.strptime(latest_date_str, "%Y%m%d")
    
    # 计算开始日期
    if start_date:
        start_dt = datetime.strptime(start_date, "%Y-%m-%d")
    else:
        # 自动计算：最新日期 + 7天（下一个周一）
        start_dt = latest_dt + timedelta(days=7)
    
    # 结束日期：今天
    end_dt = datetime.now()
    
    return start_dt.strftime("%Y-%m-%d"), end_dt.strftime("%Y-%m-%d")


def update_duckdb() -> bool:
    """更新 DuckDB 行情数据"""
    print_step(2, "更新 DuckDB 行情数据")
    
    if not DUCKDB_UPDATE_SCRIPT.exists():
        logger.warning("✗ DuckDB 更新脚本不存在，跳过此步骤")
        return True
    
    logger.info(f"脚本路径: {DUCKDB_UPDATE_SCRIPT}")
    logger.info("开始更新 DuckDB（这可能需要几分钟...）")
    print()
    
    try:
        # 运行 DuckDB 更新脚本
        result = subprocess.run(
            [sys.executable, str(DUCKDB_UPDATE_SCRIPT)],
            cwd=DUCKDB_UPDATE_SCRIPT.parent,
            check=True,
            capture_output=False,  # 显示实时输出
        )
        
        print()
        logger.info("✓ DuckDB 更新完成")
        
        # 查询更新后的最新日期
        try:
            import duckdb
            conn = duckdb.connect(str(DUCKDB_PATH), read_only=True)
            result = conn.execute('SELECT MAX(date) FROM daily_data').fetchone()
            latest_date = result[0]
            conn.close()
            logger.info(f"  最新数据日期: {latest_date}")
        except Exception as e:
            logger.warning(f"  无法查询最新日期: {e}")
        
        return True
        
    except subprocess.CalledProcessError as e:
        print()
        logger.error("✗ DuckDB 更新失败")
        logger.info("可能的原因:")
        logger.info("  1. AKShare 连接失败（检查网络）")
        logger.info("  2. DuckDB 被锁定（关闭其他使用 DuckDB 的程序）")
        logger.info("  3. 依赖缺失（需要 akshare 包）")
        return False


def download_weekly_data_local(start_date: str, end_date: str) -> bool:
    """使用本地行情（替代 DuckDB）下载周因子数据"""
    print_step(4, "下载新的周因子数据（本地模式）")
    logger.info(f"日期范围: {start_date} 到 {end_date}")
    print()

    try:
        from analysis_v2.ml.shared.downloader import download_weekly
        stats = download_weekly(start_date, end_date)
        if stats.get("ok", 0) > 0 or stats.get("skip", 0) > 0:
            logger.info("✓ 数据下载完成: %s", stats)
            return True
        logger.error("✗ 无有效数据: %s", stats)
        return False
    except Exception as e:
        logger.error("✗ 数据下载失败: %s", e)
        return False


def download_weekly_data(start_date: str, end_date: str) -> bool:
    """
    下载周因子数据
    
    Args:
        start_date: 开始日期，格式 YYYY-MM-DD
        end_date: 结束日期，格式 YYYY-MM-DD
    
    Returns:
        是否成功
    """
    print_step(4, "下载新的周因子数据")
    
    logger.info(f"日期范围: {start_date} 到 {end_date}")
    logger.info("命令: python -m v2.data_download.download_factors_with_price weekly ...")
    print()
    
    try:
        # 运行下载脚本
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "v2.data_download.download_factors_with_price",
                "weekly",
                start_date,
                end_date,
            ],
            cwd=BASE_DIR,
            check=True,
            capture_output=False,  # 显示实时输出
        )
        
        print()
        logger.info("✓ 数据下载完成")
        return True
        
    except subprocess.CalledProcessError as e:
        print()
        logger.error("✗ 数据下载失败")
        logger.info("可能的原因:")
        logger.info("  1. OSS 连接失败（检查网络和 .env 配置）")
        logger.info("  2. DuckDB 被锁定（关闭其他使用 DuckDB 的程序）")
        logger.info("  3. 指定日期没有数据")
        return False


def run_predictor() -> bool:
    """运行 predictor 生成选股结果"""
    print_step(5, "运行 predictor 生成选股结果")
    
    logger.info("命令: python -m v2.live.predictor")
    print()
    
    try:
        result = subprocess.run(
            [sys.executable, "-m", "v2.live.predictor"],
            cwd=BASE_DIR,
            check=True,
            capture_output=False,
        )
        
        print()
        logger.info("✓ 选股完成")
        return True
        
    except subprocess.CalledProcessError:
        print()
        logger.error("✗ 选股失败")
        return False


def main():
    parser = argparse.ArgumentParser(description="Live Prediction 完整流程")
    parser.add_argument(
        "--start",
        type=str,
        help="指定开始日期（格式: YYYY-MM-DD），默认自动计算",
    )
    parser.add_argument(
        "--skip-duckdb",
        action="store_true",
        help="跳过 DuckDB 更新",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="跳过因子数据下载",
    )
    parser.add_argument(
        "--skip-all",
        action="store_true",
        help="跳过所有更新，只运行预测",
    )
    parser.add_argument(
        "--local",
        action="store_true",
        help="使用本地行情（data_cache）替代 DuckDB",
    )
    args = parser.parse_args()
    
    print_header("Live Prediction 完整流程")
    
    # 步骤1: 检查依赖
    if not check_dependencies(local=args.local):
        sys.exit(1)
    
    # 步骤2: 更新 DuckDB
    if args.local or args.skip_all or args.skip_duckdb:
        mode = "本地模式" if args.local else ""
        print_step(2, f"跳过 DuckDB 更新 {mode}".strip())
    else:
        if not update_duckdb():
            logger.warning("⚠ DuckDB 更新失败，但继续执行后续步骤")
    
    # 步骤3: 确定日期范围
    if not (args.skip_download or args.skip_all):
        print_step(3, "确定需要下载的日期范围")
        
        try:
            latest_date = find_latest_data_date()
            latest_date_dash = f"{latest_date[:4]}-{latest_date[4:6]}-{latest_date[6:]}"
            logger.info(f"✓ 最新数据日期: {latest_date} ({latest_date_dash})")
            
            start_date, end_date = calculate_date_range(latest_date, args.start)
            
            if args.start:
                logger.info(f"  使用指定的开始日期: {start_date}")
            else:
                logger.info(f"  自动计算的开始日期: {start_date}")
            
            logger.info(f"  结束日期: {end_date}")
            
            # 检查是否需要下载
            if start_date > end_date:
                logger.info("✓ 数据已是最新，无需下载")
                skip_download = True
            else:
                logger.info(f"  需要下载: {start_date} 到 {end_date}")
                skip_download = False
            
        except Exception as e:
            logger.error(f"✗ 确定日期范围失败: {e}")
            sys.exit(1)
    else:
        skip_download = True
        if args.skip_all:
            logger.info("跳过所有更新（使用 --skip-all）")
        else:
            logger.info("跳过因子数据下载（使用 --skip-download）")
    
    # 步骤4: 下载数据
    if not skip_download:
        if args.local:
            if not download_weekly_data_local(start_date, end_date):
                sys.exit(1)
        else:
            if not download_weekly_data(start_date, end_date):
                sys.exit(1)
    else:
        print_step(4, "跳过因子数据下载")
    
    # 步骤5: 运行预测
    if not run_predictor():
        sys.exit(1)
    
    # 完成
    print_header("✓ 全部完成！")
    logger.info(f"输出文件位置: {OUTPUT_DIR}")
    logger.info(f"查看结果: ls -lh {OUTPUT_DIR}/*.csv")
    print()


if __name__ == "__main__":
    main()
