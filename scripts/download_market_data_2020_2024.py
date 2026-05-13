"""下载 2020-2024 年日线数据到市场数据缓存 (使用Tushare)"""
from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

from analysis_v2.core.config import CACHE_DIR, ALL_SYMBOLS_FILE
from analysis_v2.data import TushareDataSource

# 读取股票列表
with open(ALL_SYMBOLS_FILE) as f:
    ALL_SYMBOLS = [l.strip() for l in f if l.strip()]

logger.info(f"总股票数: {len(ALL_SYMBOLS)}")

# 初始化数据源 (使用 Tushare)
ds = TushareDataSource()

# 定义年份范围
YEARS = ["2020", "2021", "2022", "2023"]

# 输出目录
STOCK_DAILY_DIR = CACHE_DIR / "market_data" / "daily" / "stock_daily"


def download_and_save(symbol: str, start_date: str, end_date: str) -> dict:
    """下载单只股票的日线数据并保存"""
    try:
        df = ds.get_stock_daily(symbol, start_date, end_date)
        if df is not None and not df.empty:
            # 重置索引以获取 date 列
            df = df.reset_index()

            # 确保有 date 列
            if 'date' not in df.columns:
                return {"symbol": symbol, "success": False, "reason": "no date column"}

            # 将 ts_code 转换为 symbol 格式
            if 'ts_code' in df.columns:
                df['symbol'] = df['ts_code'].apply(
                    lambda x: x.replace('.SH', '.SH').replace('.SZ', '.SZ')
                    if isinstance(x, str) else x
                )

            # 标准化列名: date, symbol, open, high, low, close, volume, amount
            cols = ['date', 'symbol', 'open', 'high', 'low', 'close', 'volume', 'amount']
            for col in cols:
                if col not in df.columns:
                    df[col] = None

            df = df[cols]

            # 保存到按日期分区的目录
            for _, row in df.iterrows():
                date_str = str(row['date'])[:10]
                date_dir = STOCK_DAILY_DIR / f"date={date_str}"
                date_dir.mkdir(parents=True, exist_ok=True)

                # 追加到现有文件或创建新文件
                out_file = date_dir / "data.parquet"
                row_df = pd.DataFrame([row])

                if out_file.exists():
                    existing = pd.read_parquet(out_file)
                    # 避免重复
                    sym_val = row['symbol']
                    if sym_val and sym_val not in existing['symbol'].values:
                        combined = pd.concat([existing, row_df], ignore_index=True)
                        combined.to_parquet(out_file, index=False)
                else:
                    row_df.to_parquet(out_file, index=False)

            return {"symbol": symbol, "success": True, "rows": len(df)}
        return {"symbol": symbol, "success": False, "rows": 0}
    except Exception as e:
        return {"symbol": symbol, "success": False, "error": str(e)[:50]}


def download_for_year(year: str):
    """下载指定年份的数据"""
    start_date = f"{year}-01-01"
    end_date = f"{year}-12-31"

    logger.info(f"\n{'='*50}")
    logger.info(f"开始下载 {year} 年数据: {start_date} ~ {end_date}")
    logger.info(f"{'='*50}")

    t0 = time.time()
    success_count = 0
    fail_count = 0

    for i, sym in enumerate(ALL_SYMBOLS):
        result = download_and_save(sym, start_date, end_date)
        if result["success"]:
            success_count += 1
        else:
            fail_count += 1

        # 每10只股票输出进度
        if (i + 1) % 10 == 0:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed if elapsed > 0 else 0
            remaining = len(ALL_SYMBOLS) - i - 1
            eta = remaining / rate if rate > 0 else 0
            logger.info(
                f"[{year}] 进度: {i+1}/{len(ALL_SYMBOLS)} "
                f"(成功 {success_count}, 失败 {fail_count}) "
                f"速度: {rate:.1f}只/秒, 预计剩余: {eta/60:.0f}分钟"
            )

        # 添加短暂延迟避免被限流
        time.sleep(0.2)

    elapsed = time.time() - t0
    logger.info(
        f"{year} 年完成: 成功 {success_count}/{len(ALL_SYMBOLS)}, "
        f"耗时 {elapsed/60:.0f}分钟"
    )
    return {"year": year, "success": success_count, "failed": fail_count, "time": elapsed}


def main():
    for year in YEARS:
        download_for_year(year)

    logger.info("\n所有年份数据下载完成!")


if __name__ == "__main__":
    main()