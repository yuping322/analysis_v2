#!/usr/bin/env python3
"""
补全 2025年12月因子数据
日期: 12-02 ~ 12-12, 12-15 ~ 12-30
使用腾讯API获取原始行情数据，然后写入stock_daily分区
"""

import warnings
warnings.filterwarnings("ignore")

import sys
import os
import time
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

sys.path.insert(0, os.path.dirname(__file__))
import analysis_v2.data  # noqa: Fix py_mini_racer
import akshare as ak
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("logs/backfill_dec_2025.log"),
    ],
)
logger = logging.getLogger(__name__)

# 要补全的日期
DATES_TO_FILL = [
    # 12-02 ~ 12-12
    "2025-12-02", "2025-12-03", "2025-12-04", "2025-12-05",
    "2025-12-08", "2025-12-09", "2025-12-10", "2025-12-11", "2025-12-12",
    # 12-15 ~ 12-30
    "2025-12-15", "2025-12-16", "2025-12-17", "2025-12-18", "2025-12-19",
    "2025-12-22", "2025-12-23", "2025-12-24", "2025-12-25", "2025-12-26",
    "2025-12-29", "2025-12-30",
]

PARTITION_DIR = "data_cache/market_data/daily/stock_daily"
FALLBACK_DATE = "2025-12-12"
MAX_WORKERS = 8
DELAY = 0.1


def get_all_symbols() -> list[str]:
    """获取全量A股代码"""
    path = os.path.join(PARTITION_DIR, f"date={FALLBACK_DATE}", "data.parquet")
    df = pd.read_parquet(path)
    symbols = sorted(df['symbol'].unique())
    logger.info(f"从 {FALLBACK_DATE} 分区获取股票: {len(symbols)} 只")
    return symbols


def fetch_symbol_data(symbol: str, dates: list[str]) -> tuple[str, pd.DataFrame | None]:
    """用腾讯API获取单只股票的日期范围数据"""
    try:
        # 转换symbol格式
        code = symbol.replace(".SH", "").replace(".SZ", "").replace(".BJ", "")
        prefix = {"6": "sh", "0": "sz", "3": "sz", "8": "bj"}.get(code[0], "sh")
        tx_symbol = f"{prefix}{code}"

        start_date = dates[0].replace("-", "")  # 20251202
        end_date = dates[-1].replace("-", "")    # 20251230

        df = ak.stock_zh_a_hist_tx(
            symbol=tx_symbol,
            start_date=start_date,
            end_date=end_date,
            adjust="qfq"
        )

        if df is None or df.empty:
            return symbol, None

        # 处理数据格式
        df = df.copy()
        df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
        df["symbol"] = symbol
        df["volume"] = pd.to_numeric(df["amount"], errors="coerce")
        df["amount"] = (df["amount"] * 100 * df["close"]).round(2)

        return symbol, df
    except Exception as e:
        logger.debug(f"Failed {symbol}: {e}")
        return symbol, None


def write_partition(date_str: str, data: pd.DataFrame):
    """写入分区"""
    partition_path = os.path.join(PARTITION_DIR, f"date={date_str}")
    os.makedirs(partition_path, exist_ok=True)
    file_path = os.path.join(partition_path, "data.parquet")
    data.to_parquet(file_path, index=False)
    logger.info(f"写入 {date_str}: {len(data)} 行")


def main():
    symbols = get_all_symbols()
    logger.info(f"需要获取 {len(symbols)} 只股票的数据")

    # 先检查哪些分区已经存在且完整
    existing_dates = []
    missing_dates = []
    for d in DATES_TO_FILL:
        p = os.path.join(PARTITION_DIR, f"date={d}", "data.parquet")
        if os.path.exists(p):
            df = pd.read_parquet(p)
            if len(df) >= 4000:  # 完整数据
                existing_dates.append(d)
                logger.info(f"{d} 已存在且完整 ({len(df)} 行)")
            else:
                missing_dates.append(d)
        else:
            missing_dates.append(d)

    logger.info(f"已有: {len(existing_dates)} 个, 需补: {len(missing_dates)} 个")

    if not missing_dates:
        logger.info("无需补数据")
        return

    # 批量获取数据
    start_time = time.time()
    results = {}
    failed = []

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        fut_to_sym = {pool.submit(fetch_symbol_data, sym, DATES_TO_FILL): sym for sym in symbols}
        for i, fut in enumerate(as_completed(fut_to_sym)):
            sym, df = fut.result()
            if df is not None and not df.empty:
                results[sym] = df
            else:
                failed.append(sym)

            if (i + 1) % 100 == 0:
                elapsed = time.time() - start_time
                rate = (i + 1) / elapsed
                eta = (len(symbols) - i - 1) / rate / 60
                logger.info(f"进度: {i+1}/{len(symbols)} ({rate:.1f}/s) ETA: {eta:.1f}min")

            time.sleep(DELAY)

    logger.info(f"获取完成: {len(results)} 成功, {len(failed)} 失败")

    # 按日期分组写入
    for date_str in missing_dates:
        frames = []
        for sym, df in results.items():
            if date_str in df['date'].values:
                day_df = df[df['date'] == date_str].copy()
                # 确保必要的列
                for col in ['open', 'high', 'low', 'close', 'volume', 'amount']:
                    if col not in day_df.columns:
                        day_df[col] = None
                frames.append(day_df[['symbol', 'date', 'open', 'high', 'low', 'close', 'volume', 'amount']])

        if frames:
            combined = pd.concat(frames, ignore_index=True)
            write_partition(date_str, combined)
            logger.info(f"  {date_str}: 写入 {len(combined)} 行")
        else:
            logger.warning(f"  {date_str}: 无数据")

    elapsed = time.time() - start_time
    logger.info(f"总耗时: {elapsed/60:.1f} 分钟")


if __name__ == "__main__":
    main()