#!/usr/bin/env python3
"""修复 north_holdings 数据 — 使用 tushare hk_hold 接口，按月批量获取，即时写入"""
import os
import sys
import time
import logging
from datetime import datetime
from pathlib import Path
import calendar

import pandas as pd
import tushare as ts

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

from dotenv import load_dotenv
sys.path.insert(0, '/Users/fengzhi/Downloads/git2/analysis_v2')
load_dotenv('/Users/fengzhi/Downloads/git2/analysis_v2/.env')

from analysis_v2.data_fetch.normalizers import DataNormalizer
from analysis_v2.core.store import StoreManager
from analysis_v2.data_fetch.schemas import TABLES

symbols_file = Path('/Users/fengzhi/Downloads/git2/analysis_v2/data_cache/ml_data/factors/commercial_symbols.txt')
start_date = '2023-01-01'
end_date = '2026-05-08'

with open(symbols_file) as f:
    target_symbols = set(line.strip() for line in f if line.strip())
logger.info(f"Target symbols: {len(target_symbols)}")

token = os.getenv('ANALYSIS_TUSHARE_TOKEN') or os.getenv('TUSHARE_TOKEN')
if not token:
    logger.error("TUSHARE_TOKEN not found in .env")
    sys.exit(1)

ts.set_token(token)
pro = ts.pro_api()

manager = StoreManager(str(Path('/Users/fengzhi/Downloads/git2/analysis_v2/data_cache') / 'market_data'), table_registry=TABLES)
normalizer = DataNormalizer()

def get_monthly_ranges(start, end):
    ranges = []
    current = datetime.strptime(start, '%Y-%m-%d')
    end_dt = datetime.strptime(end, '%Y-%m-%d')
    while current <= end_dt:
        month_start = current.replace(day=1)
        last_day = calendar.monthrange(current.year, current.month)[1]
        month_end = current.replace(day=last_day)
        if month_end > end_dt:
            month_end = end_dt
        ranges.append((month_start.strftime('%Y%m%d'), month_end.strftime('%Y%m%d')))
        next_month = current.month + 1 if current.month < 12 else 1
        next_year = current.year if current.month < 12 else current.year + 1
        current = datetime(next_year, next_month, 1)
    return ranges

monthly_ranges = get_monthly_ranges(start_date, end_date)
logger.info(f"Total monthly ranges to fetch: {len(monthly_ranges)}")

total_rows = 0
total_symbols = set()
all_dates = set()

for i, (start_str, end_str) in enumerate(monthly_ranges):
    logger.info(f"Fetching {start_str} to {end_str} ({i+1}/{len(monthly_ranges)})")
    try:
        df = pro.hk_hold(start_date=start_str, end_date=end_str)
        if df is None or df.empty:
            logger.warning(f"  No data for {start_str}-{end_str}")
            time.sleep(31)
            continue

        df = df[df['exchange'].isin(['SH', 'SZ'])]
        if df.empty:
            logger.warning(f"  No SH/SZ data for {start_str}-{end_str}")
            time.sleep(31)
            continue

        df = df.rename(columns={
            'ts_code': 'symbol',
            'trade_date': 'date',
            'vol': 'hold_shares',
            'ratio': 'hold_ratio',
        })
        df['date'] = pd.to_datetime(df['date'])
        df = df[df['symbol'].isin(target_symbols)]
        if df.empty:
            logger.warning(f"  No target symbols for {start_str}-{end_str}")
            time.sleep(31)
            continue

        df['hold_amount'] = pd.NA
        df['change_ratio'] = pd.NA

        df = normalizer.normalize('north_holdings', df)

        total_rows += len(df)
        total_symbols.update(df['symbol'].unique())
        all_dates.update(df['date'].unique())

        for date_val, group in df.groupby('date'):
            date_str = date_val.strftime('%Y-%m-%d')
            try:
                manager.upsert_write('north_holdings', group, partition_value=date_str)
            except Exception as e:
                logger.warning(f"Failed to write {date_str}: {e}")

        logger.info(f"  Wrote {len(df)} rows, cumulative: {total_rows} rows, {len(total_symbols)} symbols")

    except Exception as e:
        logger.warning(f"Failed to fetch {start_str}-{end_str}: {e}")

    if i < len(monthly_ranges) - 1:
        time.sleep(31)

logger.info("Data repair complete!")
latest_partition = manager.latest_partition_value('north_holdings')
logger.info(f"Latest partition: {latest_partition}")

logger.info(f"\n=== SUMMARY ===")
logger.info(f"Stocks: {len(total_symbols)}")
logger.info(f"Data rows: {total_rows}")
logger.info(f"Date range: {min(all_dates) if all_dates else 'N/A'} to {max(all_dates) if all_dates else 'N/A'}")