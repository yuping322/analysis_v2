#!/usr/bin/env python3
"""修复 north_holdings 数据 — 使用 tushare hk_hold 接口"""
import os
import sys
import time
import logging
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import tushare as ts

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

# 加载环境变量
from dotenv import load_dotenv
sys.path.insert(0, '/Users/fengzhi/Downloads/git2/analysis_v2')
load_dotenv('/Users/fengzhi/Downloads/git2/analysis_v2/.env')

# 导入项目模块
from analysis_v2.data_fetch.normalizers import DataNormalizer
from analysis_v2.core.store import StoreManager
from analysis_v2.data_fetch.schemas import TABLES

# 配置
data_dir = Path('/Users/fengzhi/Downloads/git2/analysis_v2/data_cache/market_data/daily/north_holdings')
symbols_file = Path('/Users/fengzhi/Downloads/git2/analysis_v2/data_cache/ml_data/factors/commercial_symbols.txt')
start_date = '2023-01-01'
end_date = '2026-05-08'

# 读取symbols
with open(symbols_file) as f:
    target_symbols = set(line.strip() for line in f if line.strip())
logger.info(f"Target symbols: {len(target_symbols)}")

# 初始化tushare
token = os.getenv('ANALYSIS_TUSHARE_TOKEN') or os.getenv('TUSHARE_TOKEN')
if not token:
    logger.error("TUSHARE_TOKEN not found in .env")
    sys.exit(1)

ts.set_token(token)
pro = ts.pro_api()

# 初始化store
manager = StoreManager(str(Path('/Users/fengzhi/Downloads/git2/analysis_v2/data_cache') / 'market_data'), table_registry=TABLES)
normalizer = DataNormalizer()

# 生成交易日历
trading_days = pd.bdate_range(start_date, end_date)
logger.info(f"Trading days to fetch: {len(trading_days)}")

# 批量获取数据
all_data = []
success_count = 0
error_count = 0

for i, day in enumerate(trading_days):
    date_str = day.strftime('%Y%m%d')
    try:
        df = pro.hk_hold(start_date=date_str, end_date=date_str)
        if df is None or df.empty:
            continue
        
        # 筛选A股
        df = df[df['exchange'].isin(['SH', 'SZ'])]
        if df.empty:
            continue
        
        # 重命名列以匹配schema
        df = df.rename(columns={
            'ts_code': 'symbol',
            'trade_date': 'date',
            'vol': 'hold_shares',
            'ratio': 'hold_ratio',
        })
        
        # 转换日期
        df['date'] = pd.to_datetime(df['date'])
        
        # 只保留目标symbols
        df = df[df['symbol'].isin(target_symbols)]
        if df.empty:
            continue
        
        # 添加hold_amount列（tushare没有直接提供，设为NaN）
        df['hold_amount'] = pd.NA
        df['change_ratio'] = pd.NA
        
        # 规范化
        df = normalizer.normalize('north_holdings', df)
        
        all_data.append(df)
        success_count += 1
        
        if success_count % 50 == 0:
            logger.info(f"Progress: {i+1}/{len(trading_days)} days, {success_count} successful, {len(df)} rows today")
            
    except Exception as e:
        error_count += 1
        logger.warning(f"Failed to fetch {date_str}: {e}")
    
    # 速率限制：每秒最多1次
    time.sleep(0.8)

logger.info(f"Fetch complete: {success_count} days successful, {error_count} errors")

if not all_data:
    logger.error("No data fetched!")
    sys.exit(1)

# 合并所有数据
combined = pd.concat(all_data, ignore_index=True)
combined = combined.drop_duplicates(subset=['symbol', 'date'], keep='last')
logger.info(f"Total rows after dedup: {len(combined)}")
logger.info(f"Unique symbols: {combined['symbol'].nunique()}")
logger.info(f"Date range: {combined['date'].min()} to {combined['date'].max()}")

# 写入存储（按日期分区）
for date_val, group in combined.groupby('date'):
    date_str = date_val.strftime('%Y-%m-%d')
    try:
        manager.upsert_write('north_holdings', group, partition_value=date_str)
    except Exception as e:
        logger.warning(f"Failed to write {date_str}: {e}")

logger.info("Data repair complete!")

# 验证结果
latest_partition = manager.latest_partition_value('north_holdings')
logger.info(f"Latest partition: {latest_partition}")
