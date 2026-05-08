#!/usr/bin/env python3
"""数据时效性检查和更新脚本

目标：将所有数据表更新到最新日期(2026-05-08)
"""

import sys
import os
import shutil
import pandas as pd
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed
import logging

sys.path.insert(0, '/Users/fengzhi/Downloads/git2/analysis_v2')

from analysis_v2.data.router import AutoDataSource
from analysis_v2.data_fetch.schemas import TABLES
from analysis_v2.core.store import StoreManager
from analysis_v2.core.config import INDICES

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

BASE_DIR = '/Users/fengzhi/Downloads/git2/analysis_v2/data_cache/market_data'
MANAGER = StoreManager(BASE_DIR, table_registry=TABLES)

TARGET_DATE = '2026-05-08'
TARGET_DATES = ['2026-05-06', '2026-05-07', '2026-05-08']

# 加载股票列表
try:
    with open('/Users/fengzhi/Downloads/git2/analysis_v2/all_symbols.txt', 'r') as f:
        ALL_SYMBOLS = [line.strip() for line in f if line.strip()]
except:
    ALL_SYMBOLS = []

print(f"Loaded {len(ALL_SYMBOLS)} symbols")

def get_latest_partition_date(table_name, partition_col='date'):
    """获取表最新分区日期"""
    try:
        latest = MANAGER.latest_partition_value(table_name)
        if latest:
            return str(latest)
    except Exception as e:
        logger.error(f"Error getting latest partition for {table_name}: {e}")
    return None

def check_table_dates(table_name):
    """检查表的所有日期分区"""
    try:
        schema = TABLES.get_or_none(table_name)
        if not schema:
            return []
        
        import glob
        table_dir = os.path.join(BASE_DIR, schema.storage_layer, table_name)
        if not os.path.exists(table_dir):
            return []
        
        partitions = []
        for d in os.listdir(table_dir):
            if d.startswith(f'{schema.partition_by}='):
                date_str = d.split('=')[1]
                partitions.append(date_str)
        
        return sorted(partitions)
    except Exception as e:
        logger.error(f"Error checking {table_name}: {e}")
        return []

def print_table_status(table_name, expected_dates):
    """打印表状态"""
    dates = check_table_dates(table_name)
    latest = dates[-1] if dates else None
    missing = [d for d in expected_dates if d not in dates]
    
    status = "OK" if latest == TARGET_DATE else f"MISSING {len(missing)} days"
    print(f"  {table_name}: latest={latest}, status={status}")
    if missing:
        print(f"    Missing: {missing}")
    
    return latest, missing

# ====== 检查所有表状态 ======
print("\n" + "="*60)
print("1. 检查各表最新日期")
print("="*60)

# 日度表
daily_tables = {
    'stock_daily': TARGET_DATES,
    'stock_valuation': TARGET_DATES,
    'money_flow': TARGET_DATES,
    'limit_data': TARGET_DATES,
    'dragon_tiger': TARGET_DATES,
    'block_trade': TARGET_DATES,
    'market_spot': TARGET_DATES,
    'north_money': TARGET_DATES,
    'index_daily': TARGET_DATES,
    'industry_daily': TARGET_DATES,
}

# 季度表  
quarterly_tables = {
    'finance_indicators': ['2026-03-31'],
    'institution_holdings': ['2026-03-31'],
}

results = {}
print("\n日度表:")
for table, expected in daily_tables.items():
    latest, missing = print_table_status(table, expected)
    results[table] = {'latest': latest, 'missing': missing, 'type': 'daily'}

print("\n季度表:")
for table, expected in quarterly_tables.items():
    latest, missing = print_table_status(table, expected)
    results[table] = {'latest': latest, 'missing': missing, 'type': 'quarterly'}

print("\n" + "="*60)
print("2. 开始补充缺失数据")
print("="*60)

ds = AutoDataSource()

# ====== 更新函数 ======

def update_stock_valuation():
    """更新stock_valuation到最新日期"""
    print("\n--- Updating stock_valuation ---")
    missing_dates = results['stock_valuation']['missing']
    if not missing_dates:
        print("  Already up to date")
        return 0
    
    total = 0
    for date in missing_dates:
        print(f"  Fetching for {date}...")
        # stock_valuation是按股票获取的，需要遍历所有股票
        # 为了加速，使用并发
        all_data = []
        
        def fetch_valuation(symbol):
            try:
                df = ds.get_valuation(symbol, start_date=date, end_date=date)
                if df is not None and not df.empty:
                    return df
            except Exception as e:
                pass
            return None
        
        # 使用并发获取 - 限制并发数避免被封
        with ThreadPoolExecutor(max_workers=8) as executor:
            futures = {executor.submit(fetch_valuation, sym): sym for sym in ALL_SYMBOLS[:500]}  # 先取前500个
            for future in as_completed(futures):
                df = future.result()
                if df is not None and not df.empty:
                    all_data.append(df)
        
        if all_data:
            combined = pd.concat(all_data, ignore_index=True)
            # 写入存储
            for _, row in combined.iterrows():
                try:
                    date_val = row.get('date', date)
                    if hasattr(date_val, 'strftime'):
                        date_str = date_val.strftime('%Y-%m-%d')
                    else:
                        date_str = str(date_val).split()[0]
                    if date_str == date:
                        MANAGER.upsert_write('stock_valuation', pd.DataFrame([row]), date_str)
                        total += 1
                except:
                    pass
            print(f"  Wrote {total} rows for {date}")
        else:
            print(f"  No data for {date}")
    
    return total

def update_north_money():
    """更新north_money到最新日期"""
    print("\n--- Updating north_money ---")
    missing_dates = results['north_money']['missing']
    if not missing_dates:
        print("  Already up to date")
        return 0
    
    total = 0
    for date in missing_dates:
        print(f"  Fetching for {date}...")
        try:
            df = ds.get_north_money(start_date=date, end_date=date)
            if df is not None and not df.empty:
                df = df.reset_index() if hasattr(df, 'reset_index') else df
                if 'date' in df.columns:
                    for date_val in df['date'].unique():
                        date_str = str(date_val).split()[0] if hasattr(date_val, 'strftime') else str(date_val)
                        day_data = df[df['date'] == date_val]
                        MANAGER.upsert_write('north_money', day_data, date_str)
                        total += len(day_data)
                        print(f"    Wrote {len(day_data)} rows for {date_str}")
            else:
                print(f"  No data for {date}")
        except Exception as e:
            print(f"  Error: {e}")
    
    return total

def update_dragon_tiger():
    """更新dragon_tiger到最新日期"""
    print("\n--- Updating dragon_tiger ---")
    missing_dates = results['dragon_tiger']['missing']
    if not missing_dates:
        print("  Already up to date")
        return 0
    
    total = 0
    for date in missing_dates:
        print(f"  Fetching for {date}...")
        try:
            df = ds.get_dragon_tiger_list(date)
            if df is not None and not df.empty:
                df = df.reset_index() if hasattr(df, 'reset_index') else df
                if 'date' in df.columns:
                    for date_val in df['date'].unique():
                        date_str = str(date_val).split()[0] if hasattr(date_val, 'strftime') else str(date_val)
                        day_data = df[df['date'] == date_val]
                        MANAGER.upsert_write('dragon_tiger', day_data, date_str)
                        total += len(day_data)
                        print(f"    Wrote {len(day_data)} rows for {date_str}")
            else:
                print(f"  No data for {date}")
        except Exception as e:
            print(f"  Error: {e}")
    
    return total

def update_block_trade():
    """更新block_trade到最新日期"""
    print("\n--- Updating block_trade ---")
    missing_dates = results['block_trade']['missing']
    if not missing_dates:
        print("  Already up to date")
        return 0
    
    total = 0
    # block_trade是按股票获取的
    for date in missing_dates:
        print(f"  Fetching for {date}...")
        all_data = []
        
        def fetch_block(symbol):
            try:
                df = ds.get_block_deal(symbol, start_date=date, end_date=date)
                if df is not None and not df.empty:
                    return df
            except:
                pass
            return None
        
        # 采样部分股票获取
        sample_symbols = ALL_SYMBOLS[:200]  # 先取前200个
        with ThreadPoolExecutor(max_workers=8) as executor:
            futures = {executor.submit(fetch_block, sym): sym for sym in sample_symbols}
            for future in as_completed(futures):
                df = future.result()
                if df is not None and not df.empty:
                    all_data.append(df)
        
        if all_data:
            combined = pd.concat(all_data, ignore_index=True)
            for date_val in combined['date'].unique():
                date_str = str(date_val).split()[0] if hasattr(date_val, 'strftime') else str(date_val)
                day_data = combined[combined['date'] == date_val]
                MANAGER.upsert_write('block_trade', day_data, date_str)
                total += len(day_data)
            print(f"  Wrote {total} rows for {date}")
        else:
            print(f"  No data for {date}")
    
    return total

def update_index_daily():
    """更新index_daily到最新日期"""
    print("\n--- Updating index_daily ---")
    missing_dates = results['index_daily']['missing']
    if not missing_dates:
        print("  Already up to date")
        return 0
    
    total = 0
    for idx in INDICES:
        print(f"  Fetching {idx}...")
        try:
            for date in missing_dates:
                df = ds.get_index_daily(idx, start_date=date, end_date=date)
                if df is not None and not df.empty:
                    df = df.reset_index() if hasattr(df, 'reset_index') else df
                    if 'date' in df.columns:
                        for date_val in df['date'].unique():
                            date_str = str(date_val).split()[0] if hasattr(date_val, 'strftime') else str(date_val)
                            day_data = df[df['date'] == date_val]
                            MANAGER.upsert_write('index_daily', day_data, date_str)
                            total += len(day_data)
                            print(f"    Wrote {len(day_data)} rows for {date_str}")
        except Exception as e:
            print(f"  Error for {idx}: {e}")
    
    return total

def update_industry_daily():
    """更新industry_daily到最新日期"""
    print("\n--- Updating industry_daily ---")
    missing_dates = results['industry_daily']['missing']
    if not missing_dates:
        print("  Already up to date")
        return 0
    
    total = 0
    try:
        industries = ds.get_industry_list(level='sw_l1')
        if not industries:
            print("  No industries found")
            return 0
        
        print(f"  Found {len(industries)} industries")
        for industry in industries:
            print(f"  Fetching {industry}...")
            try:
                for date in missing_dates:
                    df = ds.get_industry_daily(industry, start_date=date, end_date=date)
                    if df is not None and not df.empty:
                        df = df.reset_index() if hasattr(df, 'reset_index') else df
                        if 'date' in df.columns:
                            for date_val in df['date'].unique():
                                date_str = str(date_val).split()[0] if hasattr(date_val, 'strftime') else str(date_val)
                                day_data = df[df['date'] == date_val]
                                MANAGER.upsert_write('industry_daily', day_data, date_str)
                                total += len(day_data)
            except Exception as e:
                print(f"  Error for {industry}: {e}")
    except Exception as e:
        print(f"  Error: {e}")
    
    return total

def update_market_spot():
    """更新market_spot到最新日期"""
    print("\n--- Updating market_spot ---")
    missing_dates = results['market_spot']['missing']
    if not missing_dates:
        print("  Already up to date")
        return 0
    
    total = 0
    for date in missing_dates:
        print(f"  Fetching for {date}...")
        try:
            df = ds.get_market_spot(date)
            if df is not None and not df.empty:
                MANAGER.upsert_write('market_spot', df, date)
                total += len(df)
                print(f"  Wrote {len(df)} rows for {date}")
            else:
                print(f"  No data for {date}")
        except Exception as e:
            print(f"  Error: {e}")
    
    return total

# ====== 执行更新 ======
update_funcs = [
    ('stock_valuation', update_stock_valuation),
    ('north_money', update_north_money),
    ('dragon_tiger', update_dragon_tiger),
    ('block_trade', update_block_trade),
    ('index_daily', update_index_daily),
    ('industry_daily', update_industry_daily),
    ('market_spot', update_market_spot),
]

update_results = {}
for name, func in update_funcs:
    try:
        count = func()
        update_results[name] = count
    except Exception as e:
        logger.error(f"Error updating {name}: {e}")
        update_results[name] = -1

# ====== 最终状态报告 ======
print("\n" + "="*60)
print("3. 更新后状态检查")
print("="*60)

print("\n日度表:")
for table in daily_tables.keys():
    latest, missing = print_table_status(table, TARGET_DATES)

print("\n季度表:")
for table in quarterly_tables.keys():
    latest, missing = print_table_status(table, quarterly_tables[table])

print("\n" + "="*60)
print("4. 更新统计")
print("="*60)
for name, count in update_results.items():
    status = f"{count} rows" if count >= 0 else "ERROR"
    print(f"  {name}: {status}")

print("\nDone!")
