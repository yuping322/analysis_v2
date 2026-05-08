#!/usr/bin/env python3
"""补充数据的脚本 - 使用AutoDataSource直接获取

步骤:
1. 清理bond_yield旧分区(1990-2000)
2. 重新获取bond_yield最新数据
3. 重新获取index_daily所有指数数据
4. 重新获取macro_indicator所有指标数据
5. 获取ah_premium数据
6. 重新获取industry_daily数据
"""

import sys
import os
import shutil
import pandas as pd
from datetime import datetime, timedelta

sys.path.insert(0, '/Users/fengzhi/Downloads/git2/analysis_v2')

from analysis_v2.data.router import AutoDataSource
from analysis_v2.data.eastmoney_adapter import EastMoneyDataSource
from analysis_v2.data_fetch.schemas import TABLES
from analysis_v2.core.store import StoreManager
from analysis_v2.core.config import INDICES

BASE_DIR = '/Users/fengzhi/Downloads/git2/analysis_v2/data_cache/market_data'
MANAGER = StoreManager(BASE_DIR, table_registry=TABLES)

def get_ds():
    return AutoDataSource()

def get_em_ds():
    return EastMoneyDataSource()

def fix_bond_yield():
    """修复bond_yield - 删除旧分区并重新获取"""
    print("\n=== Fixing bond_yield ===")
    table_dir = os.path.join(BASE_DIR, 'daily', 'bond_yield')

    # 删除1990-2000的旧分区
    partitions = sorted([d for d in os.listdir(table_dir) if d.startswith('date=')])
    old_partitions = [p for p in partitions if p < 'date=2000-01-01']
    print(f"  Deleting {len(old_partitions)} old partitions (before 2000)...")

    for p in old_partitions:
        pdir = os.path.join(table_dir, p)
        shutil.rmtree(pdir)

    print(f"  Deleted {len(old_partitions)} partitions")

    # 重新获取数据
    print("  Fetching fresh bond_yield data...")
    ds = get_ds()
    df = ds.get_bond_yield()
    if df is not None and not df.empty:
        if 'date' not in df.columns:
            df = df.reset_index()
        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date']).dt.date

        # 只保留需要的列
        keep_cols = ['date', 'yield_1y', 'yield_5y', 'yield_10y', 'yield_30y']
        existing_cols = [c for c in keep_cols if c in df.columns]
        df = df[existing_cols]

        # 按日期分区写入
        for date_val in df['date'].unique():
            date_str = str(date_val).split()[0]
            partition_dir = os.path.join(table_dir, f'date={date_str}')
            if not os.path.exists(partition_dir):
                os.makedirs(partition_dir, exist_ok=True)

            partition_data = df[df['date'] == date_val].copy()
            for col in keep_cols:
                if col not in partition_data.columns:
                    partition_data[col] = None
            partition_data = partition_data[keep_cols]

            file_path = os.path.join(partition_dir, 'data.parquet')
            partition_data.to_parquet(file_path, index=False)
            print(f"    Wrote {len(partition_data)} rows for {date_str}")

        print(f"  bond_yield fix complete: {len(df)} total rows")
    else:
        print("  No data returned from API")

def fix_index_daily():
    """修复index_daily - 获取所有指数数据"""
    print("\n=== Fixing index_daily ===")
    table_dir = os.path.join(BASE_DIR, 'daily', 'index_daily')

    start_date = '2023-01-01'
    end_date = '2026-05-08'

    ds = get_em_ds()  # 使用EastMoneyDataSource直接获取，绕过storage缓存

    for idx in INDICES:
        print(f"  Fetching {idx}...")
        try:
            df = ds.get_index_daily(idx, start_date=start_date, end_date=end_date)
            if df is not None and not df.empty:
                print(f"    Got {len(df)} rows")
                # 将date从index转为列（如果date不在columns中）
                if 'date' not in df.columns:
                    df = df.reset_index()
                # 添加index_code列
                df['index_code'] = idx
                # 确保有amount列（计算：close * volume）
                if 'amount' not in df.columns:
                    df['amount'] = (df['close'] * df['volume']).round(2)
                # 写入存储
                for date_val in df['date'].unique():
                    date_str = pd.Timestamp(date_val).strftime('%Y-%m-%d')
                    partition_dir = os.path.join(table_dir, f'date={date_str}')

                    # 读取现有数据
                    existing_file = os.path.join(partition_dir, 'data.parquet')
                    if os.path.exists(existing_file):
                        existing = pd.read_parquet(existing_file)
                        # 过滤掉这个index的旧数据
                        existing = existing[existing['index_code'] != idx]
                        # 合并新数据
                        new_data = df[df['date'] == date_val].copy()
                        combined = pd.concat([existing, new_data], ignore_index=True)
                    else:
                        os.makedirs(partition_dir, exist_ok=True)
                        combined = df[df['date'] == date_val].copy()

                    # 去重
                    combined = combined.drop_duplicates(subset=['index_code', 'date'], keep='last')
                    combined.to_parquet(existing_file, index=False)
                print(f"    Stored data for {idx}")
            else:
                print(f"    No data returned")
        except Exception as e:
            print(f"    Error: {e}")
            import traceback
            traceback.print_exc()

def fix_macro_indicator():
    """修复macro_indicator - 获取所有可用指标"""
    print("\n=== Fixing macro_indicator ===")

    ds = get_ds()
    indicators = ['shibor', 'cpi', 'ppi', 'pmi', 'm2']

    table_dir = os.path.join(BASE_DIR, 'daily', 'macro_indicator')

    for ind in indicators:
        print(f"  Fetching {ind}...")
        try:
            df = ds.get_macro_indicator(ind)
            if df is not None and not df.empty:
                df = df.reset_index()
                if 'date' in df.columns:
                    df['date'] = pd.to_datetime(df['date']).dt.date

                print(f"    Got {len(df)} rows, columns: {list(df.columns)[:5]}...")

                # 写入存储
                for date_val in df['date'].unique():
                    date_str = str(date_val).split()[0]
                    partition_dir = os.path.join(table_dir, f'date={date_str}')

                    existing_file = os.path.join(partition_dir, 'data.parquet')
                    if os.path.exists(existing_file):
                        existing = pd.read_parquet(existing_file)
                        existing = existing[existing['indicator'] != ind]
                        new_data = df[df['date'] == date_val].copy()
                        combined = pd.concat([existing, new_data], ignore_index=True)
                    else:
                        os.makedirs(partition_dir, exist_ok=True)
                        combined = df[df['date'] == date_val].copy()

                    combined = combined.drop_duplicates(subset=['date', 'indicator'], keep='last')
                    combined.to_parquet(existing_file, index=False)
                print(f"    Stored {ind}")
            else:
                print(f"    No data returned")
        except Exception as e:
            print(f"    Error: {e}")

def fix_ah_premium():
    """修复ah_premium"""
    print("\n=== Fixing ah_premium ===")

    ds = get_ds()

    # AH股票列表 - 常见的AH股票
    # 这里需要获取AH股票列表,先用一个示例
    ah_symbols = ['600036.SH', '600030.SH', '601318.SH', '600016.SH', '601328.SH',
                  '600837.SH', '601166.SH', '601398.SH', '601288.SH', '601988.SH']

    # 获取实际有AH溢价的股票列表
    print("  Fetching AH premium data...")
    all_data = []
    for sym in ah_symbols:
        try:
            df = ds.get_ah_premium(sym, count=100)
            if df is not None and not df.empty:
                all_data.append(df)
                print(f"    {sym}: {len(df)} rows")
        except Exception as e:
            print(f"    {sym}: Error - {e}")

    if all_data:
        combined = pd.concat(all_data, ignore_index=True)
        print(f"  Total AH premium rows: {len(combined)}")

        table_dir = os.path.join(BASE_DIR, 'daily', 'ah_premium')
        if not os.path.exists(table_dir):
            os.makedirs(table_dir, exist_ok=True)

        for date_val in combined['date'].unique():
            date_str = pd.Timestamp(date_val).strftime('%Y-%m-%d')
            partition_dir = os.path.join(table_dir, f'date={date_str}')

            existing_file = os.path.join(partition_dir, 'data.parquet')
            if os.path.exists(existing_file):
                existing = pd.read_parquet(existing_file)
                new_data = combined[combined['date'] == date_val].copy()
                combined_part = pd.concat([existing, new_data], ignore_index=True)
            else:
                os.makedirs(partition_dir, exist_ok=True)
                combined_part = combined[combined['date'] == date_val].copy()

            combined_part = combined_part.drop_duplicates(subset=['symbol', 'date'], keep='last')
            combined_part.to_parquet(existing_file, index=False)
        print(f"  AH premium fix complete")
    else:
        print("  No AH premium data returned")

def fix_industry_daily():
    """修复industry_daily"""
    print("\n=== Fixing industry_daily ===")

    ds = get_ds()

    try:
        industries = ds.get_industry_list(level='sw_l1')
        print(f"  Got {len(industries) if industries is not None else 0} industries")
    except Exception as e:
        print(f"  Error getting industry list: {e}")
        industries = []

    if not industries:
        print("  Skipping industry_daily fetch")
        return

    all_data = []
    for ind in industries[:10]:  # 先处理前10个
        try:
            df = ds.get_industry_daily(ind, count=100)
            if df is not None and not df.empty:
                all_data.append(df)
                print(f"    {ind}: {len(df)} rows")
        except Exception as e:
            print(f"    {ind}: Error - {e}")

    if all_data:
        combined = pd.concat(all_data, ignore_index=True)
        print(f"  Total industry_daily rows: {len(combined)}")

def main():
    print("="*50)
    print("Data Supplement Script")
    print("="*50)

    fix_bond_yield()
    fix_index_daily()
    fix_macro_indicator()
    fix_ah_premium()
    fix_industry_daily()

    print("\n=== Done ===")

if __name__ == '__main__':
    main()
