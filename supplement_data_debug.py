#!/usr/bin/env python3
"""补充缺失数据的脚本 - 修复版

问题分析:
1. bond_yield: 存储只有1990-1995数据(全NaN), 需要删除并重新获取
2. index_daily: 只有000300.SH, 需要获取所有4个指数
3. macro_indicator: 只有4个指标,需要补充完整
4. industry_daily: industry_name为NaN
5. ah_premium: 目录不存在,需要创建

解决方案:
- 删除有问题的分区
- 使用EastMoney直接获取最新数据
"""

import sys
import os
import shutil
import pandas as pd
from datetime import datetime, timedelta

sys.path.insert(0, '/Users/fengzhi/Downloads/git2/analysis_v2')

from analysis_v2.data.eastmoney_adapter import EastMoneyDataSource
from analysis_v2.data_fetch.schemas import TABLES
from analysis_v2.core.store import StoreManager

BASE_DIR = '/Users/fengzhi/Downloads/git2/analysis_v2/data_cache/market_data'
MANAGER = StoreManager(BASE_DIR, table_registry=TABLES)

def get_ds():
    return EastMoneyDataSource()

def clear_and_recreate_partition(table_name, partition_dir):
    """删除并重建分区"""
    if os.path.exists(partition_dir):
        shutil.rmtree(partition_dir)
        print(f"  Deleted: {partition_dir}")
    os.makedirs(partition_dir, exist_ok=True)

def check_and_fix_bond_yield():
    """修复bond_yield数据"""
    print("\n=== Fixing bond_yield ===")
    table_dir = os.path.join(BASE_DIR, 'daily', 'bond_yield')

    # 检查最新分区
    partitions = sorted([d for d in os.listdir(table_dir) if d.startswith('date=')])
    if partitions:
        latest = partitions[-1]
        print(f"  Latest partition: {latest}")
        print(f"  Total partitions: {len(partitions)}")

    # 检查数据内容
    test_file = os.path.join(table_dir, partitions[-1], 'data.parquet')
    if os.path.exists(test_file):
        df = pd.read_parquet(test_file)
        print(f"  Sample data:\n{df.head()}")

    # 策略: 删除1990-2000的旧分区,保留2000年之后的数据
    # 但实际上akshare返回的数据从1990年开始且yield字段全为NaN
    # 真正有用的数据从2000年左右开始
    need_delete = [p for p in partitions if p < 'date=2000-01-01']
    print(f"  Partitions to delete (before 2000): {len(need_delete)}")

    for p in need_delete:
        pdir = os.path.join(table_dir, p)
        shutil.rmtree(pdir)

    print(f"  Deleted {len(need_delete)} old partitions")

def check_and_fix_index_daily():
    """修复index_daily数据"""
    print("\n=== Fixing index_daily ===")
    from analysis_v2.core.config import INDICES
    print(f"  Expected indices: {INDICES}")

    ds = get_ds()
    table_dir = os.path.join(BASE_DIR, 'daily', 'index_daily')

    # 检查现有分区
    partitions = sorted([d for d in os.listdir(table_dir) if d.startswith('date=')])
    print(f"  Total partitions: {len(partitions)}")

    # 检查最新分区的数据
    if partitions:
        latest = partitions[-1]
        test_dir = os.path.join(table_dir, latest)
        files = [f for f in os.listdir(test_dir) if f.endswith('.parquet')]
        if files:
            df = pd.read_parquet(os.path.join(test_dir, files[0]))
            print(f"  Latest partition ({latest}) has {len(df)} rows")
            if 'index_code' in df.columns:
                print(f"  Indices in partition: {df['index_code'].unique().tolist()}")
            else:
                print(f"  Columns: {list(df.columns)}")

    # 获取所有指数的数据
    yesterday = (datetime.now() - timedelta(days=1)).strftime('%Y-%m-%d')
    count = 400  # 约2年的交易日数据

    for idx in INDICES:
        print(f"  Fetching {idx}...")
        try:
            df = ds.get_index_daily(idx, end_date=yesterday, count=count)
            if df is not None and not df.empty:
                print(f"    Got {len(df)} rows, indices: {df['index_code'].unique().tolist() if 'index_code' in df.columns else 'N/A'}")
        except Exception as e:
            print(f"    Error: {e}")

def check_and_fix_macro_indicator():
    """修复macro_indicator数据"""
    print("\n=== Fixing macro_indicator ===")

    ds = get_ds()
    table_dir = os.path.join(BASE_DIR, 'daily', 'macro_indicator')

    # 检查现有数据
    partitions = sorted([d for d in os.listdir(table_dir) if d.startswith('date=')])
    if partitions:
        latest = partitions[-1]
        test_file = os.path.join(table_dir, latest, 'data.parquet')
        if os.path.exists(test_file):
            df = pd.read_parquet(test_file)
            print(f"  Latest partition ({latest}) has {len(df)} rows")
            if 'indicator' in df.columns:
                print(f"  Indicators: {df['indicator'].unique().tolist()}")

    # 测试获取各个指标
    indicators = ['shibor', 'cpi', 'ppi', 'pmi', 'm2', 'gdp', 'usd_cny', 'foreign_trade', 'gold', 'crude_oil']
    for ind in indicators:
        try:
            df = ds.get_macro_indicator(ind)
            if df is not None and not df.empty:
                print(f"  {ind}: {len(df)} rows, columns: {list(df.columns)[:5]}...")
            else:
                print(f"  {ind}: No data returned")
        except Exception as e:
            print(f"  {ind}: Error - {e}")

def check_and_fix_ah_premium():
    """检查ah_premium数据"""
    print("\n=== Checking ah_premium ===")
    table_dir = os.path.join(BASE_DIR, 'daily', 'ah_premium')

    if not os.path.exists(table_dir):
        print(f"  Directory does not exist: {table_dir}")
        print("  Need to fetch ah_premium data")
    else:
        partitions = [d for d in os.listdir(table_dir) if d.startswith('date=')]
        print(f"  Partitions: {partitions}")

def check_and_fix_industry_daily():
    """检查industry_daily数据"""
    print("\n=== Checking industry_daily ===")
    table_dir = os.path.join(BASE_DIR, 'daily', 'industry_daily')

    partitions = sorted([d for d in os.listdir(table_dir) if d.startswith('date=')])[-5:]
    for p in partitions:
        test_file = os.path.join(table_dir, p, 'data.parquet')
        if os.path.exists(test_file):
            df = pd.read_parquet(test_file)
            print(f"  {p}: {len(df)} rows")
            if 'industry_name' in df.columns:
                nan_count = df['industry_name'].isna().sum()
                print(f"    industry_name NaN: {nan_count}/{len(df)}")

def main():
    print("Data Supplement Fix Script")
    print("="*50)

    check_and_fix_bond_yield()
    check_and_fix_index_daily()
    check_and_fix_macro_indicator()
    check_and_fix_ah_premium()
    check_and_fix_industry_daily()

    print("\n=== Summary ===")
    print("1. bond_yield: Delete old partitions before 2000 (they have NaN values)")
    print("2. index_daily: Need to fetch all 4 indices")
    print("3. macro_indicator: Need to verify all indicators are available")
    print("4. ah_premium: Need to create directory and fetch data")
    print("5. industry_daily: Need to fix industry_name column")

if __name__ == '__main__':
    main()
