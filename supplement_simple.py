#!/usr/bin/env python3
"""补充缺失数据的脚本 - 简化版

策略:
1. 删除有问题的旧分区
2. 使用DataFetcher直接获取(带force=True)
"""

import sys
import os
import shutil
from datetime import datetime, timedelta

sys.path.insert(0, '/Users/fengzhi/Downloads/git2/analysis_v2')

from analysis_v2.data_fetch.fetcher import DataFetcher
from analysis_v2.core.config import INDICES

def get_symbols():
    """获取股票列表"""
    symbols_file = '/Users/fengzhi/Downloads/git2/analysis_v2/all_symbols.txt'
    if os.path.exists(symbols_file):
        with open(symbols_file) as f:
            return [line.strip() for line in f if line.strip()]
    return ['000001.SZ', '000002.SZ', '600000.SH']

def clear_stale_partitions():
    """清除有问题的旧分区"""
    base = '/Users/fengzhi/Downloads/git2/analysis_v2/data_cache/market_data/daily'

    # bond_yield: 删除1990-2000的旧分区
    bond_dir = os.path.join(base, 'bond_yield')
    if os.path.exists(bond_dir):
        partitions = sorted([d for d in os.listdir(bond_dir) if d.startswith('date=')])
        old = [p for p in partitions if p < 'date=2000-01-01']
        print(f"Deleting {len(old)} old bond_yield partitions (before 2000)...")
        for p in old:
            shutil.rmtree(os.path.join(bond_dir, p))
        print(f"Deleted {len(old)} partitions")

    # index_daily: 检查分区是否有所有指数
    index_dir = os.path.join(base, 'index_daily')
    if os.path.exists(index_dir):
        print(f"\nChecking index_daily partitions...")
        # 先不删除,让fetcher重新获取

    print("\nOld partitions cleared")

def main():
    symbols = get_symbols()
    yesterday = (datetime.now() - timedelta(days=1)).strftime('%Y-%m-%d')

    print("="*50)
    print("Data Supplement Script")
    print("="*50)

    # 清除旧分区
    clear_stale_partitions()

    # 创建fetcher
    fetcher = DataFetcher()

    # 使用DataFetcher补充数据
    tables = ['bond_yield', 'macro_indicator', 'index_daily', 'index_valuation']

    for table in tables:
        print(f"\n--- Fetching {table} ---")
        try:
            fetcher.fetch(
                symbols=symbols,
                start_date='2020-01-01',
                end_date=yesterday,
                tables=[table],
                force=True,
            )
            print(f"{table}: done")
        except Exception as e:
            print(f"{table}: failed - {e}")

    print("\n=== Done ===")

if __name__ == '__main__':
    main()
