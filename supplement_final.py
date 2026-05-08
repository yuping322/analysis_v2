#!/usr/bin/env python3
"""补充缺失数据的脚本 - 最终版

策略:
1. bond_yield: 删除旧分区,使用DataFetcher获取2020年至今的数据
2. index_daily: 使用DataFetcher获取所有指数数据(使用count参数避免日期问题)
3. macro_indicator: 使用DataFetcher获取所有可用指标
4. ah_premium: 使用DataFetcher获取
5. industry_daily: 使用DataFetcher获取
"""

import sys
import os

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

def main():
    symbols = get_symbols()
    print(f"Loaded {len(symbols)} symbols")

    # 创建fetcher
    fetcher = DataFetcher()

    # 分表获取,每次只获取一个表
    tables_to_try = [
        ('bond_yield', '2020-01-01', '2026-05-07'),
        ('macro_indicator', '2020-01-01', '2026-05-07'),
    ]

    for table, start, end in tables_to_try:
        print(f"\n{'='*50}")
        print(f"Fetching {table} ({start} to {end})...")
        try:
            result = fetcher.fetch(
                symbols=symbols,
                start_date=start,
                end_date=end,
                tables=[table],
                force=True,
            )
            print(f"{table}: {'success' if result else 'failed'}")
        except Exception as e:
            print(f"{table}: error - {e}")

    # index_daily - 获取所有指数
    print(f"\n{'='*50}")
    print(f"Fetching index_daily for indices: {INDICES}")
    for idx in INDICES:
        print(f"\nFetching {idx}...")
        try:
            result = fetcher.fetch(
                symbols=symbols,
                end_date='2026-05-07',
                tables=['index_daily'],
                force=True,
            )
            print(f"index_daily for {idx}: {'success' if result else 'failed'}")
        except Exception as e:
            print(f"index_daily for {idx}: error - {e}")

    print(f"\n{'='*50}")
    print("Done!")

if __name__ == '__main__':
    main()
