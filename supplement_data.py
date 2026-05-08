#!/usr/bin/env python3
"""补充缺失数据的脚本

目标表:
1. ah_premium - AH溢价数据
2. macro_indicator - 宏观指标数据
3. index_daily - 指数日线数据
4. index_valuation - 指数估值数据
5. industry_daily - 行业日度数据
6. bond_yield - 债券收益率数据
"""

import sys
import os
sys.path.insert(0, '/Users/fengzhi/Downloads/git2/analysis_v2')

from datetime import datetime, timedelta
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
    fetcher = DataFetcher()
    symbols = get_symbols()
    print(f"Loaded {len(symbols)} symbols")

    yesterday = (datetime.now() - timedelta(days=1)).strftime('%Y-%m-%d')
    today = datetime.now().strftime('%Y-%m-%d')

    tables_to_fetch = [
        'ah_premium',
        'macro_indicator',
        'index_daily',
        'index_valuation',
        'industry_daily',
        'bond_yield',
    ]

    print(f"\n=== 补充数据 ===")
    print(f"日期范围: 2020-01-01 to {yesterday}")

    for table in tables_to_fetch:
        print(f"\n--- Fetching {table} ---")
        try:
            if table == 'index_daily':
                fetcher.fetch(
                    symbols=symbols,
                    start_date='2020-01-01',
                    end_date=yesterday,
                    tables=[table],
                    force=True,
                )
            elif table == 'index_valuation':
                fetcher.fetch(
                    symbols=symbols,
                    start_date='2020-01-01',
                    end_date=yesterday,
                    tables=[table],
                    force=True,
                )
            elif table == 'macro_indicator':
                fetcher.fetch(
                    symbols=symbols,
                    start_date='2020-01-01',
                    end_date=yesterday,
                    tables=[table],
                    force=True,
                )
            elif table == 'bond_yield':
                fetcher.fetch(
                    symbols=symbols,
                    start_date='2020-01-01',
                    end_date=yesterday,
                    tables=[table],
                    force=True,
                )
            elif table == 'industry_daily':
                fetcher.fetch(
                    symbols=symbols,
                    start_date='2020-01-01',
                    end_date=yesterday,
                    tables=[table],
                    force=True,
                )
            elif table == 'ah_premium':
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

    print("\n=== 完成 ===")

if __name__ == '__main__':
    main()
