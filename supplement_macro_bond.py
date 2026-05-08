#!/usr/bin/env python3
"""补充macro_indicator和bond_yield数据 (优化版)

功能:
1. macro_indicator: 补充gdp, usd_cny, foreign_trade, gold, crude_oil等指标
2. bond_yield: 使用akshare重新生成完整数据
"""

import sys
import os
import shutil
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

sys.path.insert(0, '/Users/fengzhi/Downloads/git2/analysis_v2')

import akshare as ak

BASE_DIR = '/Users/fengzhi/Downloads/git2/analysis_v2/data_cache/market_data'

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)

def write_partition(table_name, date_str, df):
    """写入分区数据"""
    table_dir = os.path.join(BASE_DIR, 'daily', table_name)
    partition_dir = os.path.join(table_dir, f'date={date_str}')
    ensure_dir(partition_dir)
    file_path = os.path.join(partition_dir, 'data.parquet')
    df.to_parquet(file_path, index=False)

# ============== Bond Yield ==============

def fix_bond_yield():
    """修复bond_yield数据"""
    print("\n" + "="*60)
    print("修复 bond_yield 数据")
    print("="*60)
    
    table_dir = os.path.join(BASE_DIR, 'daily', 'bond_yield')
    
    # 清空现有数据
    if os.path.exists(table_dir):
        shutil.rmtree(table_dir)
        print(f"  已清空旧数据目录")
    ensure_dir(table_dir)
    
    # 从akshare获取数据
    print("  正在从akshare获取bond_zh_us_rate数据...")
    df = ak.bond_zh_us_rate()
    
    if df is None or df.empty:
        print("  错误: 无法获取数据")
        return
    
    print(f"  获取到 {len(df)} 行原始数据")
    
    # 列名映射
    col_map = {
        "日期": "date",
        "中国国债收益率2年": "yield_cn_2y",
        "中国国债收益率5年": "yield_cn_5y", 
        "中国国债收益率10年": "yield_cn_10y",
        "中国国债收益率30年": "yield_cn_30y",
    }
    
    df = df.rename(columns=col_map)
    df['date'] = pd.to_datetime(df['date']).dt.date
    
    for col in ['yield_cn_2y', 'yield_cn_5y', 'yield_cn_10y', 'yield_cn_30y']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # 映射到schema要求的列名 (用2年期填充1年期)
    df['yield_1y'] = df['yield_cn_2y']
    df['yield_5y'] = df['yield_cn_5y']
    df['yield_10y'] = df['yield_cn_10y']
    df['yield_30y'] = df['yield_cn_30y']
    
    df = df[['date', 'yield_1y', 'yield_5y', 'yield_10y', 'yield_30y']]
    
    # 检查2023-2026年数据
    df['date_dt'] = pd.to_datetime(df['date'])
    recent_df = df[df['date_dt'] >= '2023-01-01']
    print(f"  2023年至今数据: {len(recent_df)} 行")
    print(f"  2023年至今有效数据(非NaN):")
    for col in ['yield_1y', 'yield_5y', 'yield_10y', 'yield_30y']:
        valid = recent_df[col].notna().sum()
        print(f"    {col}: {valid} 行有效")
    
    # 批量写入
    print("  正在写入数据...")
    for date_val in df['date'].unique():
        date_str = str(date_val)
        partition_data = df[df['date'] == date_val][['date', 'yield_1y', 'yield_5y', 'yield_10y', 'yield_30y']].copy()
        write_partition('bond_yield', date_str, partition_data)
    
    print(f"  写入完成: {len(df)} 行")
    print(f"  数据范围: {df['date'].min()} 至 {df['date'].max()}")

# ============== Macro Indicator ==============

def supplement_macro_indicator():
    """补充所有宏观指标"""
    print("\n" + "="*60)
    print("补充 macro_indicator 数据")
    print("="*60)
    
    results = {}
    
    # 1. Shibor (日度)
    print("\n  更新 shibor...")
    try:
        df = ak.macro_china_shibor_all()
        df = df.rename(columns={'日期': 'date', 'O/N-定价': 'value'})
        df['date'] = pd.to_datetime(df['date'], errors='coerce').dt.date
        df = df.dropna(subset=['date'])
        df['value'] = pd.to_numeric(df['value'], errors='coerce')
        df['indicator'] = 'shibor'
        df = df[['date', 'indicator', 'value']]
        for date_val in df['date'].unique():
            write_partition('macro_indicator', str(date_val), df[df['date'] == date_val])
        results['shibor'] = len(df)
        print(f"    写入 {len(df)} 行 (最新: {df['date'].max()})")
    except Exception as e:
        print(f"    错误: {e}")
        results['shibor'] = 0
    
    # 2. CPI (月度)
    print("\n  更新 cpi...")
    try:
        df = ak.macro_china_cpi()
        df = df.rename(columns={'月份': 'date', '全国-当月': 'value'})
        df['date'] = pd.to_datetime(df['date'], format='%Y年%m月份', errors='coerce').dt.date
        df = df.dropna(subset=['date'])
        df['value'] = pd.to_numeric(df['value'], errors='coerce')
        df['indicator'] = 'cpi'
        df = df[['date', 'indicator', 'value']]
        for date_val in df['date'].unique():
            write_partition('macro_indicator', str(date_val), df[df['date'] == date_val])
        results['cpi'] = len(df)
        print(f"    写入 {len(df)} 行 (最新: {df['date'].max()})")
    except Exception as e:
        print(f"    错误: {e}")
        results['cpi'] = 0
    
    # 3. PPI (月度)
    print("\n  更新 ppi...")
    try:
        df = ak.macro_china_ppi()
        df = df.rename(columns={'月份': 'date', '当月': 'value'})
        df['date'] = pd.to_datetime(df['date'], format='%Y年%m月份', errors='coerce').dt.date
        df = df.dropna(subset=['date'])
        df['value'] = pd.to_numeric(df['value'], errors='coerce')
        df['indicator'] = 'ppi'
        df = df[['date', 'indicator', 'value']]
        for date_val in df['date'].unique():
            write_partition('macro_indicator', str(date_val), df[df['date'] == date_val])
        results['ppi'] = len(df)
        print(f"    写入 {len(df)} 行 (最新: {df['date'].max()})")
    except Exception as e:
        print(f"    错误: {e}")
        results['ppi'] = 0
    
    # 4. PMI (月度)
    print("\n  更新 pmi...")
    try:
        df = ak.macro_china_pmi()
        df = df.rename(columns={'月份': 'date', '制造业-指数': 'value'})
        df['date'] = pd.to_datetime(df['date'], format='%Y年%m月份', errors='coerce').dt.date
        df = df.dropna(subset=['date'])
        df['value'] = pd.to_numeric(df['value'], errors='coerce')
        df['indicator'] = 'pmi'
        df = df[['date', 'indicator', 'value']]
        for date_val in df['date'].unique():
            write_partition('macro_indicator', str(date_val), df[df['date'] == date_val])
        results['pmi'] = len(df)
        print(f"    写入 {len(df)} 行 (最新: {df['date'].max()})")
    except Exception as e:
        print(f"    错误: {e}")
        results['pmi'] = 0
    
    # 5. M2 (月度)
    print("\n  更新 m2...")
    try:
        df = ak.macro_china_money_supply()
        df = df.rename(columns={'月份': 'date', '货币和准货币(M2)-数量(亿元)': 'value'})
        df['date'] = pd.to_datetime(df['date'], format='%Y年%m月份', errors='coerce').dt.date
        df = df.dropna(subset=['date'])
        df['value'] = pd.to_numeric(df['value'], errors='coerce')
        df['indicator'] = 'm2'
        df = df[['date', 'indicator', 'value']]
        for date_val in df['date'].unique():
            write_partition('macro_indicator', str(date_val), df[df['date'] == date_val])
        results['m2'] = len(df)
        print(f"    写入 {len(df)} 行 (最新: {df['date'].max()})")
    except Exception as e:
        print(f"    错误: {e}")
        results['m2'] = 0
    
    # 6. GDP (季度)
    print("\n  补充 gdp...")
    try:
        df = ak.macro_china_gdp()
        df = df.rename(columns={'季度': 'date', '国内生产总值-同比增长': 'value'})
        
        def parse_quarter(q_str):
            import re
            match = re.match(r'(\d{4})年第(\d)季度', q_str)
            if match:
                year = int(match.group(1))
                quarter = int(match.group(2))
                return pd.Timestamp(f'{year}-{quarter*3:02d}-01')
            match2 = re.match(r'(\d{4})年第1-(\d)季度', q_str)
            if match2:
                year = int(match2.group(1))
                quarter = int(match2.group(2))
                return pd.Timestamp(f'{year}-{quarter*3:02d}-01')
            return pd.NaT
        
        df['date'] = df['date'].apply(parse_quarter)
        df = df.dropna(subset=['date'])
        df['date'] = df['date'].dt.date
        df['value'] = pd.to_numeric(df['value'], errors='coerce')
        df['indicator'] = 'gdp'
        df = df[['date', 'indicator', 'value']]
        for date_val in df['date'].unique():
            write_partition('macro_indicator', str(date_val), df[df['date'] == date_val])
        results['gdp'] = len(df)
        print(f"    写入 {len(df)} 行 (最新: {df['date'].max()})")
    except Exception as e:
        print(f"    错误: {e}")
        results['gdp'] = 0
    
    # 7. USD/CNY (当前汇率)
    print("\n  补充 usd_cny...")
    try:
        df = ak.fx_spot_quote()
        usd_row = df[df['货币对'] == 'USD/CNY']
        if not usd_row.empty:
            today = datetime.now().date()
            rate = float(usd_row.iloc[0]['买报价'])
            df_out = pd.DataFrame({
                'date': [today],
                'indicator': ['usd_cny'],
                'value': [rate]
            })
            write_partition('macro_indicator', str(today), df_out)
            results['usd_cny'] = len(df_out)
            print(f"    写入 1 行 (汇率: {rate})")
        else:
            print("    未找到USD/CNY数据")
            results['usd_cny'] = 0
    except Exception as e:
        print(f"    错误: {e}")
        results['usd_cny'] = 0
    
    # 8. Foreign Trade (月度)
    print("\n  补充 foreign_trade...")
    try:
        df = ak.macro_china_trade_balance()
        df = df[df['商品'].str.contains('中国', na=False)]
        df = df.rename(columns={'日期': 'date', '今值': 'value'})
        df['date'] = pd.to_datetime(df['date'], errors='coerce').dt.date
        df = df.dropna(subset=['date'])
        df['value'] = pd.to_numeric(df['value'], errors='coerce')
        df['indicator'] = 'foreign_trade'
        df = df[['date', 'indicator', 'value']]
        for date_val in df['date'].unique():
            write_partition('macro_indicator', str(date_val), df[df['date'] == date_val])
        results['foreign_trade'] = len(df)
        print(f"    写入 {len(df)} 行 (最新: {df['date'].max()})")
    except Exception as e:
        print(f"    错误: {e}")
        results['foreign_trade'] = 0
    
    # 9. Gold (日度)
    print("\n  补充 gold...")
    try:
        df = ak.futures_foreign_hist(symbol='GC')
        df['date'] = pd.to_datetime(df['date']).dt.date
        df['value'] = pd.to_numeric(df['close'], errors='coerce')
        df['indicator'] = 'gold'
        df = df[['date', 'indicator', 'value']]
        for date_val in df['date'].unique():
            write_partition('macro_indicator', str(date_val), df[df['date'] == date_val])
        results['gold'] = len(df)
        print(f"    写入 {len(df)} 行 (最新: {df['date'].max()})")
    except Exception as e:
        print(f"    错误: {e}")
        results['gold'] = 0
    
    # 10. Crude Oil (日度)
    print("\n  补充 crude_oil...")
    try:
        df = ak.futures_foreign_hist(symbol='CL')
        df['date'] = pd.to_datetime(df['date']).dt.date
        df['value'] = pd.to_numeric(df['close'], errors='coerce')
        df['indicator'] = 'crude_oil'
        df = df[['date', 'indicator', 'value']]
        for date_val in df['date'].unique():
            write_partition('macro_indicator', str(date_val), df[df['date'] == date_val])
        results['crude_oil'] = len(df)
        print(f"    写入 {len(df)} 行 (最新: {df['date'].max()})")
    except Exception as e:
        print(f"    错误: {e}")
        results['crude_oil'] = 0
    
    # 汇总
    print("\n" + "-"*40)
    print("  补充结果汇总:")
    total = 0
    for k, v in results.items():
        print(f"    {k}: {v} 行")
        total += v
    print(f"    总计: {total} 行")
    
    # 检查最新日期
    table_dir = os.path.join(BASE_DIR, 'daily', 'macro_indicator')
    partitions = sorted([d for d in os.listdir(table_dir) if d.startswith('date=')])
    if partitions:
        latest = partitions[-1]
        print(f"\n  最新分区: {latest}")
        test_file = os.path.join(table_dir, latest, 'data.parquet')
        if os.path.exists(test_file):
            df = pd.read_parquet(test_file)
            print(f"  该分区指标: {df['indicator'].unique().tolist()}")

# ============== Main ==============

def main():
    print("="*60)
    print("数据补充脚本")
    print(f"当前时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*60)
    
    fix_bond_yield()
    supplement_macro_indicator()
    
    print("\n" + "="*60)
    print("数据补充完成")
    print("="*60)

if __name__ == '__main__':
    main()
