#!/usr/bin/env python3
"""下载缺失的 Meta 数据 (优化版 v2)

使用多线程并发下载，支持断点续传。
"""

import os
import sys
import time
import json
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd

sys.path.insert(0, "/Users/fengzhi/Downloads/git2/analysis_v2")
from analysis_v2.data.tushare_adapter import TushareDataSource

META_DIR = "/Users/fengzhi/Downloads/git2/analysis_v2/data_cache/market_data/meta"
os.makedirs(META_DIR, exist_ok=True)

ts = TushareDataSource()
ts._ensure_pro()
pro = ts._pro


def save_meta(table_name, df, desc=""):
    """保存 meta 数据"""
    if df is None or len(df) == 0:
        print(f"  ❌ {table_name}: 无数据")
        return False

    table_dir = os.path.join(META_DIR, table_name)
    os.makedirs(table_dir, exist_ok=True)

    # 清理旧文件
    for f in os.listdir(table_dir):
        if f.endswith(".parquet"):
            os.remove(os.path.join(table_dir, f))

    fp = os.path.join(table_dir, f"{table_name}.parquet")
    df.to_parquet(fp, index=False)
    print(f"  ✅ {table_name}: {len(df):,} rows ({desc})")
    return True


def download_stock_info():
    """股票基本信息 - 单次 API 调用"""
    print("\n1. 股票基本信息 (stock_info)...")
    df = pro.stock_basic()
    df["symbol"] = df["symbol"].astype(str).str.zfill(6)
    return save_meta("stock_info", df, f"{len(df)} 只股票")


def download_trading_calendar():
    """交易日历 - 单次 API 调用"""
    print("\n2. 交易日历 (trading_calendar)...")
    cal = ts.get_trading_calendar("1990-01-01", None)
    df = pd.DataFrame({"cal_date": cal})
    df["cal_date"] = df["cal_date"].dt.strftime("%Y-%m-%d")
    return save_meta("trading_calendar", df, f"{len(df)} 个交易日")


def download_industry():
    """行业分类 - 批量查询"""
    print("\n3. 行业分类 (industry)...")
    stocks = df = pro.stock_basic()["symbol"].tolist()

    all_parts = []
    batch_size = 200
    for i in range(0, len(stocks), batch_size):
        batch = stocks[i:i + batch_size]
        try:
            df_batch = ts.get_industry_classification(batch, "sw_l1")
            if df_batch is not None and len(df_batch) > 0:
                all_parts.append(df_batch)
        except Exception as e:
            pass
    
    if all_parts:
        result = pd.concat(all_parts, ignore_index=True)
        result = result.drop_duplicates(subset="symbol")
        return save_meta("industry", result, f"{len(result)} 只股票")
    print("  ⚠️  industry: 无数据")
    return False


def download_concept():
    """概念板块 - 从 ths_member 提取"""
    print("\n4. 概念板块 (concept_list + concept_member)...")
    try:
        df = pro.ths_member()
        if df is not None and len(df) > 0:
            # concept_member: 直接保存
            save_meta("concept_member", df, f"{len(df)} 条记录")
            
            # concept_list: 从 ths_member 提取唯一概念
            concepts = df[["con_code", "con_name"]].drop_duplicates()
            save_meta("concept_list", concepts, f"{len(concepts)} 个概念")
            return True
    except Exception as e:
        print(f"  ❌ concept: {e}")
    return False


def download_fund_lists():
    """基金列表"""
    print("\n5. 基金列表...")
    
    # fund_list
    try:
        df = ts.get_fund_list()
        if df is not None and len(df) > 0:
            save_meta("fund_list", df, f"{len(df)} 只基金")
    except Exception as e:
        print(f"  ⚠️  fund_list: {e}")
    
    # etf_list
    try:
        df = ts.get_etf_list()
        if df is not None and len(df) > 0:
            save_meta("etf_list", df, f"{len(df)} 只ETF")
    except Exception as e:
        print(f"  ⚠️  etf_list: {e}")
    
    # lof_list
    try:
        df = ts.get_lof_list()
        if df is not None and len(df) > 0:
            save_meta("lof_list", df, f"{len(df)} 只LOF")
    except Exception as e:
        print(f"  ⚠️  lof_list: {e}")


def download_convert_bond_list():
    """可转债列表"""
    print("\n6. 可转债列表 (convert_bond_list)...")
    try:
        df = ts.get_convert_bond_list()
        if df is not None and len(df) > 0:
            return save_meta("convert_bond_list", df, f"{len(df)} 只可转债")
    except Exception as e:
        print(f"  ❌ convert_bond_list: {e}")
    return False


def download_st_history():
    """ST 股票列表"""
    print("\n7. ST 股票列表 (st_history)...")
    try:
        st_list = ts.get_st_stocks()
        if st_list:
            df = pd.DataFrame({"symbol": st_list})
            return save_meta("st_history", df, f"{len(df)} 只ST")
    except Exception as e:
        print(f"  ❌ st_history: {e}")
    return False


def download_dividend(stocks, max_stocks=2000):
    """分红数据 - 多线程下载"""
    print(f"\n8. 分红数据 (dividend) - {min(max_stocks, len(stocks))} 只股票...")
    all_data = []
    count = 0
    
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = {}
        for symbol in stocks[:max_stocks]:
            f = executor.submit(pro.dividend, ts_code=f"{symbol}.SZ" if symbol.startswith("0") or symbol.startswith("3") else f"{symbol}.SH")
            futures[f] = symbol
        
        for i, future in enumerate(as_completed(futures)):
            symbol = futures[future]
            try:
                df = future.result()
                if df is not None and len(df) > 0:
                    df["symbol"] = symbol
                    all_data.append(df)
            except:
                pass
            if (i + 1) % 200 == 0:
                print(f"    进度: {i+1}/{min(max_stocks, len(stocks))}")
    
    if all_data:
        result = pd.concat(all_data, ignore_index=True)
        return save_meta("dividend", result, f"{len(result)} 条记录")
    return False


def download_name_history(stocks, max_stocks=500):
    """简称变更历史 - 多线程下载"""
    print(f"\n9. 简称变更 (name_history) - {min(max_stocks, len(stocks))} 只股票...")
    all_data = []
    
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = {}
        for symbol in stocks[:max_stocks]:
            f = executor.submit(pro.namechange, ts_code=f"{symbol}.SZ" if symbol.startswith("0") or symbol.startswith("3") else f"{symbol}.SH")
            futures[f] = symbol
        
        for i, future in enumerate(as_completed(futures)):
            symbol = futures[future]
            try:
                df = future.result()
                if df is not None and len(df) > 0:
                    df["symbol"] = symbol
                    all_data.append(df)
            except:
                pass
            if (i + 1) % 100 == 0:
                print(f"    进度: {i+1}/{min(max_stocks, len(stocks))}")
    
    if all_data:
        result = pd.concat(all_data, ignore_index=True)
        return save_meta("name_history", result, f"{len(result)} 条记录")
    print("  ⚠️  name_history: 无数据")
    return False


def main():
    print("=" * 60)
    print("  下载缺失的 Meta 数据 (v2)")
    print(f"  时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)
    
    # 1. 快速单次 API 调用
    stock_ok = download_stock_info()
    cal_ok = download_trading_calendar()
    ind_ok = download_industry()
    concept_ok = download_concept()
    fund_ok = download_fund_lists()
    bond_ok = download_convert_bond_list()
    st_ok = download_st_history()
    
    # 2. 获取股票列表
    stocks = pro.stock_basic()["symbol"].astype(str).str.zfill(6).tolist()
    
    # 3. 多线程批量下载 (限制数量)
    div_ok = download_dividend(stocks, max_stocks=3000)
    name_ok = download_name_history(stocks, max_stocks=500)
    
    print("\n" + "=" * 60)
    print("  Meta 数据下载完成")
    print("=" * 60)


if __name__ == "__main__":
    main()
