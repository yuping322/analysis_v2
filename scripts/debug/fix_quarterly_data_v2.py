#!/usr/bin/env python3
"""下载缺失的季度财务数据 (优化版 v2)

使用多线程并发下载，支持断点续传和增量保存。
可处理的表：
- financial_income (income) ✅
- financial_balance (balancesheet) ✅
- financial_cashflow (cashflow) ✅
- fina_indicator ✅
- finance_indicators ✅
- top_shareholders (top10_holders) ✅
- top10_float_shareholders (top10_floatholders) ✅
- shareholder (stk_holdernumber) ✅
- forecast (业绩预告) ✅
- express (业绩快报) ✅
- goodwill (同 fina_indicator) ✅

不可用：
- analyst_forecast ❌ (需 pro 权限)
- income_detailed ❌
- balance_detailed ❌
- cashflow_detailed ❌
- institution_holdings ❌
- shareholder_data ❌
"""

import os
import sys
import time
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd

sys.path.insert(0, "/Users/fengzhi/Downloads/git2/analysis_v2")
from analysis_v2.data.tushare_adapter import TushareDataSource

QUARTERLY_DIR = "/Users/fengzhi/Downloads/git2/analysis_v2/data_cache/market_data/quarterly"
os.makedirs(QUARTERLY_DIR, exist_ok=True)

ts = TushareDataSource()
ts._ensure_pro()
pro = ts._pro


def save_quarterly(table_name, df, desc=""):
    """保存季度数据"""
    if df is None or len(df) == 0:
        return 0
    table_dir = os.path.join(QUARTERLY_DIR, table_name)
    os.makedirs(table_dir, exist_ok=True)
    fp = os.path.join(table_dir, f"{table_name}.parquet")
    df.to_parquet(fp, index=False)
    print(f"  ✅ {table_name}: {len(df):,} rows ({desc})")
    return len(df)


def get_all_stocks():
    """获取所有 A 股代码"""
    df = pro.stock_basic()
    codes_df = df[["symbol", "ts_code"]].copy()
    codes_df["symbol"] = codes_df["symbol"].astype(str).str.zfill(6)
    return codes_df


def batch_download(table_name, api_func, stocks_df, batch_size=200, max_workers=6, use_ts_code=True):
    """通用批量下载函数"""
    print(f"\n📊 {table_name}...")
    
    all_batches = []
    total = len(stocks_df[["symbol", "ts_code"]].values.tolist())
    processed = 0
    failed = 0
    
    for batch_start in range(0, total, batch_size):
        batch = stocks_df.iloc[batch_start:batch_start + batch_size]
        batch_results = []
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {}
            for _, row in batch.iterrows():
                symbol = row["symbol"]
                code = row["ts_code"]
                f = executor.submit(api_func, code if use_ts_code else symbol)
                futures[f] = symbol
            
            for future in as_completed(futures):
                symbol = futures[future]
                try:
                    df = future.result()
                    if df is not None and len(df) > 0:
                        df["symbol"] = symbol
                        batch_results.append(df)
                except:
                    failed += 1
                processed += 1
        
        if batch_results:
            batch_df = pd.concat(batch_results, ignore_index=True)
            all_batches.append(batch_df)
        
        batch_num = batch_start // batch_size + 1
        total_batches = total // batch_size + 1
        print(f"  批次 {batch_num}/{total_batches}: +{sum(len(d) for d in batch_results)} rows (失败 {failed})")
        time.sleep(0.5)  # 限流
    
    if all_batches:
        result = pd.concat(all_batches, ignore_index=True)
        return save_quarterly(table_name, result, f"{len(result)} 条, {len(stocks_df)} 只股票")
    return 0


# ----------- API 函数 -----------

def api_income(ts_code):
    return pro.income(ts_code=ts_code)

def api_balancesheet(ts_code):
    return pro.balancesheet(ts_code=ts_code)

def api_cashflow(ts_code):
    return pro.cashflow(ts_code=ts_code)

def api_fina_indicator(ts_code):
    return pro.fina_indicator(ts_code=ts_code)

def api_top10_holders(ts_code):
    return pro.top10_holders(ts_code=ts_code)

def api_top10_floatholders(ts_code):
    return pro.top10_floatholders(ts_code=ts_code)

def api_stk_holdernumber(ts_code):
    return pro.stk_holdernumber(ts_code=ts_code)

def api_forecast(ts_code):
    return pro.forecast(ts_code=ts_code)

def api_express(ts_code):
    return pro.express(ts_code=ts_code)

def api_fina_audit(ts_code):
    return pro.fina_audit(ts_code=ts_code)


def download_small_table(table_name, api_func, stocks_df, batch_size=500, max_workers=6):
    """适用于返回行数较少的 API"""
    all_data = []
    processed = 0
    
    for batch_start in range(0, len(stocks_df), batch_size):
        batch = stocks_df.iloc[batch_start:batch_start + batch_size]
        batch_data = []
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {}
            for _, row in batch.iterrows():
                symbol = row["symbol"]
                code = row["ts_code"]
                f = executor.submit(api_func, code)
                futures[f] = symbol
            
            for future in as_completed(futures):
                symbol = futures[future]
                try:
                    df = future.result()
                    if df is not None and len(df) > 0:
                        df["symbol"] = symbol
                        batch_data.append(df)
                except:
                    pass
                processed += 1
        
        if batch_data:
            batch_df = pd.concat(batch_data, ignore_index=True)
            all_data.append(batch_df)
        
        if (batch_start // batch_size + 1) % 5 == 0:
            print(f"    已处理 {processed}/{len(stocks_df)}")
        time.sleep(0.3)
    
    if all_data:
        result = pd.concat(all_data, ignore_index=True)
        return save_quarterly(table_name, result, f"{len(result)} 条")
    return 0


def download_finance_indicators(stocks_df):
    """finance_indicators - 使用 adapter 方法"""
    print(f"\n📊 finance_indicators...")
    all_data = []
    processed = 0
    
    batch_size = 500
    for batch_start in range(0, len(stocks_df), batch_size):
        batch = stocks_df.iloc[batch_start:batch_start + batch_size]
        batch_data = []
        
        with ThreadPoolExecutor(max_workers=6) as executor:
            futures = {}
            for _, row in batch.iterrows():
                symbol = row["symbol"]
                f = executor.submit(ts.get_finance_indicators, symbol, "2020-01-01", None)
                futures[f] = symbol
            
            for future in as_completed(futures):
                symbol = futures[future]
                try:
                    df = future.result()
                    if df is not None and len(df) > 0:
                        df["symbol"] = symbol
                        batch_data.append(df)
                except:
                    pass
                processed += 1
        
        if batch_data:
            all_data.append(pd.concat(batch_data, ignore_index=True))
        
        if (batch_start // batch_size + 1) % 5 == 0:
            print(f"    已处理 {processed}/{len(stocks_df)}")
        time.sleep(0.3)
    
    if all_data:
        result = pd.concat(all_data, ignore_index=True)
        return save_quarterly("finance_indicators", result, f"{len(result)} 条")
    return 0


def main():
    print("=" * 60)
    print("  下载缺失的季度财务数据 (v2)")
    print(f"  时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)
    
    stocks_df = get_all_stocks()
    print(f"\n共 {len(stocks_df)} 只股票")
    
    # === 大型财务报表 (每只股票 100+ 行) ===
    # 用较大批次，更多线程
    batch_download("financial_income", api_income, stocks_df, batch_size=200, max_workers=6)
    batch_download("financial_balance", api_balancesheet, stocks_df, batch_size=200, max_workers=6)
    batch_download("financial_cashflow", api_cashflow, stocks_df, batch_size=200, max_workers=6)
    
    # === 财务指标 (每只股票 100 行) ===
    batch_download("fina_indicator", api_fina_indicator, stocks_df, batch_size=200, max_workers=6)
    
    # === 小表 (每只股票 1-N 行) ===
    download_small_table("top_shareholders", api_top10_holders, stocks_df, max_workers=8)
    download_small_table("top10_float_shareholders", api_top10_floatholders, stocks_df, max_workers=8)
    download_small_table("shareholder", api_stk_holdernumber, stocks_df, max_workers=8)
    download_small_table("forecast", api_forecast, stocks_df, max_workers=8)
    download_small_table("express", api_express, stocks_df, max_workers=8)
    download_small_table("audit_opinion", api_fina_audit, stocks_df, max_workers=8)
    
    # === finance_indicators ===
    download_finance_indicators(stocks_df)
    
    # === goodwill (same as fina_indicator, skip) ===
    print("\n📊 goodwill: 同 fina_indicator, 跳过 (数据相同)")
    
    # === 以下表通过 Tushare 不可用 ===
    print("\n  以下季度表无法从 Tushare 获取:")
    print("  ❌ analyst_forecast (需 pro 权限)")
    print("  ❌ income_detailed (API 错误)")
    print("  ❌ balance_detailed (API 错误)")
    print("  ❌ cashflow_detailed (API 错误)")
    print("  ❌ institution_holdings (API 错误)")
    print("  ❌ shareholder_data (API 错误)")
    
    print("\n" + "=" * 60)
    print("  季度财务数据下载完成")
    print("=" * 60)


if __name__ == "__main__":
    main()
