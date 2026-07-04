#!/usr/bin/env python3
"""下载缺失的季度财务数据到 data_cache/market_data/quarterly/

下载的表（14个）：
- financial_income: 利润表
- financial_balance: 资产负债表
- financial_cashflow: 现金流量表
- fina_indicator: 财务指标
- finance_indicators: 财务指标（详细）
- income_detailed: 收入明细
- balance_detailed: 资产负债明细
- cashflow_detailed: 现金流明细
- analyst_forecast: 分析师预测
- goodwill: 商誉数据
- institution_holdings: 机构持仓
- shareholder: 股东信息
- top10_float_shareholders: 前十大流通股东
- top_shareholders: 前十大股东

使用 tushare 批量下载，分批处理所有 A 股。
"""

import os
import sys
import time
import traceback
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd

sys.path.insert(0, "/Users/fengzhi/Downloads/git2/analysis_v2")
from analysis_v2.data.tushare_adapter import TushareDataSource

MARKET_DATA_DIR = "/Users/fengzhi/Downloads/git2/analysis_v2/data_cache/market_data"
QUARTERLY_DIR = os.path.join(MARKET_DATA_DIR, "quarterly")

ts = TushareDataSource()


def save_quarterly(table_name, df, desc=""):
    """保存季度数据"""
    if df is None or len(df) == 0:
        return 0

    table_dir = os.path.join(QUARTERLY_DIR, table_name)
    os.makedirs(table_dir, exist_ok=True)

    # 保存
    fp = os.path.join(table_dir, f"{table_name}.parquet")
    df.to_parquet(fp, index=False)
    print(f"  ✅ {table_name}: {len(df)} rows ({desc})")
    return len(df)


def get_all_stocks():
    """获取所有 A 股股票代码"""
    pro = ts._pro
    df = pro.stock_basic()
    return df["symbol"].astype(str).str.zfill(6).tolist()


def batch_download_financial(table_name, financial_table_name, stocks, batch_size=200, max_workers=4):
    """批量下载财务报表（income/balance/cashflow）"""
    print(f"\n📊 {table_name}...")
    
    all_data = []
    total_batches = len(stocks) // batch_size + 1
    
    for batch_idx in range(0, len(stocks), batch_size):
        batch = stocks[batch_idx:batch_idx + batch_size]
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(ts.get_financial, symbol, financial_table_name, "quarterly"): symbol for symbol in batch}
            
            for future in as_completed(futures):
                symbol = futures[future]
                try:
                    df = future.result()
                    if df is not None and len(df) > 0:
                        df["symbol"] = symbol
                        all_data.append(df)
                except Exception as e:
                    pass
        
        batch_num = batch_idx // batch_size + 1
        if (batch_num) % 5 == 0 or batch_num >= total_batches - 1:
            print(f"  进度: {batch_num}/{total_batches} (已收集 {sum(len(d) for d in all_data)} 条)")
        time.sleep(0.2)
    
    if all_data:
        result = pd.concat(all_data, ignore_index=True)
        result = result.drop_duplicates(subset=["symbol", "end_date"] if "end_date" in result.columns else None, keep="last")
        return save_quarterly(table_name, result, f"{len(result)} records")
    return 0


def download_financial_income(stocks):
    return batch_download_financial("financial_income", "income", stocks)

def download_financial_balance(stocks):
    return batch_download_financial("financial_balance", "balancesheet", stocks)

def download_financial_cashflow(stocks):
    return batch_download_financial("financial_cashflow", "cashflow", stocks)


def download_fina_indicator(stocks):
    """下载财务指标（每个股票逐个调用）"""
    print(f"\n📊 fina_indicator...")
    all_data = []
    
    for i, symbol in enumerate(stocks):
        try:
            df = ts.get_fina_indicator(symbol)
            if df is not None and len(df) > 0:
                df["symbol"] = symbol
                all_data.append(df)
        except:
            pass
        if (i + 1) % 200 == 0:
            print(f"  进度: {i+1}/{len(stocks)} (已收集 {sum(len(d) for d in all_data)} 条)")
        time.sleep(0.05)
    
    if all_data:
        result = pd.concat(all_data, ignore_index=True)
        return save_quarterly("fina_indicator", result, f"{len(result)} records")
    return 0


def download_finance_indicators(stocks):
    """下载财务指标（详细）"""
    print(f"\n📊 finance_indicators...")
    all_data = []
    
    for i, symbol in enumerate(stocks):
        try:
            df = ts.get_finance_indicators(symbol, "2020-01-01", None)
            if df is not None and len(df) > 0:
                df["symbol"] = symbol
                all_data.append(df)
        except:
            pass
        if (i + 1) % 200 == 0:
            print(f"  进度: {i+1}/{len(stocks)}")
        time.sleep(0.05)
    
    if all_data:
        result = pd.concat(all_data, ignore_index=True)
        return save_quarterly("finance_indicators", result, f"{len(result)} records")
    return 0


def download_analyst_forecast(stocks):
    """下载分析师预测"""
    print(f"\n🔮 analyst_forecast...")
    all_data = []
    
    for i, symbol in enumerate(stocks):
        try:
            df = ts.get_analyst_forecast(symbol)
            if df is not None and len(df) > 0:
                df["symbol"] = symbol
                all_data.append(df)
        except:
            pass
        if (i + 1) % 300 == 0:
            print(f"  进度: {i+1}/{len(stocks)}")
        time.sleep(0.02)
    
    if all_data:
        result = pd.concat(all_data, ignore_index=True)
        return save_quarterly("analyst_forecast", result, f"{len(result)} records")
    return 0


def download_shareholder(stocks):
    """下载股东信息"""
    print(f"\n👥 shareholder...")
    all_data = []
    
    for i, symbol in enumerate(stocks):
        try:
            df = ts.get_shareholder_data(symbol)
            if df is not None and len(df) > 0:
                df["symbol"] = symbol
                all_data.append(df)
        except:
            pass
        if (i + 1) % 300 == 0:
            print(f"  进度: {i+1}/{len(stocks)}")
        time.sleep(0.02)
    
    if all_data:
        result = pd.concat(all_data, ignore_index=True)
        return save_quarterly("shareholder", result, f"{len(result)} records")
    return 0


def download_top_shareholders(stocks):
    """下载十大股东"""
    print(f"\n🥇 top_shareholders...")
    all_data = []
    
    for i, symbol in enumerate(stocks):
        try:
            df = ts.get_top_shareholders(symbol)
            if df is not None and len(df) > 0:
                df["symbol"] = symbol
                all_data.append(df)
        except:
            pass
        if (i + 1) % 200 == 0:
            print(f"  进度: {i+1}/{len(stocks)}")
        time.sleep(0.05)
    
    if all_data:
        result = pd.concat(all_data, ignore_index=True)
        return save_quarterly("top_shareholders", result, f"{len(result)} records")
    return 0


def download_top10_float_shareholders(stocks):
    """下载十大流通股东"""
    print(f"\n🥈 top10_float_shareholders...")
    all_data = []
    
    for i, symbol in enumerate(stocks):
        try:
            df = ts.get_top10_float_shareholders(symbol)
            if df is not None and len(df) > 0:
                df["symbol"] = symbol
                all_data.append(df)
        except:
            pass
        if (i + 1) % 200 == 0:
            print(f"  进度: {i+1}/{len(stocks)}")
        time.sleep(0.05)
    
    if all_data:
        result = pd.concat(all_data, ignore_index=True)
        return save_quarterly("top10_float_shareholders", result, f"{len(result)} records")
    return 0


def download_institution_holdings(stocks):
    """下载机构持仓"""
    print(f"\n🏦 institution_holdings...")
    all_data = []
    
    for i, symbol in enumerate(stocks):
        try:
            df = ts.get_institution_holdings(symbol)
            if df is not None and len(df) > 0:
                df["symbol"] = symbol
                all_data.append(df)
        except:
            pass
        if (i + 1) % 300 == 0:
            print(f"  进度: {i+1}/{len(stocks)}")
        time.sleep(0.02)
    
    if all_data:
        result = pd.concat(all_data, ignore_index=True)
        return save_quarterly("institution_holdings", result, f"{len(result)} records")
    return 0


def download_goodwill(stocks):
    """下载商誉数据"""
    print(f"\n💼 goodwill...")
    all_data = []
    
    for i, symbol in enumerate(stocks):
        try:
            df = ts.get_goodwill_data(symbol)
            if df is not None and len(df) > 0:
                df["symbol"] = symbol
                all_data.append(df)
        except:
            pass
        if (i + 1) % 300 == 0:
            print(f"  进度: {i+1}/{len(stocks)}")
        time.sleep(0.02)
    
    if all_data:
        result = pd.concat(all_data, ignore_index=True)
        return save_quarterly("goodwill", result, f"{len(result)} records")
    return 0


def download_income_detailed(stocks):
    """下载收入明细"""
    print(f"\n📋 income_detailed...")
    all_data = []
    
    for i, symbol in enumerate(stocks):
        try:
            df = ts.get_income_detailed(symbol)
            if df is not None and len(df) > 0:
                df["symbol"] = symbol
                all_data.append(df)
        except:
            pass
        if (i + 1) % 200 == 0:
            print(f"  进度: {i+1}/{len(stocks)}")
        time.sleep(0.05)
    
    if all_data:
        result = pd.concat(all_data, ignore_index=True)
        return save_quarterly("income_detailed", result, f"{len(result)} records")
    return 0


def download_balance_detailed(stocks):
    """下载资产负债明细"""
    print(f"\n📋 balance_detailed...")
    all_data = []
    
    for i, symbol in enumerate(stocks):
        try:
            df = ts.get_balance_detailed(symbol)
            if df is not None and len(df) > 0:
                df["symbol"] = symbol
                all_data.append(df)
        except:
            pass
        if (i + 1) % 200 == 0:
            print(f"  进度: {i+1}/{len(stocks)}")
        time.sleep(0.05)
    
    if all_data:
        result = pd.concat(all_data, ignore_index=True)
        return save_quarterly("balance_detailed", result, f"{len(result)} records")
    return 0


def download_cashflow_detailed(stocks):
    """下载现金流明细"""
    print(f"\n📋 cashflow_detailed...")
    all_data = []
    
    for i, symbol in enumerate(stocks):
        try:
            df = ts.get_cashflow_detailed(symbol)
            if df is not None and len(df) > 0:
                df["symbol"] = symbol
                all_data.append(df)
        except:
            pass
        if (i + 1) % 200 == 0:
            print(f"  进度: {i+1}/{len(stocks)}")
        time.sleep(0.05)
    
    if all_data:
        result = pd.concat(all_data, ignore_index=True)
        return save_quarterly("cashflow_detailed", result, f"{len(result)} records")
    return 0


def main():
    print("=" * 60)
    print("  下载缺失的季度财务数据")
    print(f"  时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)
    
    all_stocks = get_all_stocks()
    print(f"\n共 {len(all_stocks)} 只股票")
    
    # 较大的表：使用批量并行下载
    download_financial_income(all_stocks)
    download_financial_balance(all_stocks)
    download_financial_cashflow(all_stocks)
    
    # 中型的表：串行下载，每个股票调用一次
    download_fina_indicator(all_stocks)
    download_finance_indicators(all_stocks)
    download_analyst_forecast(all_stocks)
    download_top_shareholders(all_stocks)
    download_top10_float_shareholders(all_stocks)
    
    # 较小的表
    download_shareholder(all_stocks)
    download_institution_holdings(all_stocks)
    download_goodwill(all_stocks)
    download_income_detailed(all_stocks)
    download_balance_detailed(all_stocks)
    download_cashflow_detailed(all_stocks)
    
    print("\n" + "=" * 60)
    print("  季度财务数据下载完成")
    print("=" * 60)


if __name__ == "__main__":
    main()
