#!/usr/bin/env python3
"""
补充money_flow数据到900只股票 - 单线程稳定版
"""
import os
import time
import pandas as pd
import akshare as ak

WORK_DIR = "/Users/fengzhi/Downloads/git2/analysis_v2"
DATA_DIR = f"{WORK_DIR}/data_cache/market_data/daily/money_flow"
os.makedirs(DATA_DIR, exist_ok=True)

SYMBOLS_FILE = f"{WORK_DIR}/all_symbols.txt"

COLUMN_MAPPING = {
    '日期': 'date',
    '收盘价': 'close',
    '涨跌幅': 'pct_change',
    '主力净流入-净额': 'net_inflow',
    '主力净流入-净占比': 'net_inflow_ratio',
    '超大单净流入-净额': 'super_large_net_inflow',
    '超大单净流入-净占比': 'super_large_net_inflow_ratio',
    '大单净流入-净额': 'large_net_inflow',
    '大单净流入-净占比': 'large_net_inflow_ratio',
    '中单净流入-净额': 'medium_net_inflow',
    '中单净流入-净占比': 'medium_net_inflow_ratio',
    '小单净流入-净额': 'small_net_inflow',
    '小单净流入-净占比': 'small_net_inflow_ratio',
}

def get_market(symbol):
    if symbol.startswith("6"):
        return "sh"
    elif symbol.startswith("00") or symbol.startswith("30"):
        return "sz"
    elif symbol.startswith("8") or symbol.startswith("4"):
        return "bj"
    return "sh"

def fetch_money_flow(symbol):
    market = get_market(symbol)
    for retry in range(3):
        try:
            df = ak.stock_individual_fund_flow(stock=symbol, market=market)
            if df is not None and len(df) > 0:
                df = df.rename(columns=COLUMN_MAPPING)
                df['symbol'] = symbol
                return df
            time.sleep(0.5)
        except Exception as e:
            time.sleep(1)
    return None

def save_money_flow(symbol, df):
    if df is None or len(df) == 0:
        return 0

    rows = 0
    dates = df['date'].unique()
    for date in dates:
        date_dir = f"{DATA_DIR}/date={date}"
        os.makedirs(date_dir, exist_ok=True)
        date_file = f"{date_dir}/data.parquet"

        date_df = df[df['date'] == date].copy()
        if os.path.exists(date_file):
            existing = pd.read_parquet(date_file)
            combined = pd.concat([existing, date_df]).drop_duplicates(subset=['symbol'], keep='last')
            combined.to_parquet(date_file, index=False)
        else:
            date_df.to_parquet(date_file, index=False)
        rows += len(date_df)

    return rows

def main():
    with open(SYMBOLS_FILE, 'r') as f:
        symbols = [line.strip() for line in f if line.strip()][:900]

    print(f"目标股票数: {len(symbols)}")

    existing_dates = set()
    for d in os.listdir(DATA_DIR):
        if d.startswith("date="):
            existing_dates.add(d.replace("date=", ""))

    if existing_dates:
        print(f"现有数据日期范围: {min(existing_dates)} ~ {max(existing_dates)}, 共{len(existing_dates)}天")

    success_count = 0
    total_rows = 0
    all_dates = set()

    for i, symbol in enumerate(symbols):
        time.sleep(0.3)
        df = fetch_money_flow(symbol)
        if df is not None:
            rows = save_money_flow(symbol, df)
            success_count += 1
            total_rows += rows
            all_dates.update(df['date'].unique())

        if (i + 1) % 100 == 0:
            print(f"进度: {i + 1}/{len(symbols)}, 成功: {success_count}, 总行数: {total_rows}")

    date_range = f"{min(all_dates)} ~ {max(all_dates)}" if all_dates else "N/A"

    print(f"\n=== 完成 ===")
    print(f"股票数: {success_count}/{len(symbols)}")
    print(f"数据行数: {total_rows}")
    print(f"时间范围: {date_range}")

if __name__ == "__main__":
    main()
