"""
并发下载900只核心股票的money_flow数据
使用akshare stock_individual_fund_flow接口
"""
import os
import sys
import time
import gc
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import akshare as ak

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SYMBOLS_FILE = Path("data_cache/ml_data/factors/commercial_symbols.txt")
OUT_DIR = Path("data_cache/market_data/daily/money_flow")

# 列名映射
COL_MAP = {
    "日期": "date",
    "主力净流入-净额": "net_inflow",
    "超大单净流入-净额": "super_large_net_inflow",
    "大单净流入-净额": "large_net_inflow",
    "中单净流入-净额": "medium_net_inflow",
    "小单净流入-净额": "small_net_inflow",
}

# 需要的列
NEED_COLS = ["date", "net_inflow", "super_large_net_inflow", "large_net_inflow", "medium_net_inflow", "small_net_inflow"]


def fetch_one(symbol):
    """获取单只股票的money_flow数据"""
    try:
        # 解析symbol: e.g. "000001.SZ" -> stock="000001", market="sz"
        parts = symbol.split(".")
        if len(parts) != 2:
            return None, f"Invalid symbol format: {symbol}"
        
        stock_code = parts[0]
        market = parts[1].lower()
        
        # akshare market参数: sh, sz, bj
        if market == "sh":
            market_code = "sh"
        elif market == "sz":
            market_code = "sz"
        elif market == "bj":
            market_code = "bj"
        else:
            return None, f"Unknown market: {market}"
        
        df = ak.stock_individual_fund_flow(stock=stock_code, market=market_code)
        if df is None or df.empty:
            return None, f"Empty data for {symbol}"
        
        # 重命名列
        df = df.rename(columns=COL_MAP)
        
        # 选择需要的列
        available_cols = [c for c in NEED_COLS if c in df.columns]
        df = df[available_cols].copy()
        
        # 添加symbol列
        df["symbol"] = symbol
        
        # 转换日期格式
        df["date"] = pd.to_datetime(df["date"]).dt.date
        
        # 转换数值列
        for col in NEED_COLS:
            if col in df.columns and col != "date":
                df[col] = pd.to_numeric(df[col], errors="coerce")
        
        return df, None
    except Exception as e:
        return None, f"{symbol}: {str(e)}"


def write_partitioned(all_dfs, out_dir):
    """按日期分区写入parquet"""
    if all_dfs.empty:
        return 0
    
    grouped = list(all_dfs.groupby("date"))
    total_partitions = 0
    
    for part_val, group in grouped:
        part_str = str(part_val)
        part_dir = out_dir / f"date={part_str}"
        part_dir.mkdir(parents=True, exist_ok=True)
        
        # 移除分区列
        df_to_write = group.drop(columns=["date"], errors="ignore")
        
        # 确保列顺序与schema一致
        df_to_write = df_to_write[["symbol", "net_inflow", "super_large_net_inflow", 
                                   "large_net_inflow", "medium_net_inflow", "small_net_inflow"]]
        
        # 写入parquet（追加模式）
        parquet_file = part_dir / "data.parquet"
        
        if parquet_file.exists():
            # 读取现有数据
            existing = pd.read_parquet(parquet_file)
            # 合并并去重
            combined = pd.concat([existing, df_to_write], ignore_index=True)
            combined = combined.drop_duplicates(subset=["symbol"], keep="last")
            df_to_write = combined
        
        table = pa.Table.from_pandas(df_to_write, preserve_index=False)
        pq.write_table(table, parquet_file)
        total_partitions += 1
    
    return total_partitions


def main():
    # 读取股票列表（前900只）
    with open(SYMBOLS_FILE) as f:
        symbols = [line.strip() for line in f if line.strip()]
    symbols = symbols[:900]
    print(f"Total symbols to fetch: {len(symbols)}")
    
    # 确保输出目录存在
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    
    total_rows = 0
    total_ok = 0
    total_errors = 0
    batch_size = 100
    workers = 10
    
    all_results = []
    
    for batch_start in range(0, len(symbols), batch_size):
        batch = symbols[batch_start:batch_start + batch_size]
        batch_num = batch_start // batch_size + 1
        total_batches = (len(symbols) + batch_size - 1) // batch_size
        
        batch_results = []
        batch_ok = 0
        batch_errors = 0
        
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(fetch_one, sym): sym for sym in batch}
            for f in as_completed(futures):
                df, error = f.result()
                if df is not None and not df.empty:
                    batch_results.append(df)
                    batch_ok += 1
                else:
                    batch_errors += 1
                    if batch_errors <= 5:  # 只显示前5个错误
                        print(f"  Error: {error}")
        
        if batch_results:
            batch_df = pd.concat(batch_results, ignore_index=True)
            all_results.append(batch_df)
            total_rows += len(batch_df)
            total_ok += batch_ok
        
        total_errors += batch_errors
        
        print(f"  [Batch {batch_num}/{total_batches}] {batch_ok}/{len(batch)} ok, "
              f"errors: {batch_errors}, rows: {total_rows}")
        
        # 每完成100只写入一次，避免内存占用过大
        if len(all_results) >= 3 or batch_num == total_batches:
            if all_results:
                combined = pd.concat(all_results, ignore_index=True)
                write_partitioned(combined, OUT_DIR)
                all_results = []
                gc.collect()
        
        # API速率控制
        time.sleep(0.5)
    
    print(f"\n{'='*60}")
    print(f"Done! Total symbols: {total_ok}/{len(symbols)}, Total rows: {total_rows}")
    print(f"Errors: {total_errors}")
    print(f"Output directory: {OUT_DIR}")
    
    # 验证结果
    verify_result(OUT_DIR)


def verify_result(out_dir):
    """验证写入结果"""
    parquet_files = list(out_dir.rglob("*.parquet"))
    print(f"\nVerification:")
    print(f"  Total parquet files: {len(parquet_files)}")
    
    if parquet_files:
        # 读取所有文件统计
        total_rows = 0
        all_symbols = set()
        date_range = []
        
        for pf in parquet_files:
            df = pd.read_parquet(pf)
            total_rows += len(df)
            all_symbols.update(df["symbol"].unique())
            # 从路径提取日期
            date_str = pf.parent.name.replace("date=", "")
            date_range.append(date_str)
        
        print(f"  Total rows: {total_rows}")
        print(f"  Unique symbols: {len(all_symbols)}")
        if date_range:
            print(f"  Date range: {min(date_range)} to {max(date_range)}")


if __name__ == "__main__":
    main()
