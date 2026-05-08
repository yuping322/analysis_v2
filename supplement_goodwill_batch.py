"""补充goodwill数据到900只股票

使用akshare全市场接口获取商誉数据，筛选目标900只股票后写入缓存
"""
import sys, time, logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("supplement_goodwill")

import pandas as pd
import akshare as ak

START_DATE = "2023-01-01"
END_DATE = "2026-05-08"

def normalize_symbol_to_storage(s):
    """将symbol转换为存储格式（6位数字，不带后缀）"""
    if s is None:
        return None
    s = str(s)
    if "." in s:
        s = s.split(".")[0]
    return s

def get_existing_symbols():
    """获取现有goodwill缓存中的股票列表"""
    table_dir = Path("data_cache/market_data/quarterly/goodwill")
    if not table_dir.exists():
        return set()
    existing = set()
    for p in table_dir.glob("report_date=*/data.parquet"):
        df = pd.read_parquet(p)
        for s in df["symbol"].unique():
            existing.add(normalize_symbol_to_storage(s))
    return existing

def load_target_symbols():
    """加载目标900只股票"""
    target = Path("data_cache/ml_data/factors/commercial_symbols.txt").read_text().strip().splitlines()[:900]
    return [normalize_symbol_to_storage(s) for s in target]

def fetch_goodwill_market():
    """从akshare获取全市场商誉数据"""
    logger.info("Fetching market-wide goodwill data from akshare...")
    df = ak.stock_sy_em()
    logger.info(f"Total records: {len(df)}, unique stocks: {df['股票代码'].nunique()}")
    return df

def process_and_filter(df, target_symbols):
    """处理数据并筛选目标股票"""
    target_set = set(target_symbols)
    
    # 筛选目标股票
    df_filtered = df[df['股票代码'].isin(target_set)].copy()
    logger.info(f"Filtered to target: {len(df_filtered)} records, {df_filtered['股票代码'].nunique()} symbols")
    
    # 重命名列
    df_filtered = df_filtered.rename(columns={
        '股票代码': 'symbol',
        '公告日期': 'report_date',
        '商誉': 'goodwill',
        '商誉占净资产比例': 'goodwill_ratio',
        '净利润': 'net_profit',
        '上年商誉': 'goodwill_prior'
    })
    
    # 添加goodwill_impairment列（akshare数据中没有，设为NaN）
    df_filtered['goodwill_impairment'] = float('nan')
    
    # 处理日期格式
    df_filtered['report_date'] = pd.to_datetime(df_filtered['report_date']).dt.strftime('%Y-%m-%d')
    df_filtered['symbol'] = df_filtered['symbol'].astype(str).str.zfill(6)
    
    # 选择需要的列
    df_final = df_filtered[['symbol', 'report_date', 'goodwill', 'goodwill_impairment', 'net_profit']].copy()
    
    # 过滤日期范围
    df_final = df_final[(df_final['report_date'] >= START_DATE) & (df_final['report_date'] <= END_DATE)]
    
    return df_final

def write_goodwill_data(df):
    """写入goodwill数据到缓存"""
    from analysis_v2.data_fetch.fetcher import DataFetcher
    
    fetcher = DataFetcher()
    
    # 按报告日期分组写入
    for report_date, group in df.groupby('report_date'):
        group = group.drop_duplicates(subset=['symbol', 'report_date'], keep='last')
        logger.info(f"Writing {len(group)} records for {report_date}")
        fetcher._upsert_write("goodwill", group)
    
    return len(df)

def main():
    # 加载目标股票
    target_symbols = load_target_symbols()
    logger.info(f"Target symbols: {len(target_symbols)}")
    
    # 检查现有覆盖
    existing = get_existing_symbols()
    target_set = set(target_symbols)
    in_target = existing & target_set
    missing = target_set - existing
    logger.info(f"Existing in target: {len(in_target)}, Missing: {len(missing)}")
    
    # 获取全市场数据
    df_market = fetch_goodwill_market()
    
    # 处理筛选
    df_filtered = process_and_filter(df_market, target_symbols)
    logger.info(f"Final filtered: {len(df_filtered)} records, {df_filtered['symbol'].nunique()} symbols")
    
    # 分析缺失情况
    available_symbols = set(df_filtered['symbol'].unique())
    new_from_akshare = available_symbols - existing
    missing_from_akshare = target_set - available_symbols
    logger.info(f"New from akshare (to add): {len(new_from_akshare)}")
    logger.info(f"Missing from akshare (no goodwill data): {len(missing_from_akshare)}")
    
    # 写入数据
    if new_from_akshare:
        df_to_write = df_filtered[df_filtered['symbol'].isin(new_from_akshare)]
        total_rows = write_goodwill_data(df_to_write)
        logger.info(f"Wrote {total_rows} rows for {len(new_from_akshare)} new symbols")
    else:
        logger.info("No new symbols to add")
    
    # 最终检查
    final_existing = get_existing_symbols()
    final_in_target = final_existing & target_set
    logger.info(f"\n=== Final Results ===")
    logger.info(f"Goodwill coverage: {len(final_in_target)}/{len(target_symbols)} symbols")
    
    # 统计总行数
    total_rows = 0
    for p in Path("data_cache/market_data/quarterly/goodwill").glob("report_date=*/data.parquet"):
        df = pd.read_parquet(p)
        total_rows += len(df)
    logger.info(f"Total rows in cache: {total_rows}")
    
    return len(final_in_target), total_rows

if __name__ == "__main__":
    stock_count, row_count = main()
    print(f"\nResult: {stock_count} stocks, {row_count} rows")