"""补充 goodwill 数据 - 只处理缺失的goodwill"""
import sys, time, logging
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

sys.path.insert(0, str(Path(__file__).resolve().parent))
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("supplement_goodwill")

import pandas as pd
from analysis_v2.data.router import AutoDataSource
from analysis_v2.data_fetch.fetcher import DataFetcher
from analysis_v2.data_fetch.normalizers import DataNormalizer
from analysis_v2.data_fetch.schemas import get_table_schema

ds = AutoDataSource(cache_ttl=30)
ds.invalidate_cache()

fetcher = DataFetcher()
normalizer = DataNormalizer()

def normalize_symbol_to_storage(s):
    """将symbol转换为存储格式（6位数字，不带后缀）"""
    if s is None:
        return None
    s = str(s)
    if "." in s:
        s = s.split(".")[0]
    return s

def get_existing_symbols(table_name):
    table_dir = Path(f"data_cache/market_data/quarterly/{table_name}")
    if not table_dir.exists():
        return set()
    existing = set()
    for p in table_dir.glob("report_date=*/data.parquet"):
        df = pd.read_parquet(p)
        for s in df["symbol"].unique():
            existing.add(normalize_symbol_to_storage(s))
    return existing

# 读取前900只股票
target_symbols = (Path("data_cache/ml_data/factors/commercial_symbols.txt")
                   .read_text().strip().splitlines()[:900])

existing_goodwill = get_existing_symbols("goodwill")

print(f"Target symbols: {len(target_symbols)}")
print(f"Existing goodwill: {len(existing_goodwill)} (in target: {len({normalize_symbol_to_storage(s) for s in target_symbols} & existing_goodwill)})")

# 找出缺失的
target_storage = {normalize_symbol_to_storage(s) for s in target_symbols}
missing_goodwill = [s for s in target_symbols if normalize_symbol_to_storage(s) not in existing_goodwill]

print(f"Missing goodwill: {len(missing_goodwill)}")

START_DATE = "2023-01-01"
END_DATE = "2026-05-08"

def fetch_goodwill_for_symbol(sym):
    """获取单个股票的goodwill数据"""
    try:
        raw = ds.get_goodwill_data(sym, start_date=START_DATE, end_date=END_DATE)
        if raw is not None and not raw.empty:
            normalized = normalizer.normalize("goodwill", raw, {"symbol": normalize_symbol_to_storage(sym)})
            return normalized
    except Exception as e:
        logger.warning(f"Failed to fetch goodwill for {sym}: {e}")
    return None

def fetch_goodwill_concurrent(symbols, max_workers=10):
    """并发获取goodwill数据"""
    schema = get_table_schema("goodwill")
    rows = []
    done = 0
    success = 0
    t0 = time.time()

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(fetch_goodwill_for_symbol, sym): sym for sym in symbols}
        for f in as_completed(futures):
            result = f.result()
            if result is not None and not result.empty:
                rows.append(result)
                success += 1
            done += 1
            
            if done % 100 == 0:
                elapsed = time.time() - t0
                rate = done / elapsed if elapsed > 0 else 0
                print(f"  goodwill: {done}/{len(symbols)} processed, {success} success ({rate:.1f} sym/s)")
            
            # 速率控制 - 降低sleep时间提高速度
            time.sleep(0.05)

    print(f"  goodwill: {done}/{len(symbols)} processed, {success} success")

    if rows:
        combined = pd.concat(rows, ignore_index=True)
        combined = combined.drop_duplicates(subset=schema.primary_key, keep="last")
        fetcher._upsert_write("goodwill", combined)
        print(f"  goodwill: DONE - {len(combined)} rows stored")
        return len(combined), success
    else:
        print(f"  goodwill: NO DATA")
        return 0, success

if missing_goodwill:
    print(f"\n=== Fetching goodwill data ({len(missing_goodwill)} symbols) ===")
    rows_count, success_count = fetch_goodwill_concurrent(missing_goodwill, max_workers=10)
    
    # 验证结果
    final_existing = get_existing_symbols("goodwill")
    final_in_target = len(target_storage & final_existing)
    print(f"\n=== Results ===")
    print(f"Final goodwill coverage: {final_in_target}/{len(target_symbols)}")
    print(f"New rows added: {rows_count}")
    print(f"Successfully fetched: {success_count}/{len(missing_goodwill)}")
else:
    print(f"\n=== No missing goodwill data ===")
    print(f"All {len(target_symbols)} symbols already have goodwill data")

print("\n=== DONE ===")
