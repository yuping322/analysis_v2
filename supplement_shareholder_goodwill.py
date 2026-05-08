"""补充 shareholder 和 goodwill 数据到 commercial_symbols"""
import sys, time, logging, threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

sys.path.insert(0, str(Path(__file__).resolve().parent))
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("supplement")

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

# 只取前900只股票
target_symbols = (Path("data_cache/ml_data/factors/commercial_symbols.txt")
                   .read_text().strip().splitlines())[:900]

existing_shareholder = get_existing_symbols("shareholder")
existing_goodwill = get_existing_symbols("goodwill")

print(f"Target symbols: {len(target_symbols)}")
print(f"Existing shareholder: {len(existing_shareholder)} (in target: {len({normalize_symbol_to_storage(s) for s in target_symbols} & existing_shareholder)})")
print(f"Existing goodwill: {len(existing_goodwill)} (in target: {len({normalize_symbol_to_storage(s) for s in target_symbols} & existing_goodwill)})")

# Convert target to storage format
target_storage = {normalize_symbol_to_storage(s) for s in target_symbols}
missing_shareholder = [s for s in target_symbols if normalize_symbol_to_storage(s) not in existing_shareholder]
missing_goodwill = [s for s in target_symbols if normalize_symbol_to_storage(s) not in existing_goodwill]

print(f"Missing shareholder: {len(missing_shareholder)}")
print(f"Missing goodwill: {len(missing_goodwill)}")

START_DATE = "2023-01-01"
END_DATE = "2026-05-08"

# 速率控制锁和最后请求时间
_rate_lock = threading.Lock()
_last_request_time = [0.0]

def rate_limited_fetch(fetch_fn, sym):
    """带速率限制的获取函数"""
    with _rate_lock:
        elapsed = time.time() - _last_request_time[0]
        if elapsed < 0.5:
            time.sleep(0.5 - elapsed)
        _last_request_time[0] = time.time()
    
    try:
        return fetch_fn(sym)
    except Exception as e:
        logger.warning(f"Error fetching {sym}: {e}")
        return None

def fetch_table(table_name, fetch_fn, symbols, max_workers=10):
    schema = get_table_schema(table_name)
    rows = []
    done = 0
    failed = 0
    t0 = time.time()
    lock = threading.Lock()

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(rate_limited_fetch, fetch_fn, sym): sym for sym in symbols}
        for f in as_completed(futures):
            sym = futures[f]
            try:
                result = f.result()
                if result is not None and not result.empty:
                    with lock:
                        rows.append(result)
                else:
                    with lock:
                        failed += 1
            except Exception as e:
                with lock:
                    failed += 1
                logger.warning(f"Exception for {sym}: {e}")
            
            with lock:
                done += 1
                if done % 100 == 0:
                    elapsed = time.time() - t0
                    rate = done / elapsed if elapsed > 0 else 0
                    print(f"  {table_name}: {done}/{len(symbols)} done, {failed} failed ({rate:.1f} sym/s)")

    print(f"  {table_name}: {done}/{len(symbols)} done, {failed} failed")
    
    if rows:
        combined = pd.concat(rows, ignore_index=True)
        combined = combined.drop_duplicates(subset=schema.primary_key, keep="last")
        fetcher._upsert_write(table_name, combined)
        print(f"  {table_name}: DONE - {len(combined)} rows, {time.time()-t0:.0f}s")
        return len(combined)
    else:
        print(f"  {table_name}: NO DATA")
        return 0

print(f"\n=== Fetching shareholder data ({len(missing_shareholder)} symbols) ===")
shareholder_rows = 0
if missing_shareholder:
    shareholder_rows = fetch_table(
        "shareholder",
        lambda sym: (lambda r: normalizer.normalize("shareholder", r, {"symbol": normalize_symbol_to_storage(sym)})
                    if r is not None and not r.empty else None)(
                        ds.get_shareholder_data(sym, start_date=START_DATE, end_date=END_DATE)
                    ),
        missing_shareholder,
        max_workers=10,
    )

print(f"\n=== Fetching goodwill data ({len(missing_goodwill)} symbols) ===")
goodwill_rows = 0
if missing_goodwill:
    goodwill_rows = fetch_table(
        "goodwill",
        lambda sym: (lambda r: normalizer.normalize("goodwill", r, {"symbol": normalize_symbol_to_storage(sym)})
                    if r is not None and not r.empty else None)(
                        ds.get_goodwill_data(sym, start_date=START_DATE, end_date=END_DATE)
                    ),
        missing_goodwill,
        max_workers=10,
    )

# 统计最终结果
final_existing = get_existing_symbols("shareholder")
final_in_target = len({normalize_symbol_to_storage(s) for s in target_symbols} & final_existing)
print(f"\n=== DONE ===")
print(f"Shareholder: {final_in_target}/900 stocks covered, {shareholder_rows} new rows")
print(f"Goodwill: {len({normalize_symbol_to_storage(s) for s in target_symbols} & get_existing_symbols('goodwill'))}/900 stocks covered, {goodwill_rows} new rows")