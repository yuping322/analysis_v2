"""补充 shareholder 数据 - 仅针对前900只缺失股票"""
import sys, time, logging, threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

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
    if s is None:
        return None
    s = str(s)
    if "." in s:
        s = s.split(".")[0]
    return s

def get_existing_symbols():
    table_dir = Path("data_cache/market_data/quarterly/shareholder")
    if not table_dir.exists():
        return set()
    existing = set()
    for p in table_dir.glob("report_date=*/data.parquet"):
        try:
            df = pd.read_parquet(p)
            for s in df["symbol"].unique():
                existing.add(normalize_symbol_to_storage(s))
        except Exception as e:
            logger.warning(f"Error reading {p}: {e}")
    return existing

# 只取前900只股票
target_symbols = (Path("data_cache/ml_data/factors/commercial_symbols.txt")
                   .read_text().strip().splitlines())[:900]

existing_shareholder = get_existing_symbols()
print(f"Target symbols (first 900): {len(target_symbols)}")
print(f"Existing shareholder stocks: {len(existing_shareholder)}")

missing_shareholder = [s for s in target_symbols if normalize_symbol_to_storage(s) not in existing_shareholder]
print(f"Missing shareholder in target: {len(missing_shareholder)}")

START_DATE = "2023-01-01"
END_DATE = "2026-05-08"

# 速率控制
_rate_lock = threading.Lock()
_last_request_time = [0.0]

def rate_limited_fetch(sym):
    """带速率限制的获取函数"""
    with _rate_lock:
        elapsed = time.time() - _last_request_time[0]
        if elapsed < 0.5:
            time.sleep(0.5 - elapsed)
        _last_request_time[0] = time.time()
    
    try:
        result = ds.get_shareholder_data(sym, start_date=START_DATE, end_date=END_DATE)
        if result is not None and not result.empty:
            normalized = normalizer.normalize("shareholder", result, {"symbol": normalize_symbol_to_storage(sym)})
            return normalized
        return None
    except Exception as e:
        logger.warning(f"Error fetching {sym}: {e}")
        return None

def fetch_shareholder_data(symbols, max_workers=10):
    schema = get_table_schema("shareholder")
    rows = []
    done = 0
    failed = 0
    t0 = time.time()
    lock = threading.Lock()
    total = len(symbols)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(rate_limited_fetch, sym): sym for sym in symbols}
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
                if done % 100 == 0 or done == total:
                    elapsed = time.time() - t0
                    rate = done / elapsed if elapsed > 0 else 0
                    print(f"  Progress: {done}/{total} done, {failed} failed ({rate:.1f} sym/s, {elapsed:.0f}s elapsed)")

    print(f"  Final: {done}/{total} done, {failed} failed")
    
    if rows:
        combined = pd.concat(rows, ignore_index=True)
        combined = combined.drop_duplicates(subset=schema.primary_key, keep="last")
        fetcher._upsert_write("shareholder", combined)
        print(f"  DONE - {len(combined)} rows written, {time.time()-t0:.0f}s total")
        return len(combined)
    else:
        print("  NO DATA")
        return 0

print(f"\n=== Fetching shareholder data ({len(missing_shareholder)} symbols) ===")
shareholder_rows = 0
if missing_shareholder:
    shareholder_rows = fetch_shareholder_data(missing_shareholder, max_workers=10)

# 统计最终结果
final_existing = get_existing_symbols()
final_in_target = len({normalize_symbol_to_storage(s) for s in target_symbols} & final_existing)
print(f"\n=== DONE ===")
print(f"Shareholder coverage: {final_in_target}/900 stocks")
print(f"New rows written: {shareholder_rows}")
