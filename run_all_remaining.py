import sys, time, logging
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
sys.path.insert(0, str(Path(__file__).resolve().parent))
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

import pandas as pd
from analysis_v2.data.router import AutoDataSource
from analysis_v2.data_fetch.fetcher import DataFetcher, FetchContext
from analysis_v2.data_fetch.normalizers import DataNormalizer
from analysis_v2.data_fetch.schemas import get_table_schema
from datetime import datetime

ds = AutoDataSource(cache_ttl=30)
ds.invalidate_cache()

fetcher = DataFetcher()
normalizer = DataNormalizer()

repo_root = Path(__file__).resolve().parent
all_symbols = (repo_root / "all_symbols.txt").read_text().strip().splitlines()
print(f"Loaded {len(all_symbols)} symbols")
t0 = time.time()

def fetch_parallel(table_name, fetch_fn, max_workers=8):
    schema = get_table_schema(table_name)
    rows = []
    done = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(fetch_fn, sym): sym for sym in all_symbols}
        for f in as_completed(futures):
            result = f.result()
            if result is not None and not result.empty:
                rows.append(result)
            done += 1
            if done % 200 == 0:
                print(f"  {table_name}: {done}/{len(all_symbols)}")
    if rows:
        combined = pd.concat(rows, ignore_index=True)
        combined = combined.drop_duplicates(subset=schema.primary_key, keep="last")
        fetcher._upsert_write(table_name, combined)
        print(f"  {table_name}: DONE - {len(combined)} rows, {time.time()-t0:.0f}s")
    else:
        print(f"  {table_name}: NO DATA")

# ---- analyst_forecast ----
print("\n--- analyst_forecast ---")
fetch_parallel("analyst_forecast", lambda sym:
    (lambda r: normalizer.normalize("analyst_forecast", r, {"symbol": sym})
     if r is not None and not r.empty else None)(ds.get_analyst_forecast(sym)))

# ---- goodwill ----
print("\n--- goodwill ---")
fetch_parallel("goodwill", lambda sym:
    (lambda r: normalizer.normalize("goodwill", r, {"symbol": sym})
     if r is not None and not r.empty else None)(ds.get_goodwill_data(sym)))

# ---- institution_holdings ----
print("\n--- institution_holdings ---")
fetch_parallel("institution_holdings", lambda sym:
    (lambda r: normalizer.normalize("institution_holdings", r, {"symbol": sym})
     if r is not None and not r.empty else None)(ds.get_institution_holdings(sym)))

# ---- name_history ----
print("\n--- name_history ---")
fetch_parallel("name_history", lambda sym:
    (lambda r: normalizer.normalize("name_history", r, {"symbol": sym})
     if r is not None and not r.empty else None)(ds.get_name_history(sym)))

# ---- Meta tables (direct handler calls) ----
print("\n--- meta tables (handlers) ---")
ctx = FetchContext(
    symbols=all_symbols,
    start_date=datetime.now(),
    end_date=datetime.now(),
    force=False,
)
for name, handler_name in [("stock_info","_fetch_stock_info"),("industry","_fetch_industry"),
                            ("trading_calendar","_fetch_trading_calendar"),("st_history","_fetch_st_history")]:
    handler = getattr(fetcher, handler_name, None)
    if handler:
        try:
            count = handler(ctx)
            print(f"  {name}: {count} rows")
        except Exception as e:
            print(f"  {name}: error {e}")

# ---- concept_member (depends on concept_list) ----
print("\n--- concept_member ---")
fetcher._fetch_concept_list(ctx)

print(f"\n=== ALL DONE in {time.time()-t0:.0f}s ===")
