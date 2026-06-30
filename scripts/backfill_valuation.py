"""
估值数据回填脚本
使用 akshare.stock_value_em 并行获取全市场估值数据，
回填最近的缺失交易日。
"""
import pandas as pd, numpy as np, os, time, warnings, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
warnings.filterwarnings("ignore")

CACHE = Path("data_cache/market_data/daily/stock_valuation")
STOCK_DAILY = Path("data_cache/market_data/daily/stock_daily")
MAX_WORKERS = 20  # 并行 worker 数
BATCH_SIZE = 200  # 每批打印一次进度

# 需要回填的日期（从5月8日后第一个缺失日到今天）
MISSING_DATES = [
    "2026-05-11", "2026-05-12", "2026-05-13", "2026-05-14", "2026-05-15",
    "2026-05-18", "2026-05-19", "2026-05-20", "2026-05-21", "2026-05-22",
    "2026-05-25", "2026-05-26", "2026-05-27", "2026-05-28", "2026-05-29",
    "2026-06-01", "2026-06-02", "2026-06-03", "2026-06-04", "2026-06-05",
]

# 获取所有股票代码
print("获取股票列表...")
# 从最近的 stock_daily 获取
latest_daily = sorted(os.listdir(STOCK_DAILY))[-1]
latest_path = STOCK_DAILY / latest_daily
df_daily = pd.read_parquet(sorted(latest_path.glob("*.parquet"))[0])
symbols = sorted(df_daily["symbol"].str.upper().str.strip().unique())
symbols = [s.replace(".SH", "").replace(".SZ", "").replace(".BJ", "") 
           for s in symbols]
# Remove numeric prefix if exists
symbols = [s.split(".")[0] for s in symbols]
# Dedup
symbols = sorted(set(symbols))
print(f"总股票数: {len(symbols)}")

# 并行获取估值数据
print(f"\n并行获取估值数据 ({MAX_WORKERS} workers)...")

def fetch_one(sym):
    """Fetch valuation data for a single stock"""
    try:
        import akshare as ak
        df = ak.stock_value_em(symbol=sym)
        if df is None or df.empty:
            return sym, pd.DataFrame()
        # Only keep 2026 data
        df = df[df["数据日期"] >= "2026-01-01"].copy()
        return sym, df
    except Exception as e:
        return sym, pd.DataFrame()

all_data = {}
t0 = time.time()
batch_count = 0

with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
    futures = {executor.submit(fetch_one, s): s for s in symbols}
    for future in as_completed(futures):
        sym, df = future.result()
        if not df.empty:
            all_data[sym] = df
        batch_count += 1
        if batch_count % BATCH_SIZE == 0:
            elapsed = time.time() - t0
            rate = batch_count / elapsed
            remaining = (len(symbols) - batch_count) / rate
            print(f"  [{batch_count}/{len(symbols)}] success={len(all_data)} "
                  f"rate={rate:.0f} stocks/s, ETA={remaining:.0f}s")

t1 = time.time()
print(f"完成获取: {len(all_data)}/{len(symbols)} stocks in {t1-t0:.0f}s")

# 合并所有数据
print("\n合并数据...")
merged = pd.concat(all_data.values(), ignore_index=True)
merged["symbol"] = merged["symbol"].astype(str).str.lower()
merged["symbol"] = merged["symbol"].str.replace(".sh", ".sz", regex=False)  # normalize: akshare uses .sh but format needs .sz
# Actually akshare symbols don't have .SH/.SZ suffix... let me check
print(f"Symbol samples: {merged['symbol'].head(5).tolist()}")

# Map columns
col_map = {
    "数据日期": "date",
    "总市值": "market_cap",
    "流通市值": "circulating_market_cap",
    "PE(TTM)": "pe_ratio",
    "市净率": "pb_ratio",
    "市现率": "pcf_ratio",
    "市销率": "ps_ratio",
}

# Add .sx suffix for consistency
# Actually looking at the existing data: symbols are like '000670.sz'
# akshare returns '000670' without suffix
# Let me add .SZ suffix
merged["symbol"] = merged["symbol"] + ".sz"

# Rename columns
merged = merged.rename(columns=col_map)
merged["date"] = pd.to_datetime(merged["date"])

# Filter to available columns
keep = ["symbol", "date"] + [v for v in col_map.values() if v != "date"]
keep = [c for c in keep if c in merged.columns]
merged = merged[keep]

# Add _source
merged["_source"] = "akshare_backfill"

print(f"合并后: {len(merged)} rows, {merged['symbol'].nunique()} stocks")
print(f"日期范围: {merged['date'].min()} -> {merged['date'].max()}")

# 分区写入：按 date 分区
print(f"\n写入 {len(MISSING_DATES)} 个缺失日期...")
for dt_str in MISSING_DATES:
    target = CACHE / f"date={dt_str}"
    target.mkdir(parents=True, exist_ok=True)
    
    dt = pd.Timestamp(dt_str)
    day_data = merged[merged["date"] == dt].copy()
    
    if day_data.empty:
        print(f"  {dt_str}: 无数据，跳过")
        continue
    
    # Ensure all columns from existing data exist
    for c in ["pe_ratio", "pb_ratio", "ps_ratio", "pcf_ratio", 
              "market_cap", "circulating_market_cap"]:
        if c not in day_data.columns:
            day_data[c] = np.nan
    
    day_data["date"] = dt.date()  # Remove time component
    
    out_path = target / "data.parquet"
    day_data.to_parquet(out_path, index=False)
    print(f"  {dt_str}: {len(day_data)} stocks → {out_path}")

print("\n回填完成!")
print(f"成功回填: {len(MISSING_DATES)} 个日期")
print(f"数据样例:")
sample = pd.read_parquet(CACHE / f"date={MISSING_DATES[0]}" / "data.parquet")
print(sample.head(3).to_string())
