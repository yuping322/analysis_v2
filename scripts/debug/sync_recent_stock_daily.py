"""
补充最近日期的 stock_daily 数据 (使用腾讯 API, 速度更快)
"""

import pandas as pd
import numpy as np
import akshare as ak
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
import warnings
warnings.filterwarnings("ignore")

CACHE_DIR = Path("/Users/fengzhi/Downloads/git2/analysis_v2/data_cache")
OUTPUT_DIR = CACHE_DIR / "market_data" / "daily" / "stock_daily"

# 已有股票列表(从最近的数据获取)
existing = pd.read_parquet(OUTPUT_DIR / "date=2026-06-26" / "data.parquet")
symbols = existing["symbol"].tolist()
print(f"已有股票数: {len(symbols)}")

# 需要补充的日期
TARGET_DATES = ["2026-06-29", "2026-06-30"]

def to_tx_symbol(s):
    """001399.sz -> sz000001"""
    code, mkt = s.split(".")
    return f"{mkt.lower()}{code}"

def fetch_one(s):
    tx_sym = to_tx_symbol(s)
    try:
        df = ak.stock_zh_a_hist_tx(
            symbol=tx_sym,
            start_date="20260629",
            end_date="20260630",
            adjust="qfq",
        )
        if df is None or df.empty:
            return None
        # 转换字段
        df = df.rename(columns={"date": "date", "open": "open", "close": "close",
                                "high": "high", "low": "low", "amount": "volume"})
        df["date"] = pd.to_datetime(df["date"])
        df["volume"] = df["volume"] * 100
        df["amount"] = (df["volume"] * df["close"]).round(2)
        df["pre_close"] = np.nan
        df["change"] = np.nan
        df["change_pct"] = np.nan
        df["amplitude"] = np.nan
        df["turnover_rate"] = np.nan
        df["symbol"] = s
        df["adjust"] = "qfq"
        df["_source"] = None
        return df
    except Exception as e:
        return None

t0 = time.time()
results = []
errors = 0

with ThreadPoolExecutor(max_workers=8) as executor:
    futures = {executor.submit(fetch_one, s): s for s in symbols}
    for i, fut in enumerate(as_completed(futures)):
        r = fut.result()
        if r is not None:
            results.append(r)
        else:
            errors += 1
        if (i + 1) % 500 == 0:
            print(f"  进度: {i+1}/{len(symbols)}, 成功: {len(results)}, 失败: {errors}, 用时: {time.time()-t0:.1f}s")

print(f"总耗时: {time.time()-t0:.1f}s")
print(f"成功: {len(results)}, 失败: {errors}")

# 合并并保存
all_df = pd.concat(results, ignore_index=True)
print(f"总行数: {len(all_df)}")
print(f"日期: {all_df['date'].unique()}")

# 按日期保存
for d in TARGET_DATES:
    d_df = all_df[all_df["date"] == pd.to_datetime(d)].copy()
    out_dir = OUTPUT_DIR / f"date={d}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "data.parquet"
    d_df.to_parquet(out_path)
    print(f"  保存 {d}: {len(d_df)} 行 -> {out_path}")

print("完成")
