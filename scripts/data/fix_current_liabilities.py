"""修复 current_liabilities（流动负债）全部为 NaN

根因: akshare_adapter.py:899 standard_cols 缺少 "current_liabilities"，导致字段被过滤掉。
已在 akshare_adapter.py:900 添加 "current_liabilities" 修复。

本脚本对已有存储数据进行回填:
- 使用 Sina API (ak.stock_financial_report_sina) 重新获取资产负债表
- 提取流动负债合计 → current_liabilities
- 合并回已存储的 Parquet 文件
"""
import os, sys, logging, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from glob import glob

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("fix_cl")

for _var in ["http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"]:
    os.environ.pop(_var, None)

import pandas as pd
import akshare as ak
from analysis_v2.data.utils import bypass_proxy

BASE = Path(__file__).resolve().parents[2]
SYMS_FILE = BASE / "data_cache" / "ml_data" / "factors" / "commercial_symbols.txt"
BALANCE_FILE = BASE / "data_cache" / "market_data" / "quarterly" / "financial_balance" / "data.parquet"
BALANCE_DIR = BASE / "data_cache" / "market_data" / "quarterly" / "financial_balance"

PK = ["symbol", "report_date", "report_type"]
CL_COL = "current_liabilities"

# Warmup
ak.stock_financial_report_sina(stock="sh600000", symbol="资产负债表")

def fetch_one(sym: str):
    try:
        norm = sym.split(".")[0]
        sina_symbol = f"sh{norm}" if norm.startswith("6") else f"sz{norm}"
        with bypass_proxy():
            raw = ak.stock_financial_report_sina(stock=sina_symbol, symbol="资产负债表")
        if raw is None or raw.empty:
            return None
        if "流动负债合计" not in raw.columns:
            logger.debug(f"{sym}: 流动负债合计 not in Sina response (financial stock?)")
            return None
        dates = pd.to_datetime(raw.get("报告日", raw.index), errors="coerce")
        df = pd.DataFrame({
            "symbol": sym,
            "report_date": dates.dt.date if hasattr(dates.dt, "date") else dates,
            "report_type": "quarterly",
            CL_COL: pd.to_numeric(raw["流动负债合计"], errors="coerce"),
        })
        df = df.dropna(subset=[CL_COL, "report_date"])
        return df
    except Exception as e:
        logger.debug(f"{sym}: {e}")
        return None


def main():
    with open(SYMS_FILE) as f:
        all_symbols = [l.strip() for l in f if l.strip()]

    existing = pd.read_parquet(BALANCE_FILE)
    logger.info(f"Existing: {len(existing)} rows, {existing['symbol'].nunique()} symbols")
    logger.info(f"current_liabilities non-null: {existing[CL_COL].notna().sum()}/{len(existing)} ({100*existing[CL_COL].notna().sum()/len(existing):.1f}%)")

    t0 = time.time()
    all_rows = []
    done = 0
    BATCH = 100
    with ThreadPoolExecutor(max_workers=8) as pool:
        for batch_start in range(0, len(all_symbols), BATCH):
            batch = all_symbols[batch_start:batch_start + BATCH]
            futures = {pool.submit(fetch_one, sym): sym for sym in batch}
            for f in as_completed(futures):
                result = f.result()
                if result is not None and not result.empty:
                    all_rows.append(result)
                done += 1
                if done % 50 == 0:
                    total = sum(len(r) for r in all_rows)
                    rate = done / (time.time() - t0) if time.time() > t0 else 0
                    logger.info(f"  [{done}/{len(all_symbols)}] {total} rows, {rate:.1f} sym/s")

    if not all_rows:
        logger.warning("No data fetched")
        return

    nd = pd.concat(all_rows, ignore_index=True)
    nd = nd.drop_duplicates(subset=PK, keep="last")
    logger.info(f"Fetched {len(nd)} rows for {nd['symbol'].nunique()} symbols in {time.time()-t0:.0f}s")

    old = existing.drop(columns=[CL_COL], errors="ignore")
    merged = old.merge(nd, on=PK, how="left")
    merged[CL_COL] = merged[CL_COL].fillna(pd.NA)

    before = existing[CL_COL].notna().sum()
    merged.to_parquet(BALANCE_FILE)
    after = merged[CL_COL].notna().sum()
    logger.info(f"data.parquet: {before}/{len(existing)} → {after}/{len(merged)} non-null ({100*after/len(merged):.1f}%)")

    # Also update partition files
    for p in glob(str(BALANCE_DIR / "report_date=*" / "*.parquet")):
        try:
            part = pd.read_parquet(p)
            part_merged = part.drop(columns=[CL_COL], errors="ignore").merge(nd, on=PK, how="left")
            part_merged[CL_COL] = part_merged[CL_COL].fillna(pd.NA)
            part_merged = part_merged[part.columns.intersection(part_merged.columns)]
            part_merged.to_parquet(p)
        except Exception as e:
            logger.debug(f"Partition {p}: {e}")

    logger.info("DONE")


if __name__ == "__main__":
    main()
