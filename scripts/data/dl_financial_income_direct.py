"""补充 financial_income 数据 — 直接调用 akshare API + 并发下载 + upsert（支持断点续传）"""
import os, sys, logging, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("dl_fin_income")

# 全局移除代理，让并行线程不抢 bypass_proxy 锁
for _var in ["http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"]:
    os.environ.pop(_var, None)

import pandas as pd
import akshare as ak
from analysis_v2.data_fetch.fetcher import DataFetcher
from analysis_v2.data_fetch.normalizers import DataNormalizer
from analysis_v2.data_fetch.schemas import get_table_schema

BASE = Path(__file__).resolve().parents[2]

# 预热 akshare
logger.info("Warming up akshare...")
ak.stock_profit_sheet_by_report_em(symbol='SH600000')

fetcher = DataFetcher()
normalizer = DataNormalizer()

# 读取前900只股票
with open(BASE / "data_cache" / "ml_data" / "factors" / "commercial_symbols.txt") as f:
    all_symbols = [l.strip() for l in f if l.strip()][:900]

# 检查已处理的股票（从现有数据中读取）
existing_symbols = set()
try:
    import glob
    files = glob.glob(str(BASE / "data_cache/market_data/quarterly/financial_income/**/*.parquet"), recursive=True)
    for f in files:
        try:
            df = pd.read_parquet(f)
            if 'symbol' in df.columns:
                existing_symbols.update(df['symbol'].unique())
        except:
            pass
    logger.info(f"Found {len(existing_symbols)} existing symbols in financial_income")
except Exception as e:
    logger.warning(f"Could not read existing symbols: {e}")

# 过滤掉已处理的股票（只保留最近日期的数据）
# 但为了安全起见，我们重新处理所有股票（数据会upsert，不会重复）
# 或者只处理缺失的：
symbols_to_process = [s for s in all_symbols if s not in existing_symbols]
if not symbols_to_process:
    logger.info("All symbols already processed!")
    symbols_to_process = all_symbols  # 如果没有缺失的，重新全量处理

logger.info(f"Total symbols to process: {len(symbols_to_process)} (existing: {len(existing_symbols)})")

# 东方财富 API 字段映射（income 表）
EM_FIELD_MAP = {
    "TOTAL_OPERATE_INCOME": "total_revenue",
    "OPERATE_INCOME": "operating_revenue",
    "TOTAL_OPERATE_COST": "total_operating_cost",
    "OPERATE_COST": "operating_cost",
    "SALE_EXPENSE": "sale_expense",
    "MANAGE_EXPENSE": "admin_expense",
    "FINANCE_EXPENSE": "financial_expense",
    "RESEARCH_EXPENSE": "research_expense",
    "OPERATE_PROFIT": "operating_profit",
    "TOTAL_PROFIT": "total_profit",
    "INCOME_TAX": "income_tax_expense",
    "NETPROFIT": "net_profit",
    "PARENT_NETPROFIT": "net_profit_parent",
    "DEDUCT_PARENT_NETPROFIT": "adjusted_net_profit",
    "MINORITY_INTEREST": "minority_interest",
    "BASIC_EPS": "eps",
    "DILUTED_EPS": "diluted_eps",
    "ASSET_IMPAIRMENT_LOSS": "asset_impairment_loss",
    "INVEST_INCOME": "invest_income",
    "NONBUSINESS_INCOME": "non_operating_income",
    "NONBUSINESS_EXPENSE": "non_operating_expense",
    "INTEREST_EXPENSE": "interest_expense",
    "INTEREST_INCOME": "interest_income",
    "FAIRVALUE_INCOME": "fair_value_change_income",
    "OPERATE_NET_INCOME": "operate_net_income",
    "TOTAL_SHARES": "total_shares",
}

EXCLUDE_META_COLS = {
    "SECUCODE", "SECURITY_CODE", "SECURITY_NAME_ABBR", "ORG_CODE",
    "ORG_TYPE", "REPORT_TYPE", "REPORT_DATE_NAME", "SECURITY_TYPE_CODE",
    "NOTICE_DATE", "UPDATE_DATE", "CURRENCY", "OPINION_TYPE",
    "OSOPINION_TYPE", "LISTING_STATE", "REPORT_DATE"
}

START_DATE = pd.Timestamp("2023-01-01")
END_DATE = pd.Timestamp("2026-05-08")


def fetch_income_direct(sym):
    """直接调用 akshare API 获取单只股票的利润表"""
    try:
        # 转换 symbol 格式
        if sym.endswith('.SZ'):
            em_sym = f"SZ{sym[:-3]}"
        elif sym.endswith('.SH'):
            em_sym = f"SH{sym[:-3]}"
        else:
            em_sym = sym

        # 调用东方财富 API
        df = ak.stock_profit_sheet_by_report_em(symbol=em_sym)

        if df is None or df.empty:
            logger.debug(f"Empty data for {sym}")
            return None

        # 设置日期索引
        if "REPORT_DATE" in df.columns:
            df = df.rename(columns={"REPORT_DATE": "date"})
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
            df = df.set_index("date")
        elif "REPORT_DATE_NAME" in df.columns:
            df = df.rename(columns={"REPORT_DATE_NAME": "date"})
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
            df = df.set_index("date")

        # 过滤日期范围
        df = df[(df.index >= START_DATE) & (df.index <= END_DATE)]
        if df.empty:
            logger.debug(f"No data in date range for {sym}")
            return None

        # 数值类型转换
        for col in df.columns:
            if col not in EXCLUDE_META_COLS:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        # 字段映射
        new_cols = {}
        for old, new in EM_FIELD_MAP.items():
            if old in df.columns:
                new_cols[new] = df[old]
        if new_cols:
            df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)

        # 使用 normalizer 规范化
        df = normalizer.normalize("financial_income", df, {"symbol": sym})

        if df.empty:
            return None

        # 确保 report_type 不为空
        if "report_type" in df.columns and df["report_type"].isna().all():
            df["report_type"] = "quarterly"

        return df

    except Exception as e:
        logger.debug(f"fetch_income_direct {sym}: {e}")
        return None


def process_and_save_batch(batch_rows, schema, batch_num):
    """处理并保存一批数据"""
    if not batch_rows:
        logger.warning(f"Batch {batch_num}: NO DATA")
        return None

    combined = pd.concat(batch_rows, ignore_index=True)
    combined = combined.drop_duplicates(subset=schema.primary_key, keep="last")

    # 只保留 schema 中定义的列
    keep_cols = list(schema.schema.keys())
    combined = combined[[c for c in keep_cols if c in combined.columns]]

    # 日期列转换
    if "report_date" in combined.columns:
        combined["report_date"] = pd.to_datetime(combined["report_date"], errors="coerce")
    if "announce_date" in combined.columns:
        combined["announce_date"] = pd.to_datetime(combined["announce_date"], errors="coerce")

    # report_type 默认值
    if "report_type" in combined.columns and combined["report_type"].isna().all():
        combined["report_type"] = "quarterly"

    # 数值列类型转换
    for col in combined.columns:
        if col in ("report_date", "announce_date"):
            continue
        dt = combined[col].dtype
        if hasattr(dt, 'numpy_dtype'):
            try:
                combined[col] = combined[col].astype(dt.numpy_dtype)
            except Exception:
                combined[col] = pd.to_numeric(combined[col], errors="coerce")
        elif dt == pd.StringDtype():
            combined[col] = combined[col].astype(object)
        elif dt == object:
            if col in ("symbol", "report_type"):
                continue
            try:
                combined[col] = pd.to_numeric(combined[col], errors="coerce").astype("float64")
            except Exception:
                pass

    # 写入数据
    try:
        fetcher._upsert_write("financial_income", combined)
        logger.info(f"Batch {batch_num}: SAVED — {len(combined)} rows, {combined['symbol'].nunique()} symbols")
        return combined
    except Exception as e:
        logger.error(f"Batch {batch_num}: upsert failed: {e}")
        logger.info(f"Falling back to direct parquet write (batch {batch_num}, {len(combined)} rows)")
        out = Path(BASE / f"data_cache/market_data/quarterly/financial_income/batch_{batch_num}.parquet")
        out.parent.mkdir(parents=True, exist_ok=True)
        combined.to_parquet(out)
        logger.info(f"Batch {batch_num}: saved to {out}")
        return combined


def main():
    schema = get_table_schema("financial_income")
    
    # 如果已经有200只的数据，只处理剩余的
    if len(existing_symbols) >= 200 and len(symbols_to_process) < len(all_symbols):
        logger.info(f"Resuming from {len(existing_symbols)} existing symbols, processing {len(symbols_to_process)} remaining...")
    else:
        logger.info(f"Full download: {len(symbols_to_process)} symbols")
    
    logger.info(f"Downloading financial_income ({len(symbols_to_process)} symbols, workers=8, batch=100)...")
    t0 = time.time()

    all_results = []
    BATCH_SIZE = 100  # 减小批次大小，避免超时
    total_batches = (len(symbols_to_process) + BATCH_SIZE - 1) // BATCH_SIZE

    for batch_idx in range(total_batches):
        batch_start = batch_idx * BATCH_SIZE
        batch_end = min(batch_start + BATCH_SIZE, len(symbols_to_process))
        batch = symbols_to_process[batch_start:batch_end]

        logger.info(f"Starting batch {batch_idx + 1}/{total_batches} ({len(batch)} symbols)...")
        batch_rows = []
        done = 0

        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = {pool.submit(fetch_income_direct, sym): sym for sym in batch}
            for f in as_completed(futures):
                result = f.result()
                if result is not None:
                    batch_rows.append(result)
                done += 1
                if done % 25 == 0:
                    logger.info(f"  Batch {batch_idx + 1}: {done}/{len(batch)} done, {len(batch_rows)} have data")

        # 处理并保存本批数据
        if batch_rows:
            batch_df = process_and_save_batch(batch_rows, schema, batch_idx + 1)
            if batch_df is not None:
                all_results.append(batch_df)

        elapsed = time.time() - t0
        rate = batch_end / elapsed if elapsed > 0 else 0
        logger.info(f"  Progress: {batch_end}/{len(symbols_to_process)} symbols, {elapsed:.0f}s ({rate:.1f} sym/s)")

        # 批次间休息，避免 API 速率限制
        if batch_idx < total_batches - 1:
            logger.info("Sleeping 1s before next batch...")
            time.sleep(1)

    # 最终统计
    logger.info("=" * 60)
    logger.info("FINAL SUMMARY:")
    
    # 读取所有数据（包括之前已有的）
    try:
        import glob
        files = glob.glob(str(BASE / "data_cache/market_data/quarterly/financial_income/**/*.parquet"), recursive=True)
        if files:
            all_dfs = []
            for f in files:
                try:
                    all_dfs.append(pd.read_parquet(f))
                except:
                    pass
            if all_dfs:
                final_df = pd.concat(all_dfs, ignore_index=True)
                final_df = final_df.drop_duplicates(subset=schema.primary_key, keep="last")
                logger.info(f"  Total rows: {len(final_df)}")
                logger.info(f"  Total symbols: {final_df['symbol'].nunique()}")
                if 'report_date' in final_df.columns:
                    logger.info(f"  Date range: {final_df['report_date'].min()} to {final_df['report_date'].max()}")
    except Exception as e:
        logger.error(f"Could not read final data: {e}")
    
    logger.info(f"  Time elapsed: {time.time() - t0:.0f}s")
    logger.info("ALL DONE")


if __name__ == "__main__":
    main()
