"""补充 financial_cashflow 数据 — 分批并发下载 + 按日期过滤"""
import os
import sys
import logging
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("dl_cashflow")

# 全局移除代理，让并行线程不抢 bypass_proxy 锁
for _var in ["http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"]:
    os.environ.pop(_var, None)

import pandas as pd
import akshare as ak
from analysis_v2.data.router import AutoDataSource
from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.data_fetch.fetcher import DataFetcher
from analysis_v2.data_fetch.normalizers import DataNormalizer
from analysis_v2.data_fetch.schemas import get_table_schema
from analysis_v2.data.utils import bypass_proxy

BASE = Path(__file__).resolve().parents[2]

# 预热 akshare
ak.stock_cash_flow_sheet_by_report_em(symbol='SH600000')

ds = AutoDataSource(cache_ttl=300)
DataSourceContext.set_data_source(ds)

fetcher = DataFetcher()
normalizer = DataNormalizer()

with open(BASE / "data_cache" / "ml_data" / "factors" / "commercial_symbols.txt") as f:
    all_symbols = [l.strip() for l in f if l.strip()]

# 全部股票
logger.info(f"Total commercial symbols: {len(all_symbols)}")
logger.info(f"Total symbols to process: {len(all_symbols)}")

# 日期范围
START_DATE = "2023-01-01"
END_DATE = "2026-05-08"

NUMERIC_TYPES = {"float64", "float32", "int64", "int32", "Int64", "Int32"}

def fetch_one(sym):
    """获取单只股票的现金流量表数据"""
    try:
        # 标准化符号
        norm_sym = sym.split(".")[0] if "." in sym else sym
        if norm_sym.startswith("6"):
            em_symbol = f"SH{norm_sym}"
        else:
            em_symbol = f"SZ{norm_sym}"

        # 直接调用 akshare API
        with bypass_proxy():
            raw = ak.stock_cash_flow_sheet_by_report_em(symbol=em_symbol)

        if raw is None or raw.empty:
            logger.debug(f"Empty data for {sym}")
            return None

        # 使用 adapter 的规范化逻辑
        # 将 REPORT_DATE 设为索引
        if "REPORT_DATE" in raw.columns:
            raw = raw.rename(columns={"REPORT_DATE": "date"})
            raw["date"] = pd.to_datetime(raw["date"], errors="coerce")
            raw = raw.set_index("date")
        elif "REPORT_DATE_NAME" in raw.columns:
            raw = raw.rename(columns={"REPORT_DATE_NAME": "date"})
            raw["date"] = pd.to_datetime(raw["date"], errors="coerce")
            raw = raw.set_index("date")

        # 字段映射
        field_map = {
            "NETCASH_OPERATE": "operating_cf",
            "SALES_SERVICES": "goods_service_cash",
            "NETCASH_INVEST": "investing_cf",
            "NETCASH_FINANCE": "financing_cf",
            "CCE_ADD": "net_increase_cash",
        }
        new_cols = {new: raw[old] for old, new in field_map.items() if old in raw.columns}
        if new_cols:
            raw = pd.concat([raw, pd.DataFrame(new_cols, index=raw.index)], axis=1)

        # 保留标准列
        standard_cols = ["operating_cf", "investing_cf", "financing_cf", "goods_service_cash", "net_increase_cash"]
        raw = raw[[c for c in standard_cols if c in raw.columns]]

        if raw.empty:
            return None

        # 日期过滤
        raw = raw.reset_index()
        raw = raw[(raw["date"] >= START_DATE) & (raw["date"] <= END_DATE)]

        if raw.empty:
            return None

        # 使用 DataNormalizer 规范化
        df = normalizer.normalize("financial_cashflow", raw, {"symbol": sym})

        if df.empty:
            return None

        # 类型转换
        schema_def = get_table_schema("financial_cashflow")
        for col, dtype in schema_def.schema.items():
            if col not in df.columns:
                continue
            if dtype in ("float64", "float32"):
                df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
            elif dtype in ("date", "timestamp", "datetime"):
                df[col] = pd.to_datetime(df[col], errors="coerce")

        if "report_type" in df.columns and df["report_type"].isna().all():
            df["report_type"] = "quarterly"

        return df

    except Exception as e:
        logger.debug(f"fetch_one {sym}: {e}")
        return None


def process_batch(batch_symbols, batch_idx):
    """处理一批股票"""
    logger.info(f"Batch {batch_idx}: Processing {len(batch_symbols)} symbols with 8 workers...")
    batch_rows = []
    done = 0
    errors = 0

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(fetch_one, sym): sym for sym in batch_symbols}
        for f in as_completed(futures):
            sym = futures[f]
            try:
                result = f.result()
                if result is not None and not result.empty:
                    batch_rows.append(result)
                done += 1
            except Exception as e:
                logger.warning(f"Error processing {sym}: {e}")
                errors += 1
                done += 1

            # 每完成10只股票打印进度
            if done % 10 == 0:
                logger.info(f"  Batch {batch_idx}: {done}/{len(batch_symbols)} done, {len(batch_rows)} frames collected")

    if batch_rows:
        combined = pd.concat(batch_rows, ignore_index=True)
        schema = get_table_schema("financial_cashflow")

        # 去重
        combined = combined.drop_duplicates(subset=schema.primary_key, keep="last")

        # 保留 schema 中的列
        keep_cols = [c for c in schema.schema.keys() if c in combined.columns]
        combined = combined[keep_cols]

        # 日期类型转换
        if "report_date" in combined.columns:
            combined["report_date"] = pd.to_datetime(combined["report_date"], errors="coerce")
        if "announce_date" in combined.columns:
            combined["announce_date"] = pd.to_datetime(combined["announce_date"], errors="coerce")

        # report_type 默认值
        if "report_type" in combined.columns and combined["report_type"].isna().all():
            combined["report_type"] = "quarterly"

        # 数值列转换
        for col in combined.columns:
            if col in ("report_date", "announce_date"):
                continue
            dt = combined[col].dtype
            if dt == object:
                if col in ("symbol", "report_type"):
                    continue
                try:
                    combined[col] = pd.to_numeric(combined[col], errors="coerce").astype("float64")
                except Exception:
                    pass

        try:
            fetcher._upsert_write("financial_cashflow", combined)
            logger.info(f"Batch {batch_idx}: WRITTEN — {len(combined)} rows for {combined['symbol'].nunique()} symbols")
            return combined
        except Exception as e:
            logger.error(f"Batch {batch_idx}: upsert failed: {e}")
            return combined
    else:
        logger.warning(f"Batch {batch_idx}: NO DATA")
        return pd.DataFrame()


# 主程序
all_data = []
BATCH_SIZE = 200

for batch_idx, batch_start in enumerate(range(0, len(all_symbols), BATCH_SIZE), 1):
    batch = all_symbols[batch_start:batch_start + BATCH_SIZE]
    result = process_batch(batch, batch_idx)
    if not result.empty:
        all_data.append(result)

    # 批次间休息，避免API速率限制
    if batch_idx < 5:
        logger.info(f"Sleeping 1s between batches...")
        time.sleep(1)

# 统计结果
if all_data:
    final = pd.concat(all_data, ignore_index=True)
    logger.info(f"=== FINAL ===")
    logger.info(f"Total symbols with data: {final['symbol'].nunique()}/{len(all_symbols)}")
    logger.info(f"Total rows: {len(final)}")
else:
    logger.warning("No data collected at all")

logger.info("ALL DONE")
