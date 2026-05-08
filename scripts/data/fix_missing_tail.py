"""补全 balance(4) + cashflow(13) 中缺失的目标股票"""
import os, sys, logging, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("fix_tail")

for _var in ["http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"]:
    os.environ.pop(_var, None)

import pandas as pd
import akshare as ak
from analysis_v2.data_fetch.fetcher import DataFetcher
from analysis_v2.data_fetch.normalizers import DataNormalizer
from analysis_v2.data_fetch.schemas import get_table_schema
from analysis_v2.data.utils import bypass_proxy

BASE = Path(__file__).resolve().parents[2]
fetcher = DataFetcher()
normalizer = DataNormalizer()

# 目标股票
with open(BASE / "data_cache" / "ml_data" / "factors" / "commercial_symbols.txt") as f:
    all_symbols = [l.strip() for l in f if l.strip()]

# 检查现有数据
def get_existing(table, col="symbol"):
    base = BASE / "data_cache" / "market_data" / "quarterly" / table
    dfs = []
    for p in base.rglob("*.parquet"):
        try:
            df = pd.read_parquet(p)
            if col in df.columns:
                dfs.append(df)
        except:
            pass
    if dfs:
        combined = pd.concat(dfs, ignore_index=True)
        combined["report_date"] = pd.to_datetime(combined["report_date"], errors="coerce")
        recent = combined[combined["report_date"] >= "2023-01-01"]
        return set(recent[col].unique())
    return set()

def to_em_symbol(sym):
    ns = sym.split(".")[0]
    return f"SH{ns}" if ns.startswith("6") else f"SZ{ns}"

# 预热
logger.info("Warming up akshare...")
ak.stock_balance_sheet_by_report_em(symbol="SH600000")
ak.stock_cash_flow_sheet_by_report_em(symbol="SH600000")

# 对每个表找出缺失股票并抓取
def fetch_and_save(table, api_func, existing_syms):
    missing = [s for s in all_symbols if s not in existing_syms]
    if not missing:
        logger.info(f"{table}: 全部已覆盖，无需补全")
        return

    logger.info(f"{table}: 缺失 {len(missing)} 只 -> {missing}")
    schema = get_table_schema(table)
    rows = []

    for sym in missing:
        try:
            em_sym = to_em_symbol(sym)
            with bypass_proxy():
                raw = api_func(symbol=em_sym)
            if raw is None or raw.empty:
                continue

            if "REPORT_DATE" in raw.columns:
                raw = raw.rename(columns={"REPORT_DATE": "date"})
                raw["date"] = pd.to_datetime(raw["date"], errors="coerce")
                raw = raw.set_index("date")
            elif "REPORT_DATE_NAME" in raw.columns:
                raw = raw.rename(columns={"REPORT_DATE_NAME": "date"})
                raw["date"] = pd.to_datetime(raw["date"], errors="coerce")
                raw = raw.set_index("date")

            # Filter recent
            raw = raw.reset_index()
            raw = raw[(raw["date"] >= "2023-01-01") & (raw["date"] <= "2026-05-08")]
            if raw.empty:
                continue
            raw = raw.rename(columns={"date": "report_date"})

            df = normalizer.normalize(table, raw, {"symbol": sym})
            if not df.empty:
                for col, dtype in schema.schema.items():
                    if col not in df.columns:
                        continue
                    if dtype in ("float64", "float32"):
                        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
                    elif dtype in ("date", "timestamp", "datetime"):
                        df[col] = pd.to_datetime(df[col], errors="coerce")
                if "report_type" in df.columns and df["report_type"].isna().all():
                    df["report_type"] = "quarterly"
                rows.append(df)
                logger.info(f"  {table} {sym}: {len(df)} rows")

        except Exception as e:
            logger.debug(f"  {table} {sym}: {e}")

    if rows:
        combined = pd.concat(rows, ignore_index=True)
        combined = combined.drop_duplicates(subset=schema.primary_key, keep="last")
        keep = [c for c in schema.schema.keys() if c in combined.columns]
        combined = combined[keep]
        try:
            fetcher._upsert_write(table, combined)
            logger.info(f"{table}: 已写入 {len(combined)} 行, {combined['symbol'].nunique()} 只")
        except Exception as e:
            logger.error(f"{table}: upsert失败: {e}")
            out = BASE / f"data_cache/market_data/quarterly/{table}/fix_tail.parquet"
            out.parent.mkdir(parents=True, exist_ok=True)
            combined.to_parquet(out)
            logger.info(f"{table}: 已保存到 {out}")

# Balance missing
existing_bal = get_existing("financial_balance")
fetch_and_save("financial_balance", ak.stock_balance_sheet_by_report_em, existing_bal)

# Cashflow missing
existing_cf = get_existing("financial_cashflow")
fetch_and_save("financial_cashflow", ak.stock_cash_flow_sheet_by_report_em, existing_cf)

logger.info("Balance + Cashflow 缺失数据补全完成")
