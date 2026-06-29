"""下载最近一个月全量基金净值/持仓/ETF行情数据"""
from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta

import pandas as pd

from analysis_v2.core.config import MARKET_DATA_DIR
from analysis_v2.core.schemas import TABLES
from analysis_v2.core.store import StoreManager
from analysis_v2.data.router import AutoDataSource
from analysis_v2.data.tushare_adapter import TushareDataSource

logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(message)s")
logger = logging.getLogger(__name__)

start_date = "2026-04-30"
end_date = "2026-06-29"
store = StoreManager(str(MARKET_DATA_DIR), table_registry=TABLES)
ts = TushareDataSource()
ds = AutoDataSource()

# 1. 读取本地缓存的基金列表
fund_list_dir = MARKET_DATA_DIR / "meta" / "fund_list"
parquet_files = list(fund_list_dir.rglob("*.parquet"))
funds = pd.concat([pd.read_parquet(p) for p in parquet_files], ignore_index=True)
codes = sorted(funds["fund_code"].dropna().unique().tolist())
logger.info("Total fund codes: %d", len(codes))

# 2. 下载 ETF 列表用于过滤
try:
    etf_list = ds.get_etf_list()
    etf_codes_set = set()
    if etf_list is not None and not etf_list.empty:
        for col in ["etf_code", "symbol", "ts_code"]:
            if col in etf_list.columns:
                etf_codes_set.update(etf_list[col].dropna().astype(str).tolist())
                break
    logger.info("ETF codes from etf_list: %d", len(etf_codes_set))
except Exception:
    etf_codes_set = set()

# 3. 下载 fund_nav (Tushare)
logger.info("=== Downloading fund_nav ===")
nav_total = 0
batch = 0
for i, code in enumerate(codes):
    try:
        raw = ts.get_fund_nav(code, start_date=start_date, end_date=end_date)
        if raw is not None and not raw.empty:
            raw = raw.reset_index()
            if "date" in raw.columns:
                raw["date"] = pd.to_datetime(raw["date"]).dt.date
            rename = {}
            if "unit_nav" in raw.columns:
                rename["unit_nav"] = "nav"
            if "accum_nav" in raw.columns:
                rename["accum_nav"] = "acc_nav"
            raw = raw.rename(columns=rename)
            raw["fund_code"] = code
            keep = {"fund_code", "date", "nav", "acc_nav"} & set(raw.columns)
            if "date" in keep:
                store.write("fund_nav", raw[list(keep)])
                nav_total += 1
        batch += 1
        if batch % 100 == 0:
            logger.info("  fund_nav: %d/%d funds processed", i + 1, len(codes))
    except Exception as e:
        logger.debug("fund_nav %s: %s", code, e)
    time.sleep(0.1)
logger.info("fund_nav done: %d/%d funds", nav_total, len(codes))

# 4. 下载 fund_portfolio (Tushare) — 前500只
logger.info("=== Downloading fund_portfolio ===")
pf_total = 0
for i, code in enumerate(codes[:500]):
    try:
        raw = ts.get_fund_portfolio(code)
        if raw is not None and not raw.empty:
            raw = raw.reset_index()
            rename = {}
            if "ts_code" in raw.columns:
                rename["ts_code"] = "symbol"
            if "ann_date" in raw.columns:
                rename["ann_date"] = "date"
            raw = raw.rename(columns=rename)
            raw["fund_code"] = code
            store.write("fund_portfolio", raw)
            pf_total += 1
        if (i + 1) % 100 == 0:
            logger.info("  fund_portfolio: %d/%d funds", i + 1, min(500, len(codes)))
    except Exception as e:
        logger.debug("fund_portfolio %s: %s", code, e)
    time.sleep(0.15)
logger.info("fund_portfolio done: %d funds", pf_total)

# 5. 下载 etf_hist (通过 router/AKShare)
logger.info("=== Downloading etf_hist ===")
etf_total = 0
etf_codes = [c for c in codes if c.endswith((".SH", ".SZ"))]
for i, code in enumerate(etf_codes[:300]):
    try:
        raw = ds.get_etf_hist(code, start_date=start_date, end_date=end_date)
        if raw is not None and not raw.empty:
            raw = raw.reset_index()
            raw["etf_code"] = code
            store.write("etf_hist", raw)
            etf_total += 1
        if (i + 1) % 50 == 0:
            logger.info("  etf_hist: %d/%d ETFs", i + 1, min(300, len(etf_codes)))
    except Exception as e:
        logger.debug("etf_hist %s: %s", code, e)
logger.info("etf_hist done: %d ETFs", etf_total)

logger.info("=" * 40)
logger.info("All done: fund_nav=%d, fund_portfolio=%d, etf_hist=%d", nav_total, pf_total, etf_total)
