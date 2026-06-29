"""批量下载基金数据（Tushare 直接下载，跳过路由器避免 EastMoney 超时）
用法:
    uv run python scripts/data/bulk_fund_download.py
"""
from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from analysis_v2.core.config import MARKET_DATA_DIR
from analysis_v2.core.schemas import TABLES
from analysis_v2.core.store import StoreManager
from analysis_v2.data.tushare_adapter import TushareDataSource
from analysis_v2.data_download.normalizers import DataNormalizer

logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(message)s")
logger = logging.getLogger(__name__)

store = StoreManager(str(MARKET_DATA_DIR), table_registry=TABLES)
norm = DataNormalizer()
ts = TushareDataSource()

start_date = (datetime.now() - timedelta(days=60)).strftime("%Y-%m-%d")
end_date = datetime.now().strftime("%Y-%m-%d")

_RATE_SLEEP = 0.15  # ≤500 calls/min → ~400/min safe


def upsert_partitioned(table: str, df: pd.DataFrame, partition_col: str):
    for pv in df[partition_col].unique():
        if pd.isna(pv):
            continue
        str_pv = pv.strftime("%Y-%m-%d") if isinstance(pv, pd.Timestamp) else str(pv)
        part = df[df[partition_col] == pv]
        store.upsert_write(table, part, partition_value=str_pv)


def get_sh_sz_codes() -> list[str]:
    fund_list_dir = MARKET_DATA_DIR / "meta" / "fund_list"
    parquet_files = list(fund_list_dir.rglob("*.parquet"))
    funds = pd.concat([pd.read_parquet(p) for p in parquet_files], ignore_index=True)
    codes = sorted(funds["fund_code"].dropna().unique().tolist())
    return [c for c in codes if c.endswith((".SH", ".SZ"))]


def download_table(
    table: str,
    fetch_fn,
    context_key: str,
    partition_col: str,
    existing_funds: set[str] | None = None,
):
    codes = get_sh_sz_codes()
    remaining = [c for c in codes if existing_funds is None or c not in existing_funds]
    logger.info("=== %s: %d codes ===", table, len(remaining))
    total = 0
    for i, code in enumerate(remaining):
        try:
            raw = fetch_fn(code)
            if raw is not None and not raw.empty:
                raw = raw.reset_index()
                df = norm.normalize(table, raw, {context_key: code})
                if not df.empty:
                    upsert_partitioned(table, df, partition_col)
                    total += 1
            if (i + 1) % 100 == 0:
                logger.info("  %s: %d/%d (ok=%d)", table, i + 1, len(remaining), total)
        except Exception as e:
            emsg = str(e)
            if "频率超限" in emsg:
                logger.warning("  %s: rate limited at %d, sleeping 60s...", table, i)
                time.sleep(60)
                continue
            logger.debug("%s %s: %s", table, code, emsg)
        time.sleep(_RATE_SLEEP)
    logger.info("%s done: %d/%d", table, total, len(remaining))
    return total


# 1. fund_nav
existing_nav = store.read("fund_nav")
done_nav = set(existing_nav["fund_code"].unique()) if existing_nav is not None and not existing_nav.empty else set()
nav_ok = download_table(
    "fund_nav",
    lambda c: ts.get_fund_nav(c, start_date=start_date, end_date=end_date),
    "fund_code", "date", done_nav,
)

# 2. etf_hist
existing_etf = store.read("etf_hist")
done_etf = set(existing_etf["etf_code"].unique()) if existing_etf is not None and not existing_etf.empty else set()
etf_ok = download_table(
    "etf_hist",
    lambda c: ts.get_etf_hist(c, start_date=start_date, end_date=end_date),
    "etf_code", "date", done_etf,
)

# 3. fund_portfolio
existing_pf = store.read("fund_portfolio")
done_pf = set(existing_pf["fund_code"].unique()) if existing_pf is not None and not existing_pf.empty else set()
pf_ok = download_table(
    "fund_portfolio",
    lambda c: ts.get_fund_portfolio(c),
    "fund_code", "date", done_pf,
)

logger.info("=" * 40)
logger.info("All done: nav=%d, etf=%d, portfolio=%d", nav_ok, etf_ok, pf_ok)
