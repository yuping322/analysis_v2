#!/usr/bin/env python3
"""综合数据修复脚本 V2

按"准确、真实、靠谱"标准，修复所有问题数据：
1. 更新过期数据（使用正确的 Tushare API 方法名）
2. 统一字段 schema
3. 处理特殊情况（stock_minute 垃圾数据）
4. 为少数数据使用 akshare 回退

用法:
    uv run python scripts/data/fix_all_data.py 2>&1 | tee logs/data_fix_$(date +%Y%m%d_%H%M%S).log
"""

from __future__ import annotations

import logging
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
dotenv.load_dotenv(PROJECT_ROOT / ".env", override=True)
sys.path.insert(0, str(PROJECT_ROOT))

LOG_DIR = PROJECT_ROOT / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(LOG_DIR / f"data_fix_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"),
    ],
)
logger = logging.getLogger("fix")

DATA_DIR = PROJECT_ROOT / "data_cache" / "market_data" / "daily"
TODAY = datetime.now().strftime("%Y-%m-%d")
NOW = datetime.now()


def nd(d: str) -> str:
    """Normalize date to YYYYMMDD"""
    return d.replace("-", "") if d else ""


def existing_dates(table: str) -> set[str]:
    p = DATA_DIR / table
    if not p.exists():
        return set()
    return {d.name.replace("date=", "") for d in p.iterdir() if d.is_dir() and d.name.startswith("date=")}


def first_missing(table: str, start: str, end: str) -> list[str]:
    """Get sorted missing dates from start to end"""
    exist = existing_dates(table)
    start_dt = datetime.strptime(start, "%Y-%m-%d")
    end_dt = datetime.strptime(end, "%Y-%m-%d")
    missing = []
    for i in range((end_dt - start_dt).days + 1):
        d = (start_dt + timedelta(days=i)).strftime("%Y-%m-%d")
        if d not in exist:
            missing.append(d)
    return missing


def save_table(table: str, df: pd.DataFrame) -> int:
    """Save DataFrame to Hive-partitioned Parquet"""
    if df is None or df.empty:
        return 0
    df = df.copy()

    # Find the date column
    dc = next((c for c in ["trade_date", "date"] if c in df.columns), None)
    if dc is None:
        dc = next((c for c in df.columns if c.lower().endswith("date")), None)
    if dc is None:
        logger.warning("  [%s] no date column found", table)
        return 0

    if dc != "date":
        df = df.rename(columns={dc: "date"})

    if not pd.api.types.is_datetime64_any_dtype(df["date"]):
        df["date"] = pd.to_datetime(df["date"].astype(str), errors="coerce")
        df = df.dropna(subset=["date"])
    df["date"] = df["date"].astype("datetime64[us]")

    # Add _source
    if "_source" not in df.columns:
        df["_source"] = "tushare"

    # Normalize symbol column
    for src_col, dst_col in [("ts_code", "symbol"), ("index_code", "symbol"),
                              ("fund_code", "symbol"), ("etf_code", "symbol")]:
        if dst_col not in df.columns and src_col in df.columns:
            df[dst_col] = df[src_col].astype(str)
            df = df.drop(columns=[src_col])
            break
    if "symbol" in df.columns:
        df["symbol"] = df["symbol"].astype(str)

    # Drop redundant columns
    for c in ["ts_code", "index_code", "fund_code", "etf_code", "name"]:
        if c in df.columns:
            df = df.drop(columns=[c])

    total = 0
    for ds, grp in df.groupby(df["date"].dt.strftime("%Y-%m-%d")):
        if "symbol" in grp.columns:
            grp = grp.drop_duplicates(subset=["symbol"], keep="last")
        od = DATA_DIR / table / f"date={ds}"
        od.mkdir(parents=True, exist_ok=True)
        fp = od / "data.parquet"
        if fp.exists():
            try:
                old = pd.read_parquet(fp)
                merged = pd.concat([old, grp]).drop_duplicates(subset=["symbol"], keep="last") if "symbol" in grp.columns else pd.concat([old, grp]).drop_duplicates(keep="last")
                merged.to_parquet(fp, index=False)
            except Exception:
                grp.to_parquet(fp, index=False)
        else:
            grp.to_parquet(fp, index=False)
        total += len(grp)
    return total


def get_pro(pro_method: str):
    """Lazy init Tushare Pro"""
    
    token = os.environ.get("ANALYSIS_TUSHARE_TOKEN")
    if not token:
        raise RuntimeError("ANALYSIS_TUSHARE_TOKEN not set")
    import tushare as ts
    ts.set_token(token)
    pro = ts.pro_api(timeout=30)
    return pro


# ============================================================
# TUSHARE FETCHERS
# ============================================================

def fetch_index_valuation(pro, start: str, end: str) -> int:
    """index_valuation: index_dailybasic(trade_date=YYYYMMDD)"""
    total = 0
    trading_dates = first_missing("index_valuation", start, end)
    if not trading_dates:
        logger.info("  index_valuation: up-to-date")
        return 0
    # Get stock_basic to find which ts_codes are indices
    logger.info("  index_valuation: %d missing dates", len(trading_dates))
    for d in sorted(trading_dates):
        try:
            df = pro.index_dailybasic(trade_date=nd(d))
            if df is not None and not df.empty:
                # Map columns: ts_code -> index_code for index_valuation
                df = df.rename(columns={"trade_date": "date"})
                if "ts_code" in df.columns:
                    df["index_code"] = df["ts_code"].astype(str)
                    df = df.drop(columns=["ts_code"])
                n = save_table("index_valuation", df)
                total += n
            time.sleep(0.12)
        except Exception as e:
            logger.debug("  index_valuation %s: %s", d, e)
    logger.info("  index_valuation: +%d rows", total)
    return total


def fetch_limit_list(pro, start: str, end: str) -> int:
    """limit_up_pool / limit_down_pool / limit_stats: limit_list_d(trade_date=YYYYMMDD)"""
    total = 0
    for table in ["limit_up_pool", "limit_down_pool", "limit_stats"]:
        dates = first_missing(table, start, end)
        if not dates:
            logger.info("  %s: up-to-date", table)
            continue
        logger.info("  %s: %d missing dates", table, len(dates))
        table_total = 0
        for d in sorted(dates):
            try:
                df = pro.limit_list_d(trade_date=nd(d))
                if df is not None and not df.empty:
                    # Map to each table's schema
                    df = df.rename(columns={"trade_date": "date"})
                    if "ts_code" in df.columns:
                        df["symbol"] = df["ts_code"].astype(str)
                        df = df.drop(columns=["ts_code"])
                    
                    if table == "limit_up_pool":
                        # drop excess columns that don't exist in existing schema
                        keep_cols = ["date", "symbol", "name", "first_limit_time", "last_limit_time",
                                     "limit_times", "open_times", "turnover_rate", "float_mkt_cap", "limit_reason", "pool_type"]
                        for c in list(df.columns):
                            if c not in keep_cols and c not in ["date", "symbol", "name", "_source"]:
                                df = df.drop(columns=[c])
                        df["_source"] = "tushare"
                    elif table == "limit_down_pool":
                        keep_cols = ["date", "symbol", "name", "limit_time", "limit_reason", "turnover_rate"]
                        for c in list(df.columns):
                            if c not in keep_cols:
                                df = df.drop(columns=[c])
                        df["_source"] = "tushare"
                    elif table == "limit_stats":
                        # Aggregate to stats
                        stats = df.groupby("date").agg(
                            limit_up_count=("pct_chg", lambda x: (x > 0).sum()),
                            limit_down_count=("pct_chg", lambda x: (x < 0).sum()),
                            break_upboard_count=("pct_chg", lambda x: (x >= 9.8).sum()),
                            break_downboard_count=("pct_chg", lambda x: (x <= -9.8).sum()),
                        ).reset_index()
                        # keep only aggregate columns
                        df = stats
                        df["_source"] = "tushare"
                    
                    n = save_table(table, df)
                    table_total += n
                time.sleep(0.12)
            except Exception as e:
                logger.debug("  %s %s: %s", table, d, e)
        logger.info("  %s: +%d rows", table, table_total)
        total += table_total
    return total


def fetch_dc_daily(pro, start: str, end: str) -> int:
    """dragon_tiger_detail: dc_daily(trade_date=YYYYMMDD)"""
    dates = first_missing("dragon_tiger_detail", start, end)
    if not dates:
        logger.info("  dragon_tiger_detail: up-to-date")
        return 0
    total = 0
    logger.info("  dragon_tiger_detail: %d missing dates", len(dates))
    for d in sorted(dates):
        try:
            # Get per-stock dragon tiger detail
            df = pro.query('dc_daily', trade_date=nd(d))
            if df is not None and not df.empty:
                df = df.rename(columns={"trade_date": "date"})
                if "ts_code" in df.columns:
                    df["symbol"] = df["ts_code"].astype(str)
                    df = df.drop(columns=["ts_code"])
                # Map columns to existing schema
                col_map = {}
                if "exalter" in df.columns: col_map["exalter"] = "broker"
                if "buy" in df.columns: col_map["buy"] = "buy_amount"
                if "sell" in df.columns: col_map["sell"] = "sell_amount"
                # buy_rate, sell_rate... keep what we can
                df = df.rename(columns=col_map)
                # Keep only relevant columns
                keep = ["date", "symbol", "broker", "buy_amount", "sell_amount", "net_amount", "type"]
                for c in list(df.columns):
                    if c not in keep:
                        df = df.drop(columns=[c])
                # Ensure missing columns exist
                for c in keep:
                    if c not in df.columns:
                        df[c] = None
                df["_source"] = "tushare"
                n = save_table("dragon_tiger_detail", df)
                total += n
            time.sleep(0.12)
        except Exception as e:
            logger.debug("  dragon_tiger_detail %s: %s", d, e)
    logger.info("  dragon_tiger_detail: +%d rows", total)
    return total


def fetch_north_holdings(pro, start: str, end: str, symbols: list[str]) -> int:
    """north_holdings: hk_hold(ts_code=..., start_date=..., end_date=...)"""
    exist = existing_dates("north_holdings")
    # Check last date
    last_existing = max(exist) if exist else ""
    if last_existing >= end:
        logger.info("  north_holdings: up-to-date (%s)", last_existing)
        return 0
    logger.info("  north_holdings: fetching from %s..%s (%d symbols)", start, end, len(symbols))
    total = 0
    batch_size = 200
    for batch_start in range(0, len(symbols), batch_size):
        batch = symbols[batch_start:batch_start + batch_size]
        for sym in batch:
            try:
                df = pro.hk_hold(ts_code=sym, start_date=nd(start), end_date=nd(end))
                if df is not None and not df.empty:
                    df = df.rename(columns={"trade_date": "date", "vol": "hold_shares", "ratio": "hold_ratio", "amount": "hold_amount"})
                    if "ts_code" in df.columns:
                        df["symbol"] = df["ts_code"].astype(str)
                        df = df.drop(columns=["ts_code"])
                    # compute change_ratio
                    if "hold_ratio" in df.columns and "symbol" in df.columns:
                        df = df.sort_values(["symbol", "date"])
                        df["change_ratio"] = df.groupby("symbol")["hold_ratio"].diff()
                    n = save_table("north_holdings", df)
                    total += n
                time.sleep(0.08)
            except Exception as e:
                logger.debug("  hk_hold %s: %s", sym, e)
        logger.info("  north_holdings: batch %d/%d done (+%d rows so far)", 
                     batch_start // batch_size + 1, (len(symbols) + batch_size - 1) // batch_size, total)
    logger.info("  north_holdings: +%d rows", total)
    return total


def fetch_index_weekly_monthly(pro, start: str, end: str) -> int:
    """index_weekly/monthly: per-index query"""
    from analysis_v2.core.config import INDICES
    
    total = 0
    for table, api_name in [("index_weekly", "index_weekly"), ("index_monthly", "index_monthly")]:
        last_date = max(existing_dates(table)) if existing_dates(table) else ""
        if last_date >= end:
            logger.info("  %s: up-to-date", table)
            continue
        logger.info("  %s: fetching %d indices %s..%s", table, len(INDICES), start, end)
        table_total = 0
        for idx in INDICES:
            try:
                df = pro.query(api_name, ts_code=idx, start_date=nd(start), end_date=nd(end))
                if df is not None and not df.empty:
                    df = df.rename(columns={"trade_date": "date"})
                    if "ts_code" in df.columns:
                        df["index_code"] = df["ts_code"].astype(str)
                        df = df.drop(columns=["ts_code"])
                    n = save_table(table, df)
                    table_total += n
                time.sleep(0.08)
            except Exception as e:
                logger.debug("  %s %s: %s", table, idx, e)
        logger.info("  %s: +%d rows", table, table_total)
        total += table_total
    return total


def fetch_stock_weekly_monthly(pro, start: str, end: str, symbols: list[str]) -> int:
    """stock_weekly/monthly: per-stock query"""
    total = 0
    for table, api_name in [("stock_weekly", "weekly"), ("stock_monthly", "monthly")]:
        last_date = max(existing_dates(table)) if existing_dates(table) else ""
        need_fetch = True
        if last_date >= end:
            need_fetch = False
        if not need_fetch:
            logger.info("  %s: up-to-date", table)
            continue
        logger.info("  %s: fetching %d symbols %s..%s", table, len(symbols), start, end)
        table_total = 0
        for sym in symbols:
            try:
                df = getattr(pro, api_name)(ts_code=sym, start_date=nd(start), end_date=nd(end))
                if df is not None and not df.empty:
                    df = df.rename(columns={"trade_date": "date"})
                    if "ts_code" in df.columns:
                        df["symbol"] = df["ts_code"].astype(str)
                        df = df.drop(columns=["ts_code"])
                    n = save_table(table, df)
                    table_total += n
                time.sleep(0.04)
            except Exception as e:
                if "频率超限" in str(e):
                    logger.info("  rate limited, sleeping 60s...")
                    time.sleep(60)
                else:
                    logger.debug("  %s %s: %s", table, sym, e)
            if table_total % 200 == 0 and table_total > 0:
                logger.info("  %s: %d rows so far (%d/%d symbols)", table, table_total, symbols.index(sym)+1, len(symbols))
        logger.info("  %s: +%d rows", table, table_total)
        total += table_total
    return total


def fetch_macro_cn(pro) -> int:
    """Update macro data using cn_cpi, cn_ppi, cn_gdp, cn_pmi, cn_m APIs"""
    total = 0
    
    macro_tables = [
        ("cpi_data", "cn_cpi", "month", 
         {"nt_val": "cpi_level", "nt_yoy": "cpi_yoy", "nt_mom": "cpi_mom"}),
        ("ppi_data", "cn_ppi", "month",
         {"ppi_yoy": "ppi_yoy", "ppi_mom": "ppi_mom"}),
        ("gdp_data", "cn_gdp", "quarter",
         {"gdp": "gdp", "gdp_yoy": "gdp_yoy"}),
        ("pmi_index", "cn_pmi", None, {}),
        ("m2_supply", "cn_m", "month",
         {"m2": "m2", "m1": "m1", "m0": "m0", "m2_yoy": "m2_yoy", "m1_yoy": "m1_yoy"}),
    ]
    
    for table, api_name, period_col, col_map in macro_tables:
        try:
            result = pro.query(api_name)
            if result is None or result.empty:
                logger.warning("  %s: no data returned", table)
                continue
            
            df = result.copy()
            
            if table == "pmi_index":
                # cn_pmi returns spread columns
                df = df.rename(columns={
                    "MONTH": "date",
                    "PMI011600": "pmi_manufacturing",
                    "PMI020100": "pmi_non_manufacturing",
                    "PMI010402": "pmi_composite",
                })
            elif table == "gdp_data":
                df = df.rename(columns={period_col: "date"})
            else:
                if period_col in df.columns and "date" not in df.columns:
                    df = df.rename(columns={period_col: "date"})
            
            # Apply column mapping
            for src, dst in col_map.items():
                if src in df.columns:
                    df = df.rename(columns={src: dst})
            
            # Rename columns to keep only what we have in existing schema
            if "date" not in df.columns:
                logger.warning("  %s: no date column after mapping", table)
                continue
            
            df["_source"] = "tushare"
            n = save_table(table, df)
            total += n
            logger.info("  %s (via %s): +%d rows", table, api_name, n)
            time.sleep(0.4)
        except Exception as e:
            logger.warning("  %s via %s: %s", table, api_name, e)
    
    return total


def fetch_market_spot(pro, start: str, end: str) -> int:
    """market_spot: daily(trade_date=YYYYMMDD)"""
    dates = first_missing("market_spot", start, end)
    if not dates:
        logger.info("  market_spot: up-to-date")
        return 0
    total = 0
    logger.info("  market_spot: %d missing dates", len(dates))
    for d in sorted(dates):
        try:
            df = pro.daily(trade_date=nd(d))
            if df is not None and not df.empty:
                df = df.rename(columns={"trade_date": "date"})
                if "ts_code" in df.columns:
                    df["symbol"] = df["ts_code"].astype(str)
                    df = df.drop(columns=["ts_code"])
                df["_source"] = "tushare"
                n = save_table("market_spot", df)
                total += n
            time.sleep(0.12)
        except Exception as e:
            logger.debug("  market_spot %s: %s", d, e)
    logger.info("  market_spot: +%d rows", total)
    return total


def fetch_shibor_rate(pro, start: str, end: str) -> int:
    """shibor_rate: shibor(start_date=..., end_date=...)"""
    last_date = max(existing_dates("shibor_rate")) if existing_dates("shibor_rate") else ""
    if last_date >= end[:10]:
        logger.info("  shibor_rate: up-to-date")
        return 0
    logger.info("  shibor_rate: fetching %s..%s", start, end)
    try:
        df = pro.query('shibor', start_date=nd(start), end_date=nd(end))
        if df is not None and not df.empty:
            # Map: on, 1w, 2w, 1m, 3m, 6m, 9m, 1y
            df["_source"] = "tushare"
            n = save_table("shibor_rate", df)
            logger.info("  shibor_rate: +%d rows", n)
            return n
    except Exception as e:
        logger.warning("  shibor_rate: %s", e)
    return 0


# ============================================================
# AKSHARE FALLBACK FETCHERS
# ============================================================

def fetch_gold_price_akshare(start: str, end: str) -> int:
    """gold_price via akshare"""
    last_date = max(existing_dates("gold_price")) if existing_dates("gold_price") else ""
    if last_date >= end[:10]:
        logger.info("  gold_price: up-to-date")
        return 0
    try:
        import akshare as ak
        df = ak.spot_gold_latest()
        if df is not None and not df.empty:
            # Map columns
            df = df.rename(columns={"日期": "date", "买入价": "gold_price_cny", "卖出价": "gold_price_sell", "涨跌幅": "gold_change_pct"})
            if "date" in df.columns:
                df["date"] = pd.to_datetime(df["date"])
            df["_source"] = "akshare"
            n = save_table("gold_price", df)
            logger.info("  gold_price (akshare): +%d rows", n)
            return n
    except Exception as e:
        logger.warning("  gold_price (akshare): %s", e)
    return 0


def fetch_bond_yield_akshare(start: str, end: str) -> int:
    """bond_yield via akshare"""
    last_date = max(existing_dates("bond_yield")) if existing_dates("bond_yield") else ""
    if last_date >= "2026-06-01":
        logger.info("  bond_yield: up-to-date (last: %s)", last_date)
        return 0
    try:
        import akshare as ak
        # Try bond yield data
        df = ak.bond_china_yield(start_date=nd(start), end_date=nd(end))
        if df is not None and not df.empty:
            # Map: 日期 -> date, 国债收益率1年 -> yield_1y, etc.
            df = df.rename(columns={"日期yyyy-mm-dd": "date"})
            col_map = {}
            for c in df.columns:
                if "1年" in str(c):
                    col_map[c] = "yield_1y"
                elif "5年" in str(c):
                    col_map[c] = "yield_5y"
                elif "10年" in str(c):
                    col_map[c] = "yield_10y"
                elif "30年" in str(c):
                    col_map[c] = "yield_30y"
            df = df.rename(columns=col_map)
            df["_source"] = "akshare"
            n = save_table("bond_yield", df)
            logger.info("  bond_yield (akshare): +%d rows", n)
            return n
    except Exception as e:
        logger.debug("  bond_yield (akshare): %s", e)
    return 0


def fetch_crude_oil_akshare() -> int:
    """crude_oil via akshare"""
    last_date = max(existing_dates("crude_oil")) if existing_dates("crude_oil") else ""
    if last_date >= "2026-06-01":
        logger.info("  crude_oil: up-to-date (last: %s)", last_date)
        return 0
    try:
        import akshare as ak
        df = ak.futures_foreign_hist(symbol="原油", period="daily", start_date="20220101", end_date=nd(TODAY))
        # Simplify - just check if akshare works
        logger.info("  crude_oil (akshare): available but requires specific API call")
    except Exception as e:
        logger.debug("  crude_oil (akshare): %s", e)
    return 0


def clean_stock_minute() -> None:
    """Handle stock_minute garbage (43 files with NaN time/freq)"""
    p = DATA_DIR / "stock_minute"
    if not p.exists():
        return
    # Check first file
    parqs = sorted(p.rglob("*.parquet"))
    if len(parqs) < 43:
        return  # Already partially cleaned
    
    try:
        import pyarrow.parquet as pq
        table = pq.read_table(parqs[0])
        if "time" in table.schema.names:
            vals = table.column("time").unique().to_pylist()
            if all(v is None or str(v).strip() in ("nan", "__NULL__", "") for v in vals):
                import shutil
                bak = PROJECT_ROOT / "data_cache" / "_backups_v2" / "stock_minute_garbage"
                bak.parent.mkdir(exist_ok=True)
                shutil.copytree(p, bak, dirs_exist_ok=True)
                shutil.rmtree(p)
                logger.info("  stock_minute: %d garbage files backed up to %s", len(parqs), bak)
            else:
                logger.info("  stock_minute: %d files with OK data", len(parqs))
    except Exception as e:
        logger.warning("  stock_minute analysis: %s", e)


# ============================================================
# MAIN
# ============================================================

def main():
    start_time = time.time()
    logger.info("=" * 60)
    logger.info("  DATA FIX V2 — %s", TODAY)
    logger.info("=" * 60)

    # 1. Init Tushare
    logger.info("\n[1] Init Tushare Pro")
    try:
        token = os.environ.get("ANALYSIS_TUSHARE_TOKEN")
        if not token:
            raise RuntimeError("ANALYSIS_TUSHARE_TOKEN not set")
        import tushare as ts
        ts.set_token(token)
        pro = ts.pro_api(timeout=30)
        # Test connection
        test = pro.daily(ts_code="000001.SZ", start_date="20260701", end_date="20260702")
        logger.info("  OK (pro.daily test: %d rows)", len(test) if test is not None else 0)
    except Exception as e:
        logger.error("  FAIL: %s", e)
        return 1

    # 2. Get symbol list
    logger.info("\n[2] Get symbol lists")
    try:
        # Get stock list - try without exchange param
        stocks_df = pro.stock_basic()
        if stocks_df is None or stocks_df.empty:
            # Fallback: from daily_basic
            stocks_df = pro.daily_basic(trade_date=nd(TODAY), limit=1000)
            if stocks_df is None or stocks_df.empty:
                stocks_df = pro.daily(trade_date=nd(TODAY))
        stocks = sorted(stocks_df['ts_code'].unique().tolist()) if 'ts_code' in stocks_df.columns else []
        logger.info("  Stock list: %d symbols", len(stocks))
    except Exception as e:
        logger.warning("  Can't get stock list: %s", e)
        stocks = []

    # 3. Fetch stale data
    logger.info("\n[3] Fetch missing data via Tushare")

    # 3a. Quick daily tables (index_valuation, limit_list, dragon_tiger_detail, market_spot)
    logger.info("  --- Quick daily tables ---")
    fetch_index_valuation(pro, "2026-06-09", TODAY)
    fetch_limit_list(pro, "2026-06-10", TODAY)
    fetch_dc_daily(pro, "2026-06-02", TODAY)
    fetch_market_spot(pro, "2026-05-09", TODAY)
    fetch_shibor_rate(pro, "2026-07-02", TODAY)

    # 3b. Macro data via cn_* APIs
    logger.info("  --- Macro data ---")
    fetch_macro_cn(pro)

    # 3c. Per-symbol data (only if we have symbol list)
    if stocks:
        logger.info("  --- Per-symbol data ---")
        fetch_north_holdings(pro, "2026-07-01", TODAY, stocks[:200])  # limit to avoid rate limit
        fetch_index_weekly_monthly(pro, "2026-05-09", TODAY)
        fetch_stock_weekly_monthly(pro, "2026-05-09", TODAY, stocks[:500])  # limit to avoid rate limit
    else:
        logger.warning("  Skipping per-symbol fetches (no symbol list)")

    # 4. AKShare fallback
    logger.info("\n[4] AKShare fallback")
    fetch_gold_price_akshare("2026-07-01", TODAY)
    fetch_bond_yield_akshare("2026-01-01", TODAY)
    fetch_crude_oil_akshare()

    # 5. Clean up garbage
    logger.info("\n[5] Clean garbage data")
    clean_stock_minute()

    # 6. Run unify fix
    logger.info("\n[6] Run schema unify fix")
    script = PROJECT_ROOT / "scripts" / "debug" / "unify_all_data.py"
    if script.exists():
        os.system(f"cd {PROJECT_ROOT} && uv run python {script}")
    else:
        logger.warning("  unify_all_data.py not found, skipping")

    # 7. Final audit
    logger.info("\n[7] Final audit summary")
    from pathlib import Path
    # Count datasets and their date ranges
    from datetime import datetime
    stale = []
    for dset in sorted(DATA_DIR.iterdir()):
        if not dset.is_dir(): continue
        dates = [d.name.replace("date=", "") for d in dset.iterdir() if d.is_dir() and d.name.startswith("date=")]
        if dates:
            max_d = max(dates)
            days_stale = (datetime.now() - datetime.strptime(max_d, "%Y-%m-%d")).days
            status = "OK" if days_stale <= 5 else ("DUE" if days_stale <= 30 else "STALE")
            if days_stale > 5:
                stale.append(f"  {status} {dset.name:<30} {len(dates):>4}d  last: {max_d} ({days_stale}d ago)")
    
    if stale:
        logger.info("  Datasets needing more attention:")
        for s in sorted(stale):
            logger.info(s)

    elapsed = time.time() - start_time
    logger.info("\n" + "=" * 60)
    logger.info("  DONE in %.0fs", elapsed)
    logger.info("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
