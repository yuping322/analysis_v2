#!/usr/bin/env python3
"""
数据补全脚本：使用 Tushare Pro API 下载缺失数据。

回补策略：
  1. 先确定每个表的最新日期（从 parquet 分区推断）
  2. 用 tushare 下载缺失的时间段
  3. 写入与现有文件格式一致的 parquet

支持的表 & tushare endpoint:
  - money_flow       → pro.moneyflow (按日 + 按股票)
  - margin_trading   → pro.margin (按股票 + 日期范围)
  - bond_yield       → pro.china_bond_yield (按日期范围, fallback to akshare)
  - shibor_rate      → pro.shibor (按日期范围)
  - north_holdings   → pro.hk_hold (按股票 + 日期范围)
  - north_money      → pro.moneyflow_hsgt (按日期范围)
  - stock_minute     → skip (需特殊处理)
  - etf_hist         → pro.fund_daily (按基金代码 + 日期范围)
  - limit_up_pool    → skip (非 tushare 数据)

用法: python3 scripts/data/fill_data_gaps.py [--dry-run] [--force] [--history]
  --dry-run: 只检查缺失日期，不下数据
  --force:   覆盖已有数据
  --history: 同时补全历史缺失数据（如 money_flow 从 2020-01-01）
"""

from __future__ import annotations

import logging
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import tushare as ts

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

# ── 配置 ──────────────────────────────────────────────────────────
DATA_DIR = Path(__file__).parent.parent.parent / "data_cache" / "market_data" / "daily"
TUSHARE_TOKEN = "4b33969578cd316eb788f60605711745360834aded78ac672f2a0537"
ts.set_token(TUSHARE_TOKEN)
pro = ts.pro_api()

DRY_RUN = "--dry-run" in sys.argv
FORCE = "--force" in sys.argv
HISTORY = "--history" in sys.argv

TODAY = datetime.now().strftime("%Y%m%d")
TODAY_SLUG = datetime.now().strftime("%Y-%m-%d")


def get_trading_calendar() -> set[str]:
    """获取交易日历。"""
    try:
        df = pro.trade_cal(start_date="20200101", end_date=TODAY)
        if df is not None and not df.empty:
            if "is_open" in df.columns:
                cal = set(df[df["is_open"] == 1]["cal_date"].tolist())
            elif "pretrade_date" in df.columns:
                cal = set(df[df["pretrade_date"].notna()]["cal_date"].tolist())
            else:
                cal = set(df["cal_date"].tolist())
            log.info(f"Trading calendar: {len(cal)} trading days from tushare")
            return cal
    except Exception as e:
        log.warning(f"Failed to get trading calendar: {e}")

    # Fallback: use existing stock_daily dates
    stock_dir = DATA_DIR / "stock_daily"
    if stock_dir.exists():
        dates = sorted(d.replace("date=", "") for d in os.listdir(str(stock_dir)) if d.startswith("date="))
        if dates:
            log.info(f"Trading calendar: {len(dates)} dates from stock_daily")
            return set(dates)
    return set()


def get_latest_date(table: str) -> str | None:
    """获取表的最新日期（从分区目录名）。"""
    tp = DATA_DIR / table
    if not tp.exists():
        return None
    dates = sorted([d.replace("date=", "") for d in os.listdir(str(tp)) if d.startswith("date=")], reverse=True)
    return dates[0] if dates else None


def gen_missing_dates(table: str, start_date: str = "2020-01-01",
                      end_date: str | None = None,
                      trading_cal: set[str] | None = None) -> list[str]:
    """获取指定表从 start_date 到 end_date 的缺失日期列表。"""
    end_date = end_date or TODAY_SLUG
    latest = get_latest_date(table)
    
    # Get existing dates from parquet directory
    tp = DATA_DIR / table
    existing_dates = set()
    if tp.exists():
        existing_dates = set(d.replace("date=", "") for d in os.listdir(str(tp)) if d.startswith("date="))
    
    # Generate missing dates
    missing = []
    start_dt = datetime.strptime(latest or start_date, "%Y-%m-%d")
    end_dt = datetime.strptime(end_date, "%Y-%m-%d")
    
    current = start_dt
    while current <= end_dt:
        date_str = current.strftime("%Y-%m-%d")
        ts_date = current.strftime("%Y%m%d")
        
        if ts_date not in existing_dates:
            if trading_cal is None or ts_date in trading_cal:
                missing.append(date_str)
        
        current += timedelta(days=1)
    
    if not latest:
        # Table doesn't exist at all - use entire range
        pass
    
    return missing


def save_df(table: str, date_str: str, df: pd.DataFrame) -> bool:
    """保存 DataFrame 到 parquet 文件。"""
    if DRY_RUN:
        return True
        
    save_dir = DATA_DIR / table / f"date={date_str}"
    save_dir.mkdir(parents=True, exist_ok=True)
    save_path = save_dir / "data.parquet"
    
    if save_path.exists() and not FORCE:
        log.info(f"  SKIP (already exists): {save_path}")
        return False
    
    # Ensure date is date type
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
    
    try:
        df.to_parquet(str(save_path), index=False)
        return True
    except Exception as e:
        log.warning(f"  Failed to save {save_path}: {e}")
        return False


def normalize_symbol(code: str) -> str:
    """标准化股票代码为 sz/sh/bj 格式。"""
    if pd.isna(code):
        return code
    code = str(code).strip()
    if "." in code:
        sym, market = code.split(".")
        market = market.upper()
        if market == "SZ":
            return f"sz{sym}"
        elif market == "SH":
            return f"sh{sym}"
        elif market == "BJ":
            return f"bj{sym}"
    return code


# ===== 回补函数 =====

def backfill_money_flow(trading_cal: set[str], missing_dates: list[str]) -> int:
    """使用 pro.moneyflow 回补 money_flow 表。"""
    total = 0
    dates_to_fetch = missing_dates if HISTORY else missing_dates[-60:]  # last 60 days if not history
    
    log.info(f"money_flow: backfilling {len(dates_to_fetch)} dates...")
    
    for date_str in sorted(dates_to_fetch):
        ts_date = date_str.replace("-", "")
        try:
            df = pro.moneyflow(trade_date=ts_date)
            if df is None or df.empty:
                continue
            
            # Map columns
            col_map = {
                "ts_code": "symbol",
                "trade_date": "date",
                "net_mf_vol": "net_inflow",  # 主力净流入
                "buy_elg_amount": "super_large_buy_amount",
                "sell_elg_amount": "super_large_sell_amount",
                "buy_lg_amount": "large_buy_amount",
                "sell_lg_amount": "large_sell_amount",
                "buy_md_amount": "medium_buy_amount",
                "sell_md_amount": "medium_sell_amount",
                "buy_sm_amount": "small_buy_amount",
                "sell_sm_amount": "small_sell_amount",
            }
            
            # Calculate net inflow amounts
            if "buy_elg_amount" in df.columns and "sell_elg_amount" in df.columns:
                df["super_large_net_inflow"] = df["buy_elg_amount"] - df["sell_elg_amount"]
            if "buy_lg_amount" in df.columns and "sell_lg_amount" in df.columns:
                df["large_net_inflow"] = df["buy_lg_amount"] - df["sell_lg_amount"]
            if "buy_md_amount" in df.columns and "sell_md_amount" in df.columns:
                df["medium_net_inflow"] = df["buy_md_amount"] - df["sell_md_amount"]
            if "buy_sm_amount" in df.columns and "sell_sm_amount" in df.columns:
                df["small_net_inflow"] = df["buy_sm_amount"] - df["sell_sm_amount"]
            
            # Calculate net_inflow_pct
            total_net = df.get("super_large_net_inflow", 0) + df.get("large_net_inflow", 0) + df.get("medium_net_inflow", 0) + df.get("small_net_inflow", 0)
            total_volume = df.get("buy_elg_amount", 0) + df.get("buy_lg_amount", 0) + df.get("buy_md_amount", 0) + df.get("buy_sm_amount", 0)
            # Simplified: use net_mf_vol / amount
            
            df["symbol"] = df["symbol"].apply(normalize_symbol)
            df["date"] = pd.to_datetime(date_str)
            df["_source"] = "tushare"
            
            # Build final columns to match schema
            result = pd.DataFrame({
                "symbol": df["symbol"],
                "date": df["date"],
                "net_inflow": df.get("net_mf_vol", np.nan),
                "super_large_net_inflow": df.get("super_large_net_inflow", np.nan),
                "large_net_inflow": df.get("large_net_inflow", np.nan),
                "medium_net_inflow": df.get("medium_net_inflow", np.nan),
                "small_net_inflow": df.get("small_net_inflow", np.nan),
                "net_inflow_pct": np.nan,
                "super_large_net_inflow_pct": np.nan,
                "large_net_inflow_pct": np.nan,
                "medium_net_inflow_pct": np.nan,
                "small_net_inflow_pct": np.nan,
                "_source": "tushare",
            })
            
            result = result.dropna(subset=["symbol"])
            if not result.empty:
                if save_df("money_flow", date_str, result):
                    log.info(f"  money_flow {date_str}: {len(result)} rows")
                    total += 1
            time.sleep(0.3)  # Rate limit
        except Exception as e:
            log.warning(f"  money_flow {date_str}: {e}")
            time.sleep(1)  # Back off on error
    
    log.info(f"money_flow: saved {total} dates")
    return total


def backfill_margin_trading(trading_cal: set[str], missing_dates: list[str]) -> int:
    """使用 pro.margin 回补 margin_trading 表。
    
    需要按股票查询，用 stock_daily 中的股票列表。
    """
    if not missing_dates:
        log.info("margin_trading: no missing dates")
        return 0
    
    # Get stock list
    try:
        stocks = pro.stock_basic(exchange="", list_status="L")
        all_symbols = stocks["ts_code"].tolist() if stocks is not None and not stocks.empty else []
    except Exception as e:
        log.warning(f"margin_trading: failed to get stock list: {e}")
        all_symbols = []
    
    if not all_symbols:
        # Use the first 200 most common stocks
        all_symbols = [
            "000001.SZ", "000002.SZ", "000333.SZ", "000651.SZ", "000858.SZ",
            "002415.SZ", "002475.SZ", "300750.SZ", "600519.SH", "600036.SH",
            "600276.SH", "600887.SH", "600900.SH", "601012.SH", "601318.SH",
            "601398.SH", "601857.SH", "601939.SH", "603259.SH", "688981.SH",
        ]
    
    log.info(f"margin_trading: backfilling {len(missing_dates)} dates across {len(all_symbols)} symbols...")
    total = 0
    
    for date_str in sorted(missing_dates):
        ts_date = date_str.replace("-", "")
        all_rows = []
        
        for symbol in all_symbols:
            try:
                df = pro.margin(ts_code=symbol, start_date=ts_date, end_date=ts_date)
                if df is not None and not df.empty:
                    df = df.rename(columns={
                        "trade_date": "date",
                        "rzye": "margin_balance",
                        "rzmre": "margin_buy",
                        "rzche": "margin_repay",
                        "rqye": "short_balance",
                        "rqmcl": "short_sell",
                    })
                    df["date"] = pd.to_datetime(date_str)
                    df["symbol"] = df["ts_code"].apply(normalize_symbol)
                    all_rows.append(df[["symbol", "date", "margin_balance", "margin_buy",
                                       "margin_repay", "short_balance", "short_sell"]].iloc[0])
            except Exception:
                pass
            time.sleep(0.05)  # Rate limit per query
        
        if all_rows:
            result = pd.DataFrame(all_rows)
            if save_df("margin_trading", date_str, result):
                log.info(f"  margin_trading {date_str}: {len(result)} rows")
                total += 1
        
        time.sleep(0.5)  # Rate limit per date
    
    log.info(f"margin_trading: saved {total} dates")
    return total


def backfill_shibor_rate(trading_cal: set[str], missing_dates: list[str]) -> int:
    """使用 pro.shibor 回补 shibor_rate 表。"""
    # Determine the overall date range
    if not missing_dates:
        log.info("shibor_rate: no missing dates")
        return 0
    
    start_date = missing_dates[0].replace("-", "")
    end_date = missing_dates[-1].replace("-", "")
    
    log.info(f"shibor_rate: backfilling {start_date} → {end_date}...")
    
    try:
        df = pro.shibor(start_date=start_date, end_date=end_date)
        if df is None or df.empty:
            log.warning(f"  No data from shibor API")
            return 0
        
        df["date"] = pd.to_datetime(df["date"])
        
        total = 0
        for _, row in df.iterrows():
            date_str = row["date"].strftime("%Y-%m-%d") if hasattr(row["date"], "strftime") else str(row["date"])
            result = pd.DataFrame([{
                "date": pd.to_datetime(date_str),
                "shibor_overnight": row.get("on", np.nan),
                "shibor_1w": row.get("1w", np.nan),
                "shibor_2w": row.get("2w", np.nan),
                "shibor_1m": row.get("1m", np.nan),
                "shibor_3m": row.get("3m", np.nan),
                "shibor_6m": row.get("6m", np.nan),
                "shibor_9m": row.get("9m", np.nan),
                "shibor_1y": row.get("1y", np.nan),
            }])
            
            if save_df("shibor_rate", date_str, result):
                total += 1
        
        log.info(f"shibor_rate: saved {total} dates")
        return total
    except Exception as e:
        log.warning(f"shibor_rate: {e}")
        return 0


def backfill_bond_yield(trading_cal: set[str], missing_dates: list[str]) -> int:
    """回补 bond_yield 表。
    
    尝试 tushare china_bond_yield API，如果失败则使用 akshare。
    """
    if not missing_dates:
        log.info("bond_yield: no missing dates")
        return 0
    
    total = 0
    
    # Try tushare first
    try:
        start_date = missing_dates[0].replace("-", "")
        end_date = missing_dates[-1].replace("-", "")
        
        log.info(f"bond_yield: trying tushare china_bond_yield {start_date} → {end_date}...")
        
        df = pro.china_bond_yield(start_date=start_date, end_date=end_date)
        if df is not None and not df.empty:
            df = df.rename(columns={"trade_date": "date"})
            df["date"] = pd.to_datetime(df["date"])
            
            for _, row in df.iterrows():
                date_str = row["date"].strftime("%Y-%m-%d") if hasattr(row["date"], "strftime") else str(row["date"])
                result = pd.DataFrame([{
                    "date": pd.to_datetime(date_str),
                    "yield_1y": row.get("y1", np.nan),
                    "yield_5y": row.get("y5", np.nan),
                    "yield_10y": row.get("y10", np.nan),
                    "yield_30y": row.get("y30", np.nan),
                }])
                # Also try alternative column names
                if pd.isna(result["yield_1y"].iloc[0]):
                    result["yield_1y"] = row.get("yield_1y", np.nan)
                if pd.isna(result["yield_5y"].iloc[0]):
                    result["yield_5y"] = row.get("yield_5y", np.nan)
                if pd.isna(result["yield_10y"].iloc[0]):
                    result["yield_10y"] = row.get("yield_10y", np.nan)
                if pd.isna(result["yield_30y"].iloc[0]):
                    result["yield_30y"] = row.get("yield_30y", np.nan)
                
                if save_df("bond_yield", date_str, result):
                    total += 1
            
            log.info(f"bond_yield: saved {total} dates via tushare")
            return total
        else:
            log.warning("  tushare china_bond_yield returned empty")
    except Exception as e:
        log.warning(f"  tushare china_bond_yield failed: {e}")
    
    # Fallback: try akshare
    try:
        import akshare as ak
        log.info("bond_yield: trying akshare bond_zh_us_rate...")
        df = ak.bond_zh_us_rate()
        if df is not None and not df.empty:
            for _, row in df.iterrows():
                date_str = str(row.get("date", ""))
                if not date_str or date_str < missing_dates[0]:
                    continue
                if date_str > missing_dates[-1]:
                    continue
                result = pd.DataFrame([{
                    "date": pd.to_datetime(date_str),
                    "yield_1y": row.get("中国国债收益率1年", np.nan),
                    "yield_5y": row.get("中国国债收益率5年", np.nan),
                    "yield_10y": row.get("中国国债收益率10年", np.nan),
                    "yield_30y": np.nan,
                }])
                if save_df("bond_yield", date_str, result):
                    total += 1
        
        log.info(f"bond_yield: saved {total} dates via akshare")
        return total
    except Exception as e:
        log.warning(f"  akshare bond_yield failed: {e}")
        return total


def backfill_north_money(trading_cal: set[str], missing_dates: list[str]) -> int:
    """使用 pro.moneyflow_hsgt 补全日度北向资金数据。"""
    if not missing_dates:
        log.info("north_money: no missing dates")
        return 0
    
    start_date = missing_dates[0].replace("-", "")
    end_date = missing_dates[-1].replace("-", "")
    
    log.info(f"north_money: backfilling {start_date} → {end_date}...")
    
    try:
        df = pro.moneyflow_hsgt(start_date=start_date, end_date=end_date)
        if df is None or df.empty:
            log.warning(f"  No data from moneyflow_hsgt API")
            return 0
        
        # Map columns
        col_map = {
            "trade_date": "date",
            "ggt_ss": "sh_north_net_inflow",
            "ggt_sz": "sz_north_net_inflow",
            "hgt": "north_net_inflow",
            "sgt": "south_net_inflow",
            "north_money": "north_net_inflow",
            "north_netbuy": "net_inflow",
        }
        df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
        df["date"] = pd.to_datetime(df["date"])
        df["_source"] = "tushare"
        
        total = 0
        for _, row in df.iterrows():
            date_str = row["date"].strftime("%Y-%m-%d") if hasattr(row["date"], "strftime") else str(row["date"])
            result = pd.DataFrame([{
                "date": pd.to_datetime(date_str),
                "net_inflow": row.get("net_inflow", np.nan),
                "sh_north_net_inflow": row.get("sh_north_net_inflow", np.nan),
                "sz_north_net_inflow": row.get("sz_north_net_inflow", np.nan),
                "north_net_inflow": row.get("north_net_inflow", np.nan),
                "south_net_inflow": row.get("south_net_inflow", np.nan),
                "_source": "tushare",
            }])
            
            if save_df("north_money", date_str, result):
                total += 1
        
        log.info(f"north_money: saved {total} dates")
        return total
    except Exception as e:
        log.warning(f"north_money: {e}")
        return 0


def backfill_north_holdings(trading_cal: set[str], missing_dates: list[str]) -> int:
    """使用 pro.hk_hold 回补北向持股数据。
    
    需要按日查所有沪股通/深股通标的。
    """
    if not missing_dates:
        log.info("north_holdings: no missing dates")
        return 0
    
    log.info(f"north_holdings: backfilling {len(missing_dates)} dates...")
    total = 0
    
    for date_str in sorted(missing_dates):
        ts_date = date_str.replace("-", "")
        try:
            df = pro.hk_hold(trade_date=ts_date)
            if df is None or df.empty:
                continue
            
            df = df.rename(columns={
                "trade_date": "date",
                "vol": "hold_shares",
                "ratio": "hold_ratio",
            })
            df["date"] = pd.to_datetime(date_str)
            df["symbol"] = df["ts_code"].apply(normalize_symbol)
            df["change_ratio"] = np.nan  # Not in tushare hk_hold
            
            # Build result
            result = pd.DataFrame({
                "symbol": df["symbol"],
                "date": df["date"],
                "hold_shares": df.get("hold_shares", np.nan),
                "hold_ratio": df.get("hold_ratio", np.nan),
                "hold_amount": np.nan,
                "change_ratio": np.nan,
            })
            result = result.dropna(subset=["symbol"])
            
            if not result.empty:
                if save_df("north_holdings", date_str, result):
                    log.info(f"  north_holdings {date_str}: {len(result)} rows")
                    total += 1
            
            time.sleep(0.3)  # Rate limit
        except Exception as e:
            log.warning(f"  north_holdings {date_str}: {e}")
            time.sleep(1)
    
    log.info(f"north_holdings: saved {total} dates")
    return total


def backfill_etf_hist(trading_cal: set[str], missing_dates: list[str]) -> int:
    """使用 pro.fund_daily 回补 ETF 历史数据。"""
    if not missing_dates:
        log.info("etf_hist: no missing dates")
        return 0
    
    # Get ETF list
    try:
        etf_df = pro.fund_basic(market="E")
        if etf_df is None or etf_df.empty:
            log.warning("  No ETF list available")
            return 0
        etf_codes = etf_df["ts_code"].head(50).tolist()  # Limit to 50 major ETFs
    except Exception as e:
        log.warning(f"  Failed to get ETF list: {e}")
        return 0
    
    log.info(f"etf_hist: backfilling {len(missing_dates)} dates across {len(etf_codes)} ETFs...")
    total = 0
    
    for date_str in sorted(missing_dates):
        ts_date = date_str.replace("-", "")
        all_rows = []
        
        for etf_code in etf_codes:
            try:
                df = pro.fund_daily(ts_code=etf_code, start_date=ts_date, end_date=ts_date)
                if df is not None and not df.empty:
                    row = df.iloc[0]
                    all_rows.append({
                        "etf_code": normalize_symbol(etf_code),
                        "date": pd.to_datetime(date_str),
                        "open": row.get("open", np.nan),
                        "high": row.get("high", np.nan),
                        "low": row.get("low", np.nan),
                        "close": row.get("close", np.nan),
                        "volume": row.get("vol", np.nan),
                        "amount": row.get("amount", np.nan),
                    })
            except Exception:
                pass
            time.sleep(0.05)
        
        if all_rows:
            result = pd.DataFrame(all_rows)
            if save_df("etf_hist", date_str, result):
                log.info(f"  etf_hist {date_str}: {len(result)} rows")
                total += 1
        
        time.sleep(0.5)
    
    log.info(f"etf_hist: saved {total} dates")
    return total


def main():
    log.info(f"Data gap backfill (DRY_RUN={DRY_RUN}, FORCE={FORCE}, HISTORY={HISTORY})")
    
    trading_cal = get_trading_calendar()
    log.info(f"Trading days available: {len(trading_cal)}")
    
    results = {}
    
    # ===== 1. north_money - 补全日度数据 =====
    north_money_dates = get_missing_dates_simple("north_money", start_date="2026-06-30")
    if north_money_dates:
        results["north_money"] = backfill_north_money(trading_cal, north_money_dates)
    else:
        log.info("north_money: already up to date")
        results["north_money"] = 0
    
    # ===== 2. shibor_rate =====
    shibor_dates = get_missing_dates_simple("shibor_rate", start_date="2026-06-22")
    results["shibor_rate"] = backfill_shibor_rate(trading_cal, shibor_dates)
    
    # ===== 3. bond_yield =====
    bond_dates = get_missing_dates_simple("bond_yield", start_date="2026-05-13")
    results["bond_yield"] = backfill_bond_yield(trading_cal, bond_dates)
    
    # ===== 4. money_flow - 历史数据补全 =====
    if HISTORY:
        money_flow_dates = get_missing_dates_simple("money_flow")
    else:
        money_flow_dates = get_missing_dates_simple("money_flow", start_date="2026-06-20")
    results["money_flow"] = backfill_money_flow(trading_cal, money_flow_dates)
    
    # ===== 5. margin_trading =====
    if HISTORY:
        margin_dates = get_missing_dates_simple("margin_trading")
    else:
        margin_dates = get_missing_dates_simple("margin_trading", start_date="2026-05-01")
    results["margin_trading"] = backfill_margin_trading(trading_cal, margin_dates)
    
    # ===== 6. north_holdings =====
    north_hold_dates = get_missing_dates_simple("north_holdings", start_date="2026-03-31")
    results["north_holdings"] = backfill_north_holdings(trading_cal, north_hold_dates)
    
    # ===== 7. etf_hist - 轻度补全 =====
    etf_dates = get_missing_dates_simple("etf_hist", start_date="2026-06-30")
    results["etf_hist"] = backfill_etf_hist(trading_cal, etf_dates)
    
    # ===== Summary =====
    log.info("=" * 60)
    log.info("Backfill summary:")
    for table, count in results.items():
        log.info(f"  {table:25s}: {count} dates saved")
    log.info("=" * 60)


def get_missing_dates_simple(table: str, start_date: str = "2020-01-01") -> list[str]:
    """简单获取缺失日期列表（不依赖交易日历）。"""
    latest = get_latest_date(table)
    if latest and latest >= TODAY_SLUG:
        return []
    
    # If no latest, we need to determine the actual start date
    actual_start = latest or start_date
    if actual_start >= TODAY_SLUG:
        return []
    
    # Figure out which dates are actually missing by checking the directory
    tp = DATA_DIR / table
    existing = set()
    if tp.exists():
        existing = set(d.replace("date=", "") for d in os.listdir(str(tp)) if d.startswith("date="))
    
    missing = []
    current = datetime.strptime(actual_start, "%Y-%m-%d") + timedelta(days=1)
    end = datetime.strptime(TODAY_SLUG, "%Y-%m-%d")
    
    while current <= end:
        date_str = current.strftime("%Y-%m-%d")
        if date_str not in existing:
            missing.append(date_str)
        current += timedelta(days=1)
    
    return missing


if __name__ == "__main__":
    main()
