"""数据修复：补全缺失/过期的日频数据。

用法:
    uv run python scripts/data/fetch_missing_data.py 2>&1 | tee scripts/data/fetch_log.txt

策略:
    大多数 tushare 日频表使用 trade_date=YYYYMMDD 参数（返回当日全量数据）
    周/月频表使用 start_date=/end_date= 参数
    少量表按 symbol 遍历
"""

from __future__ import annotations

import os
import sys
import time
import logging
from datetime import datetime, timedelta
from pathlib import Path
from collections import defaultdict

import pandas as pd
import dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
dotenv.load_dotenv(PROJECT_ROOT / ".env", override=True)
sys.path.insert(0, str(PROJECT_ROOT))

DATA_CACHE = PROJECT_ROOT / "data_cache" / "market_data"
DAILY_DIR = DATA_CACHE / "daily"
NOW = datetime.now()
TODAY_STR = NOW.strftime("%Y-%m-%d")

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("fetch")

# ── Table config ────────────────────────────────────
# Mode:
#   "date"   = pro.METHOD(trade_date=YYYYMMDD)  → iterate over trade dates
#   "range"  = pro.METHOD(start_date=, end_date=)  → one call for range
#   "symbol" = pro.METHOD(ts_code=, start_date=, end_date=)  → per symbol
#   "func"   = custom fetch function

TABLES = {
    # ── mode=date (daily, per-trade-date) ──
    "stock_daily":     {"method": "daily",           "mode": "date", "start": "2026-07-02", "end": TODAY_STR},
    "daily_basic":     {"method": "daily_basic",     "mode": "date", "start": "2026-07-02", "end": TODAY_STR},
    "adj_factor":      {"method": "adj_factor",      "mode": "date", "start": "2026-07-02", "end": TODAY_STR},
    "stk_limit_price": {"method": "stk_limit",       "mode": "date", "start": "2026-07-02", "end": TODAY_STR},
    "money_flow":      {"method": "moneyflow",       "mode": "date", "start": "2026-07-02", "end": TODAY_STR},
    "dragon_tiger":    {"method": "dragon_tiger_daily","mode":"date","start":"2026-07-02","end":TODAY_STR},
    "north_money":     {"method": "moneyflow_hsgt",  "mode": "date", "start": "2026-07-02", "end": TODAY_STR},
    "north_holdings":  {"method": "hsgt_top10",      "mode": "date", "start": "2026-06-30", "end": TODAY_STR},
    "block_trade":     {"method": "block_trade",     "mode": "date", "start": "2026-07-02", "end": TODAY_STR},
    "margin_trading":  {"method": "margin",          "mode": "date", "start": "2026-07-01", "end": TODAY_STR},
    "index_daily":     {"method": "index_daily",     "mode": "date", "start": "2026-07-01", "end": TODAY_STR},
    "index_valuation": {"method": "index_dailybasic","mode":"date","start":"2026-06-08","end":TODAY_STR},
    "industry_daily":  {"method": "index_daily",     "mode": "date", "start": "2026-07-01", "end": TODAY_STR},
    "limit_data":      {"method": "daily_basic",     "mode": "date", "start": "2026-07-01", "end": TODAY_STR},
    "limit_up_pool":   {"method": "limit_up_pool",   "mode": "date", "start": "2026-06-09", "end": TODAY_STR},
    "limit_down_pool": {"method": "limit_down_pool", "mode": "date", "start": "2026-06-09", "end": TODAY_STR},
    "limit_stats":     {"method": "limit_stats",     "mode": "date", "start": "2026-05-08", "end": TODAY_STR},
    "market_spot":     {"method": "daily",           "mode": "date", "start": "2026-05-08", "end": TODAY_STR},

    # ── mode=range (one call for date range) ──
    "bond_yield":      {"method": "china_bond_yield","mode":"range","start":"2021-01-22","end":TODAY_STR},
    "macro_indicator": {"method": "macro_cn",        "mode":"range","start":"2026-05-08","end":TODAY_STR},
    "shibor_rate":     {"method": "shibor",          "mode":"range","start":"2026-07-02","end":TODAY_STR},
    "gold_price":      {"method": "gold_weekly",     "mode":"range","start":"2026-06-30","end":TODAY_STR},
    "index_weekly":    {"method": "index_weekly",    "mode":"range","start":"2026-05-08","end":TODAY_STR},
    "index_monthly":   {"method": "index_monthly",   "mode":"range","start":"2026-04-30","end":TODAY_STR},

    # ── mode=symbol (per stock, date range) ──
    "stock_weekly":    {"method": "weekly",          "mode": "symbol", "start":"2026-05-08","end":TODAY_STR,
                        "symbols": []},  # filled from stock_basic
    "stock_monthly":   {"method": "monthly",         "mode": "symbol", "start":"2026-04-30","end":TODAY_STR,
                        "symbols": []},
    "etf_hist":        {"method": "fund_daily",      "mode": "symbol", "start":"2026-07-02","end":TODAY_STR,
                        "symbols": []},  # filled from fund_list
    "fund_nav":        {"method": "fund_nav",        "mode": "symbol", "start":"2026-06-26","end":TODAY_STR,
                        "symbols": []},
}

# ── Helpers ─────────────────────────────────────────

def nd(d: str | None) -> str | None:
    """Normalize date to YYYYMMDD"""
    if d is None: return None
    d2 = str(d).replace("-", "")
    if d2.isdigit() and len(d2) == 8: return d2
    try: return datetime.strptime(str(d), "%Y-%m-%d").strftime("%Y%m%d")
    except: return str(d)


def existing_dates(table: str) -> set[str]:
    p = DAILY_DIR / table
    if not p.exists(): return set()
    return {d.name.replace("date=", "") for d in p.iterdir() if d.is_dir() and d.name.startswith("date=")}


def get_trade_cal(pro, start: str, end: str) -> list[str]:
    try:
        cal = pro.trade_cal(start_date=nd(start), end_date=nd(end))
        if cal is not None and not cal.empty:
            trading = cal[cal["is_open"] == 1]
            return sorted(trading["cal_date"].tolist())
    except Exception as e:
        logger.warning("  trade_cal error: %s", e)
    return []


def get_stock_list(pro) -> list[str]:
    """Get all A-share stock symbols"""
    try:
        df = pro.stock_basic(exchange='', list_status='L')
        if df is not None and not df.empty:
            return df['ts_code'].tolist()
    except: pass
    # Fallback
    try:
        df = pro.daily_basic(trade_date=nd(TODAY_STR))
        if df is not None and not df.empty:
            return df['ts_code'].tolist()
    except: pass
    return []


def get_fund_list(pro) -> list[str]:
    """Get fund symbols"""
    try:
        df = pro.fund_basic(market='E')
        if df is not None and not df.empty:
            return df['ts_code'].tolist()[:20]  # limit to active
    except: pass
    return []


def save_table(table: str, df: pd.DataFrame) -> int:
    """Save DataFrame to Hive-partitioned Parquet, return rows written"""
    if df is None or df.empty: return 0
    df = df.copy()

    # Find date column
    dc = next((c for c in ["trade_date", "date", "end_date", "ann_date"] if c in df.columns), None)
    if dc is None:
        logger.warning("  [%s] no date column in %s", table, list(df.columns))
        return 0
    if dc != "date":
        df = df.rename(columns={dc: "date"})
    if not pd.api.types.is_datetime64_any_dtype(df["date"]):
        df["date"] = pd.to_datetime(df["date"], format="%Y%m%d", errors="coerce")
        df = df.dropna(subset=["date"])
    df["date"] = df["date"].astype("datetime64[us]")
    df["_source"] = df.get("_source", "tushare").fillna("tushare")

    # Symbol: prefer ts_code → symbol
    if "symbol" not in df.columns and "ts_code" in df.columns:
        df["symbol"] = df["ts_code"].astype(str)
    elif "symbol" in df.columns:
        df["symbol"] = df["symbol"].astype(str)

    for c in ["ts_code", "index_code", "fund_code"]:
        if c in df.columns: df = df.drop(columns=[c])

    total = 0
    for ds, grp in df.groupby(df["date"].dt.strftime("%Y-%m-%d")):
        grp = grp.drop_duplicates(subset=["symbol"], keep="last") if "symbol" in grp.columns else grp
        od = DAILY_DIR / table / f"date={ds}"
        od.mkdir(parents=True, exist_ok=True)
        fp = od / "data.parquet"
        if fp.exists():
            try:
                old = pd.read_parquet(fp)
                c = pd.concat([old, grp]).drop_duplicates(subset=["symbol"], keep="last")
                c.to_parquet(fp, index=False)
            except: grp.to_parquet(fp, index=False)
        else:
            grp.to_parquet(fp, index=False)
        total += len(grp)
    return total


def fetch_date(pro, method: str, table: str, dates: list[str]) -> int:
    """mode=date: iterate trade dates, call pro.METHOD(trade_date=YYYYMMDD)"""
    m = getattr(pro, method, None)
    if m is None: return 0
    total = 0
    for d in sorted(dates):
        try:
            r = m(trade_date=nd(d))
            if r is not None and not r.empty:
                # Normalize: don't add date column, tushare already has trade_date
                total += save_table(table, r)
            time.sleep(0.12)
        except Exception as e:
            logger.debug("  [%s] %s: %s", table, d, e)
    return total


def fetch_range(pro, method: str, table: str, start: str, end: str) -> int:
    """mode=range: one call with start_date/end_date"""
    m = getattr(pro, method, None)
    if m is None: return 0
    try:
        r = m(start_date=nd(start), end_date=nd(end))
        if r is not None and not r.empty:
            return save_table(table, r)
    except Exception as e:
        logger.debug("  [%s] range error: %s", table, e)
    return 0


def fetch_symbol(pro, method: str, table: str, symbols: list[str],
                 start: str, end: str) -> int:
    """mode=symbol: iterate symbols with ts_code + date range"""
    m = getattr(pro, method, None)
    if m is None: return 0
    total = 0
    for sym in symbols:
        try:
            r = m(ts_code=sym, start_date=nd(start), end_date=nd(end))
            if r is not None and not r.empty:
                total += save_table(table, r)
            time.sleep(0.1)
        except Exception as e:
            logger.debug("  [%s] %s: %s", table, sym, e)
    return total


# ── Main ────────────────────────────────────────────

def main():
    print("=" * 70)
    print(f"  数据修复脚本 — {TODAY_STR}")
    print("=" * 70)

    # 1. Tushare
    print("\n[1] Tushare API...")
    try:
        import tushare as ts
        token = os.environ.get("ANALYSIS_TUSHARE_TOKEN")
        if not token: raise RuntimeError("ANALYSIS_TUSHARE_TOKEN not set")
        ts.set_token(token)
        pro = ts.pro_api(timeout=30)
        test = pro.daily(ts_code="000001.SZ", start_date="20260701", end_date="20260702")
        print(f"  OK ({len(test) if test is not None else 0} rows)")
    except Exception as e:
        print(f"  FAIL: {e}")
        return 1

    # Check special tables that need symbol lists
    stocks = get_stock_list(pro)
    funds = get_fund_list(pro)
    print(f"  Stock list: {len(stocks)} symbols")
    print(f"  Fund list: {len(funds)} symbols")
    TABLES["stock_weekly"]["symbols"] = stocks
    TABLES["stock_monthly"]["symbols"] = stocks
    TABLES["etf_hist"]["symbols"] = funds
    TABLES["fund_nav"]["symbols"] = funds

    # 2. Status quo
    print("\n[2] Current coverage:")
    stats = {}
    for name, cfg in sorted(TABLES.items()):
        exist = existing_dates(name)
        last = max(exist) if exist else "none"
        logger.info("  %-24s %4d days  last: %s", name, len(exist), last)
        stats[name] = {"exist": exist, "last": last}

    # 3. Fetch
    print("\n[3] Fetching missing data:")
    total_rows = 0
    ok_names = []
    empty_names = []

    for name, cfg in sorted(TABLES.items()):
        exist = stats[name]["exist"]
        start, end = cfg["start"], cfg["end"]
        mode = cfg["mode"]

        # Skip if already up to date
        if max(exist, default="") >= end:
            logger.info("  [OK] %s: already up to date", name)
            continue

        logger.info("  [>>] %s (%s, %s..%s)", name, mode, start, end)

        if mode == "date":
            # Get missing trade dates
            missing = get_trade_cal(pro, start, end)
            missing = [d for d in missing if d not in exist]
            if not missing:
                logger.info("       nothing to update")
                continue
            logger.info("       %d missing dates", len(missing))
            n = fetch_date(pro, cfg["method"], name, missing)
        elif mode == "range":
            n = fetch_range(pro, cfg["method"], name, start, end)
        elif mode == "symbol":
            symbols = cfg.get("symbols", [])
            if not symbols:
                logger.warning("       no symbol list, skipping")
                continue
            logger.info("       %d symbols", len(symbols))
            n = fetch_symbol(pro, cfg["method"], name, symbols, start, end)
        else:
            n = 0

        if n > 0:
            total_rows += n
            ok_names.append(name)
            logger.info("       +%d rows OK", n)
        else:
            empty_names.append(name)
            logger.info("       no data (unlikely to be supported)")

        time.sleep(0.3)

    print(f"\n  Total: +{total_rows} rows, {len(ok_names)} OK, {len(empty_names)} empty")

    # 4. Unify fix
    print("\n[4] Running unify fix...")
    script = PROJECT_ROOT / "scripts" / "debug" / "unify_all_data.py"
    if script.exists():
        os.system(f"cd {PROJECT_ROOT} && uv run python {script} 2>&1 | tail -5")
        print("  Done")

    # 5. Report
    print("\n[5] Final status:")
    print("=" * 60)
    for name in sorted(TABLES):
        exist = existing_dates(name)
        last = max(exist) if exist else "N/A"
        first = min(exist) if exist else "N/A"
        status = "OK" if last >= "2026-07-01" else "STALE"
        logger.info("  %-4s %-24s %4dd  %s..%s", status, name, len(exist), first[:8], last[:8])

    print("\nDONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
