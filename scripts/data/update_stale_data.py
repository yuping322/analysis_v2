#!/usr/bin/env python3
"""Phase B: Update stale data via Tushare + AKShare fallback

Targets (tier 1 - quick wins):
1. index_weight → Tushare per-date (fast, batch)
2. stock_minute → Tushare with freq parameter
3. AKShare: bond_yield, currency_exchange_rate, crude_oil
4. AKShare: macro_indicator, social_financing, foreign_trade
5. ah_premium → AKShare per-symbol

Each section is independent; failure in one doesn't stop others.
"""

from __future__ import annotations

import logging
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import dotenv
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
dotenv.load_dotenv(PROJECT_ROOT / ".env", override=True)
sys.path.insert(0, str(PROJECT_ROOT))

LOG_DIR = PROJECT_ROOT / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

log_handler = logging.FileHandler(
    LOG_DIR / f"update_stale_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log",
    encoding="utf-8",
)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(), log_handler],
)
logger = logging.getLogger("update_stale")

DATA_DIR = PROJECT_ROOT / "data_cache" / "market_data" / "daily"
TODAY = datetime.now()
TODAY_STR = TODAY.strftime("%Y-%m-%d")


def nd(d: str) -> str:
    return d.replace("-", "") if d else ""


def existing_dates(table: str) -> set[str]:
    p = DATA_DIR / table
    if not p.exists():
        return set()
    return {
        d.name.replace("date=", "")
        for d in p.iterdir()
        if d.is_dir() and d.name.startswith("date=")
    }


def get_tushare():
    token = os.environ.get("ANALYSIS_TUSHARE_TOKEN")
    if not token:
        msg = "ANALYSIS_TUSHARE_TOKEN not set"
        raise RuntimeError(msg)
    import tushare as ts

    ts.set_token(token)
    return ts.pro_api(timeout=30)


def save_table(table: str, df: pd.DataFrame, date_col: str = "date") -> int:
    """Save DataFrame to Hive-partitioned Parquet, merging with existing data."""
    if df is None or df.empty:
        return 0
    df = df.copy()

    dc = next((c for c in [date_col, "trade_date", "date"] if c in df.columns), None)
    if dc is None:
        dc = next(
            (c for c in df.columns if "date" in c.lower() or "month" in c.lower()), None
        )
    if dc is None:
        logger.warning("  [%s] no date column (cols: %s)", table, list(df.columns))
        return 0

    if dc != "date":
        df = df.rename(columns={dc: "date"})

    date_samples = df["date"].dropna().unique()[:5]
    first_date_str = str(date_samples[0]) if len(date_samples) > 0 else ""

    if not pd.api.types.is_datetime64_any_dtype(df["date"]):
        if first_date_str.isdigit() and len(first_date_str) == 6:
            df["date"] = pd.to_datetime(
                df["date"].astype(str) + "01", format="%Y%m%d", errors="coerce"
            )
        elif "Q" in str(first_date_str) and len(str(first_date_str)) <= 7:
            ym = df["date"].astype(str).str.extract(r"(\d{4})Q(\d)")
            df["date"] = pd.to_datetime(
                ym[0]
                + "-"
                + (ym[1].astype(int) * 3 - 2).astype(str).str.zfill(2)
                + "-01",
                errors="coerce",
            )
        elif first_date_str.replace("-", "").isdigit() and len(first_date_str) <= 10:
            df["date"] = pd.to_datetime(df["date"].astype(str), errors="coerce")
        else:
            df["date"] = pd.to_datetime(df["date"].astype(str), errors="coerce")

    df = df.dropna(subset=["date"])
    df["date"] = df["date"].astype("datetime64[us]")

    if "_source" not in df.columns:
        df["_source"] = "tushare" if "_source" not in df.columns else "akshare"

    # Normalize symbol columns
    for src_col, dst_col in [
        ("ts_code", "symbol"),
        ("index_code", "symbol"),
        ("fund_code", "symbol"),
        ("etf_code", "symbol"),
    ]:
        if dst_col not in df.columns and src_col in df.columns:
            df[dst_col] = df[src_col].astype(str)
            df = df.drop(columns=[src_col])
            break

    if "symbol" in df.columns:
        df["symbol"] = df["symbol"].str.strip()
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
                merged = pd.concat([old, grp], ignore_index=True)
                if "symbol" in merged.columns:
                    merged = merged.drop_duplicates(subset=["symbol"], keep="last")
                else:
                    merged = merged.drop_duplicates(keep="last")
                merged.to_parquet(fp, index=False, compression="zstd")
            except Exception as e:
                logger.warning("  Merge error for %s: %s — overwriting", ds, e)
                grp.to_parquet(fp, index=False, compression="zstd")
        else:
            grp.to_parquet(fp, index=False, compression="zstd")
        total += len(grp)
    return total


# =========== 1. index_weight via Tushare ===========


def update_index_weight():
    """Update index_weight via Tushare per-date"""
    logger.info("\n" + "=" * 60)
    logger.info("Update: index_weight via Tushare")
    logger.info("=" * 60)

    pro = get_tushare()
    existing = existing_dates("index_weight")

    # Find missing dates from 2026-05-29 to today
    start_dt = datetime(2026, 5, 29)
    missing = []
    for i in range((TODAY - start_dt).days + 1):
        d = (start_dt + timedelta(days=i)).strftime("%Y-%m-%d")
        if d not in existing:
            missing.append(d)

    logger.info(
        "  Missing dates: %d (from %s to %s)",
        len(missing),
        missing[0] if missing else "none",
        missing[-1] if missing else "none",
    )

    if not missing:
        logger.info("  Already up-to-date!")
        return

    total = 0
    for d in sorted(missing):
        try:
            df = pro.index_weight(trade_date=nd(d))
            if df is not None and not df.empty:
                df = df.rename(columns={"trade_date": "date", "con_code": "symbol"})
                n = save_table("index_weight", df)
                total += n
            time.sleep(0.15)  # ~400 calls/min
        except Exception as e:
            logger.debug("  index_weight %s: %s", d, e)

    logger.info("  index_weight: +%d rows", total)


# =========== 2. stock_minute via Tushare ===========


def update_stock_minute():
    """Try to update stock_minute"""
    logger.info("\n" + "=" * 60)
    logger.info("Update: stock_minute (try stk_mins)")
    logger.info("=" * 60)

    pro = get_tushare()

    # Try with freq parameter
    for freq in ["1min", "5min", "15min", "30min", "60min"]:
        try:
            df = pro.query(
                "stk_mins",
                ts_code="000001.SZ",
                start_date="20260701",
                end_date=TODAY_STR.replace("-", ""),
                freq=freq,
            )
            if df is not None and not df.empty:
                logger.info(
                    "  stk_mins freq=%s: %d rows, cols: %s",
                    freq,
                    len(df),
                    list(df.columns),
                )
                # Save if we got data
                n = save_table("stock_minute", df)
                logger.info("  stock_minute: +%d rows (freq=%s)", n, freq)
                break
        except Exception as e:
            logger.debug("  stk_mins freq=%s: %s", freq, e)

    logger.info("  stock_minute update attempted")


# =========== 3. AKShare: bond_yield, currency_exchange_rate, crude_oil ===========


def try_akshare_bond_yield():
    """Try AKShare bond_china_yield to update bond_yield"""
    logger.info("\n" + "=" * 60)
    logger.info("AKShare: bond_yield")
    logger.info("=" * 60)

    try:
        import akshare as ak

        # bond_china_yield returns daily yield curve data
        # Check what it returns
        df = ak.bond_china_yield()
        if df is not None and not df.empty:
            logger.info(
                "  bond_china_yield: %d rows, cols: %s", len(df), list(df.columns)
            )
            logger.info("  date range: %s ~ %s", df.index[0], df.index[-1])
            # See if dates go past 2021-01-22
            if hasattr(df, "index"):
                last_date = str(df.index[-1]) if len(df) > 0 else "unknown"
                logger.info("  Last date: %s", last_date)
        else:
            logger.warning("  bond_china_yield returned empty")
    except Exception as e:
        logger.warning("  bond_china_yield: %s", e)


def try_akshare_currency():
    """Try AKShare currency_boc_safe"""
    logger.info("\n" + "=" * 60)
    logger.info("AKShare: currency_exchange_rate")
    logger.info("=" * 60)

    try:
        import akshare as ak

        df = ak.currency_boc_safe()
        if df is not None and not df.empty:
            logger.info(
                "  currency_boc_safe: %d rows, cols: %s", len(df), list(df.columns)
            )
        else:
            logger.warning("  currency_boc_safe returned empty")
    except Exception as e:
        logger.warning("  currency_boc_safe: %s", e)


def try_akshare_crude_oil():
    """Try AKShare energy_oil_hist"""
    logger.info("\n" + "=" * 60)
    logger.info("AKShare: crude_oil")
    logger.info("=" * 60)

    try:
        import akshare as ak

        df = ak.energy_oil_hist()
        if df is not None and not df.empty:
            logger.info(
                "  energy_oil_hist: %d rows, cols: %s", len(df), list(df.columns)
            )
            logger.info("  date range: %s ~ %s", df.index[0], df.index[-1])
        else:
            logger.warning("  energy_oil_hist returned empty")
    except Exception as e:
        logger.warning("  energy_oil_hist: %s", e)


def try_akshare_macro():
    """Try AKShare for macro data"""
    logger.info("\n" + "=" * 60)
    logger.info("AKShare: macro_indicator / social_financing / foreign_trade")
    logger.info("=" * 60)

    try:
        import akshare as ak

        # Test macro_china_money_supply for social_financing
        logger.info("--- macro_china_money_supply ---")
        df = ak.macro_china_money_supply()
        if df is not None and not df.empty:
            logger.info("  %d rows, cols: %s", len(df), list(df.columns))
            logger.info("  date range: %s ~ %s", df.index[0], df.index[-1])

        # Test macro_china_trade_balance for foreign_trade
        logger.info("--- macro_china_trade_balance ---")
        df = ak.macro_china_trade_balance()
        if df is not None and not df.empty:
            logger.info("  %d rows, cols: %s", len(df), list(df.columns))
            logger.info("  date range: %s ~ %s", df.index[0], df.index[-1])

        # Test macro_china_gdp for macro_indicator
        logger.info("--- macro_china_gdp ---")
        df = ak.macro_china_gdp()
        if df is not None and not df.empty:
            logger.info("  %d rows, cols: %s", len(df), list(df.columns))
            logger.info("  date range: %s ~ %s", df.index[0], df.index[-1])

    except Exception as e:
        logger.warning("  AKShare macro: %s", e)


# =========== Main ===========


def main():
    logger.info(
        "=== Update Stale Data started at %s ===",
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    )

    # Tier 1: Quick wins
    update_index_weight()
    update_stock_minute()

    # Tier 2: AKShare exploration
    try_akshare_bond_yield()
    try_akshare_currency()
    try_akshare_crude_oil()
    try_akshare_macro()

    logger.info("\n=== All phase B tasks completed ===")


if __name__ == "__main__":
    main()
