#!/usr/bin/env python3
"""
Comprehensive fix for all remaining stock_daily issues:
1. 33 NaN adjust partitions in 2026 Q1
2. 2007-09~12 historical gap
3. 2004 sparse partitions refresh
4. 2002-2003 gaps (sample dates)
"""

from __future__ import annotations

import logging
import sys
import time
import warnings
from datetime import datetime

sys.path.insert(0, "/Users/fengzhi/Downloads/git2/analysis_v2")
warnings.filterwarnings("ignore", category=FutureWarning, module="tushare")

import pandas as pd
import tushare as ts

from analysis_v2.core.schemas import TABLES, get_table_schema
from analysis_v2.core.store import StoreManager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    force=True,
)
logger = logging.getLogger(__name__)

STORE_DIR = "/Users/fengzhi/Downloads/git2/analysis_v2/data_cache/market_data"
ADJUST_TYPES = ("qfq", "hfq", "none")


def load_symbols() -> list[str]:
    path = "/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/core/all_symbols.txt"
    with open(path) as f:
        symbols = [line.strip() for line in f if line.strip()]
    logger.info("Loaded %d symbols", len(symbols))
    return symbols


def _init_pro():
    from analysis_v2.core.config import TUSHARE_TOKEN

    if not TUSHARE_TOKEN:
        raise RuntimeError("TUSHARE_TOKEN not found")
    ts.set_token(TUSHARE_TOKEN)
    return ts.pro_api()


def _normalize_date(d: str) -> str:
    return d.replace("-", "")


def fetch_all_daily(pro_obj, target_date: str) -> pd.DataFrame | None:
    dt = _normalize_date(target_date)
    try:
        df = pro_obj.query("daily", trade_date=dt)
    except Exception as e:
        logger.warning("  pro.query('daily', trade_date=%s) failed: %s", dt, e)
        return None
    if df is None or df.empty:
        return None
    df = df.rename(columns={"trade_date": "date", "vol": "volume"})
    df["date"] = pd.to_datetime(df["date"])
    for col in ["open", "high", "low", "close", "volume", "amount"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if "amount" in df.columns:
        df["amount"] = df["amount"] * 1000
    if "volume" in df.columns:
        df["volume"] = df["volume"] * 100
    return df


def fetch_adj_factor(pro_obj, target_date: str) -> pd.DataFrame | None:
    dt = _normalize_date(target_date)
    try:
        adj = pro_obj.query("adj_factor", trade_date=dt)
    except Exception:
        return None
    if adj is None or adj.empty:
        return None
    adj["adj_factor"] = pd.to_numeric(adj["adj_factor"], errors="coerce")
    return adj


def compute_adjust(
    daily_raw: pd.DataFrame,
    adj_factor_df: pd.DataFrame | None,
    latest_adj_df: pd.DataFrame | None,
    adjust: str,
) -> pd.DataFrame:
    result = daily_raw.copy()
    if adjust == "none":
        result["adjust"] = "none"
        return result
    if adj_factor_df is None or adj_factor_df.empty:
        result["adjust"] = adjust
        return result
    factor_map = dict(zip(adj_factor_df["ts_code"], adj_factor_df["adj_factor"]))
    result["adj_factor"] = result["ts_code"].map(factor_map).fillna(1.0)
    af = result["adj_factor"]
    if adjust == "hfq":
        for col in ["open", "high", "low", "close"]:
            if col in result.columns:
                result[col] = result[col] * af
    elif adjust == "qfq":
        if latest_adj_df is not None and not latest_adj_df.empty:
            latest_map = dict(
                zip(latest_adj_df["ts_code"], latest_adj_df["adj_factor"])
            )
            latest_af = result["ts_code"].map(latest_map).fillna(1.0)
        else:
            latest_af = af
        for col in ["open", "high", "low", "close"]:
            if col in result.columns:
                result[col] = result[col] * af / latest_af
    result["adjust"] = adjust
    result = result.drop(columns=["adj_factor"])
    return result


def fix_one_date(
    target_date: str,
    symbols: list[str],
    manager: StoreManager,
    pro_obj,
    latest_adj_df: pd.DataFrame | None,
    schema_def,
) -> dict:
    logger.info("Fixing: %s", target_date)
    t0 = time.time()
    symbol_set = set(symbols)

    daily_raw = fetch_all_daily(pro_obj, target_date)
    if daily_raw is None or daily_raw.empty:
        return {"date": target_date, "error": "no raw data"}

    daily_raw = daily_raw[daily_raw["ts_code"].isin(symbol_set)]
    if daily_raw.empty:
        return {"date": target_date, "error": "no matching symbols"}

    adj_df = fetch_adj_factor(pro_obj, target_date)

    total = 0
    for adj in ADJUST_TYPES:
        adjusted = compute_adjust(daily_raw, adj_df, latest_adj_df, adj)
        if "ts_code" in adjusted.columns and "symbol" not in adjusted.columns:
            adjusted = adjusted.rename(columns={"ts_code": "symbol"})
        for col in schema_def.schema:
            if col not in adjusted.columns:
                adjusted[col] = None
        adjusted = adjusted[[c for c in schema_def.schema if c in adjusted.columns]]
        manager.upsert_write("stock_daily", adjusted, partition_value=target_date)
        total += len(adjusted)

    final = manager.read("stock_daily", where={"date": target_date}, columns=["adjust"])
    adj_dist = final["adjust"].value_counts(dropna=False).to_dict()
    t1 = time.time()
    logger.info(
        "  %s: %d rows, dist=%s (%.0fs)", target_date, len(final), adj_dist, t1 - t0
    )
    return {
        "date": target_date,
        "total": len(final),
        "adjusts": adj_dist,
        "elapsed_s": t1 - t0,
    }


def get_trading_days(pro_obj, start_date: str, end_date: str) -> list[str]:
    """Get trading days from Tushare calendar API."""
    start = _normalize_date(start_date)
    end = _normalize_date(end_date)
    try:
        df = pro_obj.query("trade_cal", start_date=start, end_date=end)
        if df is not None and not df.empty:
            trading = df[df["is_open"] == 1]["cal_date"]
            return sorted(trading.strftime("%Y-%m-%d").tolist())
    except Exception:
        pass
    return []


if __name__ == "__main__":
    symbols = load_symbols()
    manager = StoreManager(STORE_DIR, table_registry=TABLES)
    schema_def = get_table_schema("stock_daily")
    pro_obj = _init_pro()

    # Preload latest adj_factor
    logger.info("Loading latest adj_factor for qfq reference...")
    today = datetime.now().strftime("%Y-%m-%d")
    latest_adj_df = fetch_adj_factor(pro_obj, today)
    if latest_adj_df is not None:
        logger.info("  Latest adj_factor: %d stocks", len(latest_adj_df))
    else:
        latest_adj_df = fetch_adj_factor(pro_obj, "2026-05-08")
        if latest_adj_df is not None:
            logger.info("  Using 2026-05-08 adj_factor: %d stocks", len(latest_adj_df))
        else:
            logger.info("  No latest adj_factor available")

    all_results = []

    # === FIX 1: 33 NaN adjust partitions in 2026 Q1 ===
    logger.info("\n%s", "=" * 60)
    logger.info("FIX 1: 33 NaN adjust partitions in 2026 Q1")
    q1_nan = [
        "2026-01-05",
        "2026-01-06",
        "2026-01-07",
        "2026-01-08",
        "2026-01-12",
        "2026-01-13",
        "2026-01-14",
        "2026-01-20",
        "2026-01-21",
        "2026-01-22",
        "2026-01-23",
        "2026-01-26",
        "2026-01-27",
        "2026-01-28",
        "2026-01-29",
        "2026-01-30",
        "2026-02-02",
        "2026-02-03",
        "2026-02-04",
        "2026-02-05",
        "2026-02-06",
        "2026-02-10",
        "2026-02-11",
        "2026-02-12",
        "2026-02-13",
        "2026-02-24",
        "2026-02-25",
        "2026-02-26",
        "2026-02-27",
        "2026-03-02",
        "2026-03-03",
        "2026-03-04",
        "2026-03-05",
    ]
    for dt in q1_nan:
        all_results.append(
            fix_one_date(dt, symbols, manager, pro_obj, latest_adj_df, schema_def)
        )

    # === FIX 2: 2007-09~12 historical gap ===
    logger.info("\n%s", "=" * 60)
    logger.info("FIX 2: 2007-09~12 historical gap")
    trading_days_2007_q4 = get_trading_days(pro_obj, "2007-09-01", "2007-12-31")
    logger.info("  Found %d trading days in 2007-09~12", len(trading_days_2007_q4))
    for dt in trading_days_2007_q4:
        all_results.append(
            fix_one_date(dt, symbols, manager, pro_obj, latest_adj_df, schema_def)
        )

    # === FIX 3: 2004 refresh ===
    logger.info("\n%s", "=" * 60)
    logger.info("FIX 3: 2004 refresh (existing partitions need clean data)")
    trading_days_2004 = get_trading_days(pro_obj, "2004-01-01", "2004-12-31")
    logger.info("  Found %d trading days in 2004", len(trading_days_2004))
    for dt in trading_days_2004:
        all_results.append(
            fix_one_date(dt, symbols, manager, pro_obj, latest_adj_df, schema_def)
        )

    # === FIX 4: 2002-2003 ===
    logger.info("\n%s", "=" * 60)
    logger.info("FIX 4: 2002-2003 gaps (probing Tushare coverage)")
    for year in ["2002", "2003"]:
        days = get_trading_days(pro_obj, f"{year}-01-01", f"{year}-12-31")
        if days:
            logger.info(
                "  %s: %d trading days found, attempting first batch...",
                year,
                len(days),
            )
            for dt in days[:10]:  # Try first 10 to test coverage
                all_results.append(
                    fix_one_date(
                        dt, symbols, manager, pro_obj, latest_adj_df, schema_def
                    )
                )
            if len(days) > 10:
                logger.info(
                    "  More dates available for %s, running remaining %d...",
                    year,
                    len(days) - 10,
                )
                for dt in days[10:]:
                    all_results.append(
                        fix_one_date(
                            dt, symbols, manager, pro_obj, latest_adj_df, schema_def
                        )
                    )
        else:
            logger.info("  %s: No trading days from Tushare", year)

    # === Summary ===
    logger.info("\n%s", "=" * 60)
    logger.info("SUMMARY")
    errors = [r for r in all_results if "error" in r]
    success = [r for r in all_results if "error" not in r]
    nan_after = 0
    for r in success:
        for adj_type, count in r.get("adjusts", {}).items():
            if (
                adj_type == "<NA>"
                or adj_type is None
                or (isinstance(adj_type, float) and np.isnan(adj_type))
            ):
                nan_after += count
    logger.info("  Success: %d dates, Failed: %d dates", len(success), len(errors))
    logger.info("  NaN adjust rows remaining: %d", nan_after)
    if errors:
        logger.info("  Sample errors:")
        for r in errors[:5]:
            logger.info("    %s", r)
