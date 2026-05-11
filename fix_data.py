#!/usr/bin/env python3
"""
数据修复脚本 v5 - 使用 pro.query('daily', trade_date=X) 全市场单次查询
适配器内部对 list symbol 做了 2s/symbol 循环，绕过它直接调用 tushare API。
单日：2 次 API 调用（daily + adj_factor），计算 3 种 adjust。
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
    """从 config 读取 token 初始化 tushare Pro API。"""
    from analysis_v2.core.config import TUSHARE_TOKEN

    if not TUSHARE_TOKEN:
        raise RuntimeError("TUSHARE_TOKEN not found")
    ts.set_token(TUSHARE_TOKEN)
    return ts.pro_api()


def _normalize_date(d: str) -> str:
    """YYYY-MM-DD → YYYYMMDD"""
    return d.replace("-", "")


def _ts_code_to_symbol(df: pd.DataFrame) -> pd.DataFrame:
    """ts_code 列重命名为 symbol（如果存在）。"""
    if "ts_code" in df.columns and "symbol" not in df.columns:
        df = df.rename(columns={"ts_code": "symbol"})
    return df


def fetch_all_daily(pro_obj, target_date: str) -> pd.DataFrame | None:
    """获取全市场单日 K 线数据（不复权）。"""
    dt = _normalize_date(target_date)
    try:
        df = pro_obj.query("daily", trade_date=dt)
    except Exception as e:
        logger.warning("  pro.query('daily', trade_date=%s) failed: %s", dt, e)
        return None
    if df is None or df.empty:
        logger.warning("  pro.query('daily', trade_date=%s): empty", dt)
        return None
    df = df.rename(columns={"trade_date": "date", "vol": "volume"})
    df["date"] = pd.to_datetime(df["date"])
    # 统一数值类型
    for col in ["open", "high", "low", "close", "volume", "amount"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    # Tushare amount 单位为千元 → 元
    if "amount" in df.columns:
        df["amount"] = df["amount"] * 1000
    # Tushare volume 单位为手 → 股
    if "volume" in df.columns:
        df["volume"] = df["volume"] * 100
    return df


def fetch_adj_factor(pro_obj, target_date: str) -> pd.DataFrame | None:
    """获取全市场 adj_factor（单日）。"""
    dt = _normalize_date(target_date)
    try:
        adj = pro_obj.query("adj_factor", trade_date=dt)
    except Exception as e:
        logger.warning("  pro.query('adj_factor', trade_date=%s) failed: %s", dt, e)
        return None
    if adj is None or adj.empty:
        return None
    adj["adj_factor"] = pd.to_numeric(adj["adj_factor"], errors="coerce")
    return adj  # cols: ts_code, trade_date, adj_factor


def compute_adjust(
    daily_raw: pd.DataFrame,
    adj_factor_df: pd.DataFrame | None,
    latest_adj_df: pd.DataFrame | None,
    adjust: str,
) -> pd.DataFrame:
    """从原始 daily 数据和 adj_factor 计算指定 adjust 类型。"""
    result = daily_raw.copy()

    if adjust == "none":
        result["adjust"] = "none"
        return result

    if adj_factor_df is None or adj_factor_df.empty:
        logger.warning("  adj_factor unavailable for %s, falling back to raw", adjust)
        result["adjust"] = adjust
        return result

    # 合并 adj_factor（以 ts_code 为键）
    factor_map = dict(zip(adj_factor_df["ts_code"], adj_factor_df["adj_factor"]))
    result["adj_factor"] = result["ts_code"].map(factor_map).fillna(1.0)
    af = result["adj_factor"]

    if adjust == "hfq":
        for col in ["open", "high", "low", "close"]:
            if col in result.columns:
                result[col] = result[col] * af
    elif adjust == "qfq":
        # qfq = raw * adj_factor / latest_adj_factor
        if latest_adj_df is not None and not latest_adj_df.empty:
            latest_map = dict(
                zip(latest_adj_df["ts_code"], latest_adj_df["adj_factor"])
            )
            latest_af = result["ts_code"].map(latest_map).fillna(1.0)
        else:
            latest_af = af  # fallback: same as adj_factor (no adjustment)
        for col in ["open", "high", "low", "close"]:
            if col in result.columns:
                result[col] = result[col] * af / latest_af

    result["adjust"] = adjust
    result = result.drop(columns=["adj_factor"])

    return result


def fix_partition(
    target_date: str,
    symbols: list[str],
    manager: StoreManager,
    pro_obj,
    latest_adj_df: pd.DataFrame | None,
    schema_def,
) -> dict:
    """修复单个 stock_daily 日期分区 — 使用全市场单次查询。"""
    logger.info("=" * 60)
    logger.info("Fixing stock_daily: %s", target_date)

    # 检查现有数据
    try:
        existing = manager.read(
            "stock_daily", where={"date": target_date}, columns=["adjust"]
        )
        raw_adjusts = set(existing["adjust"].dropna().unique())
        clean_adjusts = {a for a in raw_adjusts if a != "__NULL__"}
        if clean_adjusts == set(ADJUST_TYPES):
            row_count = len(existing)
            if row_count >= 900:
                logger.info(
                    "  Already complete (%d rows, all 3 adjust types), skipping",
                    row_count,
                )
                return {"date": target_date, "skipped": True, "total": row_count}
            logger.warning(
                "  Has all 3 adjust types but only %d rows, re-fetching", row_count
            )
            clean_adjusts = set()
        else:
            logger.info(
                "  Has: %s, missing: %s",
                clean_adjusts,
                set(ADJUST_TYPES) - clean_adjusts,
            )
    except Exception as e:
        logger.info("  No existing data: %s", e)
        clean_adjusts = set()

    t0 = time.time()
    symbol_set = set(symbols)

    # 拉取全市场一日数据（raw）
    daily_raw = fetch_all_daily(pro_obj, target_date)
    if daily_raw is None or daily_raw.empty:
        logger.warning("  No raw daily data for %s", target_date)
        return {"date": target_date, "error": "no raw data"}

    # 拉取 adj_factor
    adj_df = fetch_adj_factor(pro_obj, target_date)

    # 过滤到我们的 symbol 集
    daily_raw = daily_raw[daily_raw["ts_code"].isin(symbol_set)]

    total = 0
    for adj in ADJUST_TYPES:
        if adj in clean_adjusts:
            logger.info("  adjust=%s already present, skipping", adj)
            continue

        # 计算复权
        adjusted = compute_adjust(daily_raw, adj_df, latest_adj_df, adj)
        # 先转 symbol 列名，再 schema 对齐（否则 ts_code 被丢弃）
        adjusted = _ts_code_to_symbol(adjusted)

        # schema 对齐
        for col in schema_def.schema:
            if col not in adjusted.columns:
                adjusted[col] = None
        adjusted = adjusted[[c for c in schema_def.schema if c in adjusted.columns]]

        manager.upsert_write("stock_daily", adjusted, partition_value=target_date)
        total += len(adjusted)
        logger.info("  adjust=%s: %d rows written", adj, len(adjusted))

    t1 = time.time()
    final = manager.read("stock_daily", where={"date": target_date}, columns=["adjust"])
    adj_dist = final["adjust"].value_counts(dropna=False).to_dict()
    logger.info("  Done in %.0fs: %d rows, dist=%s", t1 - t0, len(final), adj_dist)
    return {
        "date": target_date,
        "total": len(final),
        "adjusts": adj_dist,
        "elapsed_s": t1 - t0,
    }


def fix_valuation(target_date: str, symbols: list[str], manager: StoreManager) -> dict:
    """修复 stock_valuation 单日分区。"""
    logger.info("=" * 60)
    logger.info("Fixing stock_valuation: %s", target_date)

    pro_obj = _init_pro()
    symbol_set = set(symbols)
    dt = _normalize_date(target_date)

    raw = None
    for attempt in range(1, 4):
        try:
            raw = pro_obj.daily_basic(trade_date=dt)
            if raw is not None and not raw.empty:
                break
        except Exception as e:
            logger.warning("  daily_basic attempt %d/3 failed: %s", attempt, e)
            time.sleep(1.5 * attempt)

    if raw is None or raw.empty:
        logger.warning("  stock_valuation: no data for %s", target_date)
        return {"date": target_date, "error": "no data"}

    raw = raw.rename(columns={"trade_date": "date"})
    raw["date"] = pd.to_datetime(raw["date"])
    if "ts_code" in raw.columns and "symbol" not in raw.columns:
        raw = raw.rename(columns={"ts_code": "symbol"})

    # 只保留 symbol_set 中的股票
    if "symbol" in raw.columns:
        raw = raw[raw["symbol"].isin(symbol_set)]

    schema_def = get_table_schema("stock_valuation")
    for col in schema_def.schema:
        if col not in raw.columns:
            raw[col] = None
    raw = raw[[c for c in schema_def.schema if c in raw.columns]]

    manager.upsert_write("stock_valuation", raw, partition_value=target_date)
    final = manager.read("stock_valuation", where={"date": target_date})
    logger.info("  Final stock_valuation: %d rows", len(final))
    return {"date": target_date, "total": len(final)}


if __name__ == "__main__":
    symbols = load_symbols()
    manager = StoreManager(STORE_DIR, table_registry=TABLES)
    schema_def = get_table_schema("stock_daily")
    pro_obj = _init_pro()

    # 预加载最新的 adj_factor（用于 qfq 计算）
    logger.info("Loading latest adj_factor for qfq reference...")
    # 用今天的日期或最近交易日
    today = datetime.now().strftime("%Y-%m-%d")
    latest_adj_df = fetch_adj_factor(pro_obj, today)
    if latest_adj_df is not None:
        logger.info("  Latest adj_factor: %d stocks", len(latest_adj_df))
    else:
        logger.info("  No latest adj_factor (will fall back to date adj_factor)")

    missing_dates = [
        "2026-01-09",
        "2026-01-15",
        "2026-01-16",
        "2026-01-19",
        "2026-04-17",
        "2026-04-20",
        "2026-04-21",
    ]
    results = []
    for dt in missing_dates:
        results.append(
            fix_partition(dt, symbols, manager, pro_obj, latest_adj_df, schema_def)
        )

    # 修复 stock_valuation
    results.append(fix_valuation("2026-03-27", symbols, manager))

    logger.info("=" * 60)
    logger.info("ALL DONE.")
    for r in results:
        logger.info("  %s", r)
