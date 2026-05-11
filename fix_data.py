#!/usr/bin/env python3
"""
数据修复脚本 v2 - 并发 Tushare API + 单次 upsert，高效修复缺失分区
"""
from __future__ import annotations

import warnings, sys, os, logging, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

sys.path.insert(0, "/Users/fengzhi/Downloads/git2/analysis_v2")
os.environ.setdefault("ANALYSIS_DEFAULT_DATA_SOURCE", "tushare")
warnings.filterwarnings("ignore", category=FutureWarning, module="tushare")

import pandas as pd
from analysis_v2.core.store import StoreManager
from analysis_v2.data.tushare_adapter import TushareDataSource
from analysis_v2.core.schemas import get_table_schema, TABLES

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    force=True,
)
logger = logging.getLogger(__name__)

STORE_DIR = "/Users/fengzhi/Downloads/git2/analysis_v2/data_cache/market_data"
ADJUST_TYPES = ("qfq", "hfq", "none")
BATCH_SIZE = 30           # 每批 symbols 数量
WORKERS = 4              # 并发拉 API（保守避免限速）


def load_symbols() -> list[str]:
    path = "/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/core/all_symbols.txt"
    symbols = []
    with open(path) as f:
        for line in f:
            s = line.strip()
            if s:
                symbols.append(s)
    logger.info("Loaded %d symbols", len(symbols))
    return symbols


def _fetch_batch(args) -> list[pd.DataFrame]:
    """单线程：拉取一批 symbols 的单种 adjust，返回 DataFrame 列表。"""
    batch, target_date, adjust, ds = args
    frames = []
    try:
        raw = ds.get_stock_daily(
            batch,
            start_date=target_date,
            end_date=target_date,
            adjust=adjust,
        )
    except Exception as e:
        logger.warning("  Tushare error (adjust=%s, batch_len=%d): %s", adjust, len(batch), e)
        return frames

    if raw is None:
        return frames
    if isinstance(raw, dict):
        for sym, df in raw.items():
            if df is None or df.empty:
                continue
            flat = df.reset_index()
            idx_col = df.index.name or "index"
            if "date" not in flat.columns and idx_col in flat.columns:
                flat = flat.rename(columns={idx_col: "date"})
            flat["symbol"] = sym
            flat["adjust"] = adjust
            frames.append(flat)
    elif isinstance(raw, pd.DataFrame) and not raw.empty:
        flat = raw.reset_index()
        idx_col = raw.index.name or "index"
        if "date" not in flat.columns and idx_col in flat.columns:
            flat = flat.rename(columns={idx_col: "date"})
        flat["adjust"] = adjust
        frames.append(flat)
    return frames


def fetch_all(target_date: str, symbols: list[str]) -> pd.DataFrame:
    """并发拉取所有 symbols 的所有 adjust 类型，返回合并 DataFrame。"""
    ds = TushareDataSource()
    tasks = []
    for adj in ADJUST_TYPES:
        for i in range(0, len(symbols), BATCH_SIZE):
            batch = symbols[i:i + BATCH_SIZE]
            tasks.append((batch, target_date, adj, ds))

    logger.info("  Launching %d API tasks (%d symbols × %d adjusts × %d batches/adj)",
                 len(tasks), len(symbols), len(ADJUST_TYPES), len(tasks) // len(ADJUST_TYPES))

    all_frames = []
    with ThreadPoolExecutor(max_workers=WORKERS) as executor:
        futures = {executor.submit(_fetch_batch, t): t for t in tasks}
        done = 0
        for future in as_completed(futures):
            done += 1
            if done % 10 == 0:
                logger.info("  Progress: %d/%d tasks done", done, len(tasks))
            frames = future.result()
            all_frames.extend(frames)

    if not all_frames:
        return pd.DataFrame()

    combined = pd.concat(all_frames, ignore_index=True)

    # 过滤日期
    if "date" in combined.columns:
        norm_date = pd.Timestamp(target_date)
        combined = combined[combined["date"] == norm_date]

    # 确保 adjust 值标准化
    combined["adjust"] = combined["adjust"].apply(
        lambda x: x if x in ADJUST_TYPES else "qfq"
    )
    return combined


def fix_partition(target_date: str, symbols: list[str], manager: StoreManager) -> dict:
    """修复单个 stock_daily 日期分区。"""
    logger.info("=" * 60)
    logger.info("Fixing stock_daily: %s", target_date)

    # 检查现有 adjust 状态
    try:
        existing = manager.read("stock_daily", where={"date": target_date}, columns=["adjust"])
        clean_adjusts = set(existing["adjust"].dropna().unique()) - {"__NULL__"}
        if clean_adjusts == set(ADJUST_TYPES):
            logger.info("  Already complete (all 3 adjust types), skipping")
            return {"date": target_date, "skipped": True, "total": len(existing)}
        elif clean_adjusts:
            logger.info("  Has partial data: %s, will fill missing: %s",
                        clean_adjusts, set(ADJUST_TYPES) - clean_adjusts)
    except Exception as e:
        logger.info("  No existing data or error: %s", e)
        clean_adjusts = set()

    # 拉数据
    t0 = time.time()
    combined = fetch_all(target_date, symbols)
    t1 = time.time()
    logger.info("  Fetched %d total rows in %.1fs", len(combined), t1 - t0)

    if combined.empty:
        logger.warning("  No data fetched!")
        return {"date": target_date, "error": "no data"}

    # 对齐 schema
    schema_def = get_table_schema("stock_daily")
    for col in schema_def.schema:
        if col not in combined.columns:
            combined[col] = None
    combined = combined[[c for c in schema_def.schema if c in combined.columns]]

    # 写入
    t2 = time.time()
    manager.upsert_write("stock_daily", combined, partition_value=target_date)
    t3 = time.time()
    logger.info("  Upsert took %.1fs", t3 - t2)

    # 验证
    final = manager.read("stock_daily", where={"date": target_date}, columns=["adjust"])
    adj_dist = final["adjust"].value_counts(dropna=False).to_dict()
    logger.info("  Final: %d rows, dist=%s", len(final), adj_dist)
    return {"date": target_date, "total": len(final), "adjusts": adj_dist}


def fix_valuation(target_date: str, symbols: list[str], manager: StoreManager) -> dict:
    """修复单个 stock_valuation 日期分区。"""
    logger.info("=" * 60)
    logger.info("Fixing stock_valuation: %s", target_date)

    ds = TushareDataSource()
    all_frames = []
    for i in range(0, len(symbols), BATCH_SIZE):
        batch = symbols[i:i + BATCH_SIZE]
        try:
            raw = ds.get_daily_basic(
                batch,
                start_date=target_date,
                end_date=target_date,
            )
        except Exception as e:
            logger.warning("  Tushare error: %s", e)
            continue
        if raw is None:
            continue
        if isinstance(raw, dict):
            for sym, df in raw.items():
                if df is None or df.empty:
                    continue
                flat = df.reset_index()
                idx_col = df.index.name or "index"
                if "date" not in flat.columns and idx_col in flat.columns:
                    flat = flat.rename(columns={idx_col: "date"})
                flat["symbol"] = sym
                all_frames.append(flat)
        elif isinstance(raw, pd.DataFrame) and not raw.empty:
            flat = raw.reset_index()
            all_frames.append(flat)

    if not all_frames:
        logger.warning("  No data fetched for stock_valuation %s", target_date)
        return {"date": target_date, "error": "no data"}

    combined = pd.concat(all_frames, ignore_index=True)
    if "ts_code" in combined.columns and "symbol" not in combined.columns:
        combined = combined.rename(columns={"ts_code": "symbol"})

    schema_def = get_table_schema("stock_valuation")
    for col in schema_def.schema:
        if col not in combined.columns:
            combined[col] = None
    combined = combined[[c for c in schema_def.schema if c in combined.columns]]

    manager.upsert_write("stock_valuation", combined, partition_value=target_date)
    final = manager.read("stock_valuation", where={"date": target_date})
    logger.info("  Final stock_valuation: %d rows", len(final))
    return {"date": target_date, "total": len(final)}


if __name__ == "__main__":
    symbols = load_symbols()
    manager = StoreManager(STORE_DIR, table_registry=TABLES)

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
        results.append(fix_partition(dt, symbols, manager))

    results.append(fix_valuation("2026-03-27", symbols, manager))

    logger.info("=" * 60)
    logger.info("ALL DONE. Results:")
    for r in results:
        logger.info("  %s", r)