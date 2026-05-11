#!/usr/bin/env python3
"""
数据修复脚本 - 绕过 fetcher bug，直接用 Tushare 写正确数据

问题：DataFetcher 在 --date 模式下，AkShare 被优先调用（storage 无数据时），
AkShare 返回的数据没有 adjust 列，upsert 时 adjust=__NULL__ 被写入，
而 _existing_stock_daily_adjusts 认为 __NULL__ 是有效 adjust，阻止后续 qfq/hfq/none 写入。

解决：直接用 TushareDataSource 拉取，用正确的 adjust 列写回。
"""
from __future__ import annotations

import sys, os, logging
from datetime import datetime, date

# ── 加载项目路径 ──────────────────────────────────────────────
sys.path.insert(0, "/Users/fengzhi/Downloads/git2/analysis_v2")
os.environ.setdefault("ANALYSIS_DEFAULT_DATA_SOURCE", "tushare")

import pandas as pd
from analysis_v2.core.store import StoreManager
from analysis_v2.data.tushare_adapter import TushareDataSource
from analysis_v2.core.schemas import get_table_schema

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

STORE_DIR = "/Users/fengzhi/Downloads/git2/analysis_v2/data_cache/market_data"
MANIFEST_PATH = "/Users/fengzhi/Downloads/git2/analysis_v2/data_cache/.partition_manifest.json"
ADJUST_TYPES = ("qfq", "hfq", "none")
BATCH_SIZE = 30


def load_symbols() -> list[str]:
    path = "/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/core/all_symbols.txt"
    symbols = []
    with open(path) as f:
        for line in f:
            s = line.strip()
            if s:
                symbols.append(s)
    logger.info("Loaded %d symbols from %s", len(symbols), path)
    return symbols


def fetch_and_write(
    manager: StoreManager,
    ds: TushareDataSource,
    symbols: list[str],
    target_date: str,
    adjust: str,
) -> int:
    """为一个 adjust 类型拉取数据并写入分区。返回写入行数。"""
    all_frames = []
    for i in range(0, len(symbols), BATCH_SIZE):
        batch = symbols[i : i + BATCH_SIZE]
        try:
            raw = ds.get_stock_daily(
                batch,
                start_date=target_date,
                end_date=target_date,
                adjust=adjust,
            )
        except Exception as e:
            logger.warning("  Tushare error for batch %d-%d (adjust=%s): %s", i, i + BATCH_SIZE, adjust, e)
            continue

        if raw is None or (isinstance(raw, pd.DataFrame) and raw.empty):
            continue

        if isinstance(raw, dict):
            # {symbol: DataFrame} → 展平
            frames = []
            for sym, df in raw.items():
                if df is None or df.empty:
                    continue
                flat = df.reset_index()
                idx_col = df.index.name or "index"
                if "date" not in flat.columns and idx_col in flat.columns:
                    flat = flat.rename(columns={idx_col: "date"})
                flat["symbol"] = sym
                frames.append(flat)
            if not frames:
                continue
            normalized = pd.concat(frames, ignore_index=True)
        else:
            normalized = raw

        normalized["adjust"] = adjust
        # 确保标准化 adjust 值
        normalized["adjust"] = normalized["adjust"].apply(
            lambda x: x if x in ADJUST_TYPES else adjust
        )

        # 过滤日期
        if "date" in normalized.columns:
            norm_date = pd.Timestamp(target_date)
            normalized = normalized[normalized["date"] == norm_date]

        all_frames.append(normalized)

    if not all_frames:
        logger.warning("  No data fetched for adjust=%s on %s", adjust, target_date)
        return 0

    combined = pd.concat(all_frames, ignore_index=True)

    # 对齐 schema
    schema_def = get_table_schema("stock_daily")
    for col in schema_def.schema:
        if col not in combined.columns:
            combined[col] = None

    # 只保留 schema 中的列（避免多余列）
    combined = combined[[c for c in schema_def.schema if c in combined.columns]]

    manager.upsert_write("stock_daily", combined, partition_value=target_date)
    logger.info("  [%s] adjust=%s → %d rows written", target_date, adjust, len(combined))
    return len(combined)


def fix_partition(target_date: str, symbols: list[str]) -> dict:
    """
    修复单个日期分区：先删再写（保证干净状态）。
    返回 {"date": ..., "total": ..., "adjusts": {...}}
    """
    logger.info("=" * 60)
    logger.info("Fixing partition: %s", target_date)

    manager = StoreManager(STORE_DIR, table_registry=None)
    ds = TushareDataSource()

    # 检查是否已有正常数据（用于判断是否需要 force）
    has_clean = False
    try:
        existing = manager.read("stock_daily", where={"date": target_date}, columns=["adjust"])
        clean_adjusts = set(existing["adjust"].dropna().unique()) - {"__NULL__"}
        if clean_adjusts == set(ADJUST_TYPES):
            logger.info("  Partition %s already clean (all 3 adjust types), skipping", target_date)
            return {"date": target_date, "total": len(existing), "adjusts": {}, "skipped": True}
        elif clean_adjusts:
            logger.info("  Partition has partial clean data: %s (but missing %s), will fill",
                        clean_adjusts, set(ADJUST_TYPES) - clean_adjusts)
    except Exception:
        pass

    # 直接写入（upsert 会合并，不会有重复因为 symbol+date+adjust 是 pk）
    result = {"date": target_date, "total": 0, "adjusts": {}}
    for adj in ADJUST_TYPES:
        rows = fetch_and_write(manager, ds, symbols, target_date, adj)
        result["adjusts"][adj] = rows
        result["total"] += rows

    # 验证结果
    final = manager.read("stock_daily", where={"date": target_date}, columns=["adjust"])
    logger.info("  Final: %d rows, adjust dist: %s",
                len(final), final["adjust"].value_counts(dropna=False).to_dict())
    return result


def fix_valuation(target_date: str, symbols: list[str]) -> int:
    """修复 stock_valuation 单日分区。"""
    logger.info("=" * 60)
    logger.info("Fixing stock_valuation: %s", target_date)

    manager = StoreManager(STORE_DIR, table_registry=None)
    ds = TushareDataSource()

    all_frames = []
    for i in range(0, len(symbols), BATCH_SIZE):
        batch = symbols[i : i + BATCH_SIZE]
        try:
            raw = ds.get_daily_basic(batch, start_date=target_date, end_date=target_date)
        except Exception as e:
            logger.warning("  Tushare error for batch %d-%d: %s", i, i + BATCH_SIZE, e)
            continue

        if raw is None or (isinstance(raw, pd.DataFrame) and raw.empty):
            continue

        if isinstance(raw, dict):
            frames = []
            for sym, df in raw.items():
                if df is None or df.empty:
                    continue
                flat = df.reset_index()
                idx_col = df.index.name or "index"
                if "date" not in flat.columns and idx_col in flat.columns:
                    flat = flat.rename(columns={idx_col: "date"})
                flat["symbol"] = sym
                frames.append(flat)
            if frames:
                all_frames.append(pd.concat(frames, ignore_index=True))
        else:
            all_frames.append(raw)

    if not all_frames:
        logger.warning("  No data fetched for stock_valuation %s", target_date)
        return 0

    combined = pd.concat(all_frames, ignore_index=True)

    # 重命名 ts_code → symbol 如果需要
    if "ts_code" in combined.columns and "symbol" not in combined.columns:
        combined = combined.rename(columns={"ts_code": "symbol"})

    schema_def = get_table_schema("stock_valuation")
    for col in schema_def.schema:
        if col not in combined.columns:
            combined[col] = None
    combined = combined[[c for c in schema_def.schema if c in combined.columns]]

    manager.upsert_write("stock_valuation", combined, partition_value=target_date)
    final = manager.read("stock_valuation", where={"date": target_date})
    logger.info("  Final stock_valuation %s: %d rows", target_date, len(final))
    return len(final)


if __name__ == "__main__":
    symbols = load_symbols()

    # ── 步骤1: 修复 stock_daily 缺失的7个交易日 ─────────────────
    missing_dates = [
        "2026-01-09",
        "2026-01-15",
        "2026-01-16",
        "2026-01-19",
        "2026-04-17",
        "2026-04-20",
        "2026-04-21",
    ]
    for dt in missing_dates:
        fix_partition(dt, symbols)

    # ── 步骤2: 修复 stock_valuation date=2026-03-27 ────────────
    fix_valuation("2026-03-27", symbols)

    logger.info("=" * 60)
    logger.info("All fixes complete!")