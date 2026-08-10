"""指数 PE/PB 聚合计算。

数据来源优先级:
  1. Tushare index_dailybasic（直接估值，7 个主要指数）
  2. 成分股聚合（stock_valuation + index_components，其余指数）

用法:
  uv run python -m analysis_v2.data_download.compute_index_valuation --start 2018-01-01 --end 2026-05-25
  uv run python -m analysis_v2.data_download.compute_index_valuation --validate
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from analysis_v2.core.config import MARKET_DATA_DIR
from analysis_v2.schemas import TABLES
from analysis_v2.core.store.manager import StoreManager
from analysis_v2.data_download.config import INDEX_VALUATION_CODES

logger = logging.getLogger(__name__)

# ── helpers ──────────────────────────────────────────────────────────────


def _norm_symbol(sym: str) -> str:
    if "." in sym:
        code, suffix = sym.split(".", 1)
        return f"{code}.{suffix.upper()}"
    return sym.upper()


# ── Tushare 直接估值 ─────────────────────────────────────────────────────
#
# 2026-08-10：`fetch_tushare_valuation`（曾用 `data.tushare_adapter.
# TushareDataSource().get_index_valuation()` 直连 Tushare index_dailybasic
# 拿 7 个主要指数的估值）随 tushare_adapter.py 一并按用户指示直接删除，
# 不迁移——新栈 `data/sources/` 目前没有 index_dailybasic 的等价实现。
# 原来那 7 个指数（曾经的 TUSHARE_INDICES 常量，一并删除）现在全部走下面
# 的成分股聚合路径（`compute_aggregation`），不再有直连估值这条更准确的
# 路径，需要时再补。


# ── 聚合计算（成分股估值 → 指数估值） ──────────────────────────────────


def compute_aggregation(
    indices: list[str],
    start_date: str,
    end_date: str,
    manager: StoreManager,
) -> pd.DataFrame:
    """从 stock_valuation + index_components 聚合指数 PE/PB。

    逻辑:
      1. 使用最新的成分股列表（index_components 最新快照）
      2. 读取 stock_valuation 全量数据
      3. 对每个指数 × 交易日，计算市值加权 PE/PB

    Returns: DataFrame with columns [index_code, date, pe, pb, dividend_yield]
    """
    ic = manager.read("index_components")
    if ic is None or ic.empty:
        logger.warning("No index_components data available for aggregation")
        return pd.DataFrame()

    ic["symbol"] = ic["symbol"].apply(_norm_symbol)
    # 取每个指数的最新成分股快照
    latest_components = {}
    for idx in indices:
        sub = ic[ic["index_code"] == idx]
        if sub.empty:
            continue
        latest_date = sub["date"].max()
        comps = sub[sub["date"] == latest_date]["symbol"].unique().tolist()
        latest_components[idx] = comps

    if not latest_components:
        return pd.DataFrame()

    # 2. 读取个股估值（按日期分块读取避免 OOM）
    sv = manager.read("stock_valuation")
    if sv is None or sv.empty:
        logger.warning("No stock_valuation data available for aggregation")
        return pd.DataFrame()

    sv["symbol"] = sv["symbol"].apply(_norm_symbol)
    sv["date"] = pd.to_datetime(sv["date"])
    sv = sv[(sv["date"] >= pd.Timestamp(start_date)) & (sv["date"] <= pd.Timestamp(end_date))]
    if sv.empty:
        return pd.DataFrame()

    pe_col = "pe_ratio"
    pb_col = "pb_ratio"

    all_dfs: list[pd.DataFrame] = []

    for idx in indices:
        comps = latest_components.get(idx)
        if not comps:
            logger.info("Agg %s: no components, skip", idx)
            continue

        idx_val = sv[sv["symbol"].isin(comps)].copy()
        if idx_val.empty:
            logger.info("Agg %s: no valuation data for components", idx)
            continue

        # Use market_cap as weight (index official uses total mcap);
        # fall back to circulating_market_cap if market_cap missing
        w_col = "market_cap" if "market_cap" in idx_val.columns else "circulating_market_cap"

        results = []
        for day, grp in idx_val.groupby(idx_val["date"].dt.date):
            day_val = grp.dropna(subset=[pe_col, pb_col])
            if day_val.empty:
                continue

            # PE: harmonic mean (Total MCap / Total Earnings), exclude negative PE + P1~P99 trim
            pos = day_val[day_val[pe_col] > 0].copy()
            if not pos.empty and w_col in pos.columns:
                lo, hi = pos[pe_col].quantile(0.01), pos[pe_col].quantile(0.99)
                pos = pos[(pos[pe_col] >= lo) & (pos[pe_col] <= hi)]
            if not pos.empty and w_col in pos.columns and pos[w_col].notna().any():
                w = pos[w_col].clip(lower=0)
                w_sum = w.sum()
                if w_sum > 0 and (w / pos[pe_col]).sum() > 0:
                    pe = w_sum / (w / pos[pe_col]).sum()
                else:
                    pe = pos[pe_col].median()
            elif not pos.empty:
                pe = pos[pe_col].median()
            else:
                pe = None

            # PB: harmonic mean (Total MCap / Total Book Value), same formula as PE
            if w_col in day_val.columns and day_val[w_col].notna().any():
                w = day_val[w_col].clip(lower=0)
                w_sum = w.sum()
                if w_sum > 0 and (w / day_val[pb_col]).sum() > 0:
                    pb = w_sum / (w / day_val[pb_col]).sum()
                else:
                    pb = day_val[pb_col].median()
            else:
                pb = day_val[pb_col].median()

            if pe is None and pb is None:
                continue
            results.append({
                "index_code": idx,
                "date": pd.Timestamp(day),
                "pe": pe,
                "pb": pb,
                "dividend_yield": np.nan,
            })

        if not results:
            logger.info("Agg %s: no results [%s ~ %s]", idx, start_date, end_date)
            continue

        df_idx = pd.DataFrame(results)
        all_dfs.append(df_idx)
        n_stocks = len(comps)
        n_covered = idx_val["symbol"].nunique()
        logger.info(
            "Agg %s: %d rows, %d/%d components [%s ~ %s]",
            idx, len(df_idx), n_covered, n_stocks, start_date, end_date,
        )

    if not all_dfs:
        return pd.DataFrame()

    combined = pd.concat(all_dfs, ignore_index=True)
    combined["date"] = pd.to_datetime(combined["date"])
    return combined


# ── validate ─────────────────────────────────────────────────────────────
#
# 2026-08-10：`validate()`（曾用 `data.akshare_adapter.AKShareDataSource()`
# 重新从网络拉 AKShare 参考值，与本地计算结果交叉校验）随
# akshare_adapter.py 一并按用户指示直接删除，不迁移——新栈
# `data/sources/akshare.py` 目前只实现新浪股票行情，没有指数估值端点，
# 换成本地 View 会让交叉校验失去意义（自己跟自己比）。`--validate`
# CLI 选项一并移除，需要时再补。


# ── CLI ──────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="指数 PE/PB 聚合计算")
    parser.add_argument("--start", default="2018-01-01", help="起始日期")
    parser.add_argument("--end", default=datetime.now(timezone.utc).strftime("%Y-%m-%d"), help="截止日期")
    parser.add_argument("--date", help="单日模式（覆盖 --start/--end）")
    parser.add_argument("--indices", nargs="*", default=None, help="指定指数代码")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    return _run(start=args.date or args.start, end=args.date or args.end, indices=args.indices)


def run(start: str | None = None, end: str | None = None) -> int:
    """Programmatic entry point: compute index valuation for a date range.

    Args:
        start: Start date YYYY-MM-DD (defaults to today)
        end: End date YYYY-MM-DD (defaults to today)

    Returns: 0 on success, 1 on failure
    """
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    start = start or today
    end = end or today
    return _run(start=start, end=end, indices=None)


def _run(start: str, end: str, indices: list[str] | None) -> int:
    """Compute and write index valuation, no argparse involved."""
    indices = indices or INDEX_VALUATION_CODES
    manager = StoreManager(str(MARKET_DATA_DIR), table_registry=TABLES)

    # 2026-08-10：tushare 直连估值路径已删除（见上方模块注释），
    # 原来单独分流的那 7 个指数现在也走成分股聚合路径。
    combined: list[pd.DataFrame] = []
    if indices:
        agg_df = compute_aggregation(indices, start, end, manager)
        if not agg_df.empty:
            combined.append(agg_df)
            logger.info("Aggregation: %d rows", len(agg_df))

    if not combined:
        logger.warning("No results from any phase")
        return 1

    all_data = pd.concat(combined, ignore_index=True)
    all_data["date"] = pd.to_datetime(all_data["date"])

    for day, group in all_data.groupby(all_data["date"].dt.date):
        part_str = str(day)
        manager.upsert_write("index_valuation", group, partition_value=part_str)

    logger.info("Total written: %d rows across %d dates", len(all_data), all_data["date"].nunique())
    return 0


if __name__ == "__main__":
    sys.exit(main())
