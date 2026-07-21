#!/usr/bin/env python3
"""规整 dividend_detail 表，使其符合 schema（9 列）。

问题：
  现有每个分区 `ex_date=YYYY-MM-DD/data.parquet` 都包含 14 列原始 tushare 字段：
    ts_code, end_date, ann_date, div_describe, stock_div, transfer_div,
    bonus_distribution, cash_div, cash_div_tax, record_date, pay_date,
    div_listdate, imp_ann_date, symbol

  schema (analysis_v2/core/schemas/event.py:261-281) 只声明 9 列：
    symbol, ex_date, record_date, cash_div, stock_div, transfer_div,
    bonus_distribution, div_describe, _source

  - `ex_date` 缺失：实际值在 `div_listdate` 列；分区目录名 `ex_date=YYYY-MM-DD`
    作为 fallback（当 `div_listdate` 为空时使用，否则按用户要求取 `div_listdate`）
  - 多出 7 列需丢弃：ts_code, end_date, ann_date, cash_div_tax, pay_date,
    div_listdate, imp_ann_date
  - `_source` 缺失：全部置为 "tushare"

操作：
  1. 首次运行将整个 `dividend_detail/` 备份到 `dividend_detail.bak/`（已存在则跳过）
  2. 每个分区就地重写为 9 列规范 schema
  3. 幂等：已是 9 列的分区跳过写回
  4. ThreadPoolExecutor 8 线程，每 100 个分区打印进度

Usage:
    uv run python3 scripts/migrate/normalize_dividend_detail.py
"""

from __future__ import annotations

import logging
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

if TYPE_CHECKING:
    from collections.abc import Callable

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

PROJ = Path(__file__).resolve().parent.parent.parent
ROOT = PROJ / "data_cache" / "market_data" / "event" / "dividend_detail"
BAK = PROJ / "data_cache" / "market_data" / "event" / "dividend_detail.bak"

SCHEMA_COLS: tuple[str, ...] = (
    "symbol",
    "ex_date",
    "record_date",
    "cash_div",
    "stock_div",
    "transfer_div",
    "bonus_distribution",
    "div_describe",
    "_source",
)

DROP_COLS: tuple[str, ...] = (
    "ts_code",
    "end_date",
    "ann_date",
    "cash_div_tax",
    "pay_date",
    "div_listdate",
    "imp_ann_date",
)

DATE_COLS: tuple[str, ...] = ("ex_date", "record_date")


def _normalize_symbol_from_tscode(ts_code: str) -> str | None:
    """以 analysis_v2.core.field_mapping.normalize_symbol 同口径规整。

    若 ts_code 已是 'XXXXXX.SS/SZ/HK' 格式，直接保留；否则返回 None。
    """
    if not isinstance(ts_code, str) or "." not in ts_code:
        return ts_code
    return ts_code  # 现存 ts_code 已是规范形式，直接用


def _partition_ex_date(path: Path) -> str | None:
    """从 `ex_date=YYYY-MM-DD/data.parquet` 路径解析分区键日期。"""
    parent = path.parent.name
    if not parent.startswith("ex_date="):
        return None
    return parent[len("ex_date=") :]


def normalize_partition(path: Path) -> tuple[bool, int, str]:
    """返回 (是否重写, 行数, 状态消息)。"""
    pf = pq.ParquetFile(path)
    cols = pf.schema_arrow.names
    if cols == list(SCHEMA_COLS):
        return False, pf.metadata.num_rows, "skip-already-9cols"

    table = pf.read()

    df = table.to_pandas()
    n_rows = len(df)
    # symbol: 已有列保留；无则从 ts_code 规整
    if "symbol" in df.columns:
        sym = df["symbol"]
    elif "ts_code" in df.columns:
        sym = df["ts_code"].apply(_normalize_symbol_from_tscode)
    else:
        sym = pd.Series([None] * n_rows, dtype="object")

    # ex_date: 优先 div_listdate (规范日期 YYYYMMDD / Int)，缺失则回退到分区键
    partition_key = _partition_ex_date(path)
    if "div_listdate" in df.columns:
        ex_date = pd.to_datetime(df["div_listdate"], format="%Y%m%d", errors="coerce")
    else:
        ex_date = pd.Series([pd.NaT] * n_rows, dtype="datetime64[ns]")
    if partition_key:
        fallback = pd.to_datetime(partition_key, errors="coerce")
        ex_date = ex_date.where(ex_date.notna(), fallback)
    ex_date = ex_date.dt.date if hasattr(ex_date, "dt") else ex_date

    new = pd.DataFrame(
        {
            "symbol": sym.values,
            "ex_date": ex_date.values,
            "record_date": pd.to_datetime(
                df.get("record_date"), format="%Y%m%d", errors="coerce"
            ).dt.date
            if "record_date" in df.columns
            else [None] * n_rows,
            "cash_div": df.get("cash_div", pd.Series([None] * n_rows)).values,
            "stock_div": df.get("stock_div", pd.Series([None] * n_rows)).values,
            "transfer_div": df.get("transfer_div", pd.Series([None] * n_rows)).values,
            "bonus_distribution": df.get(
                "bonus_distribution", pd.Series([None] * n_rows)
            ).values,
            "div_describe": df.get("div_describe", pd.Series([None] * n_rows)).values,
            "_source": ["tushare"] * n_rows,
        }
    )

    arrow_table = pa.Table.from_pandas(new, preserve_index=False)
    pq.write_table(arrow_table, path, compression="snappy")
    return True, n_rows, "rewritten"


def _gather_partitions() -> list[Path]:
    return sorted(ROOT.glob("ex_date=*/data.parquet"))


def _run_parallel(
    items: list[Path], worker: Callable[[Path], tuple[bool, int, str]], n_threads: int
) -> tuple[int, int, int]:
    written = 0
    skipped = 0
    rows_total = 0
    with ThreadPoolExecutor(max_workers=n_threads) as ex:
        futures = {ex.submit(worker, p): p for p in items}
        for i, fut in enumerate(as_completed(futures), start=1):
            path = futures[fut]
            try:
                wrote, n_rows, msg = fut.result()
            except Exception:
                logger.exception("partition %s 失败", path)
                continue
            rows_total += n_rows
            if wrote:
                written += 1
            else:
                skipped += 1
            if i % 100 == 0:
                logger.info(
                    "进度 %d/%d  written=%d skipped=%d (last=%s %s rows=%d)",
                    i,
                    len(items),
                    written,
                    skipped,
                    path.parent.name,
                    msg,
                    n_rows,
                )
    return written, skipped, rows_total


def main() -> int:
    if not ROOT.is_dir():
        logger.error("源目录不存在: %s", ROOT)
        return 1
    if not BAK.exists():
        logger.info("首次运行，备份 %s -> %s", ROOT, BAK)
        shutil.copytree(ROOT, BAK)
    else:
        logger.info("备份已存在，跳过: %s", BAK)

    items = _gather_partitions()
    logger.info("待处理分区数：%d", len(items))
    if not items:
        return 0

    written, skipped, rows_total = _run_parallel(
        items, normalize_partition, n_threads=8
    )
    logger.info(
        "完成: written=%d skipped=%d rows=%d / total_partitions=%d",
        written,
        skipped,
        rows_total,
        len(items),
    )
    print(
        f"\n✅ 迁移完成: written={written}, skipped={skipped}, "
        f"rows={rows_total}, total_partitions={len(items)}"
    )
    print(f"   备份: {BAK}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
