#!/usr/bin/env python
"""修复 stock_daily parquet 中的非标准列名。

处理场景：
1. tushare 原始列名 (ts_code, trade_date, vol, pct_chg, pre_close)
   → 标准列名 (symbol, date, volume, pct_change, prev_close)
2. union_by_name=true 导致 vol / volume 同时存在 → 合并为 volume
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from analysis_v2.core.config import MARKET_DATA_DIR

logger = logging.getLogger(__name__)

_COLUMN_FIXES: dict[str, str] = {
    "ts_code": "symbol",
    "trade_date": "date",
    "vol": "volume",
    "pct_chg": "pct_change",
    "pre_close": "prev_close",
}


def fix_file(path: Path) -> tuple[int, int]:
    """修复单个 parquet 文件，返回 (renamed, dropped) 计数。"""
    df = pd.read_parquet(path)
    cols = list(df.columns)
    renamed = 0
    dropped = 0

    # 1. 重命名非标准列
    rename_map = {}
    for old, new in _COLUMN_FIXES.items():
        if old in cols and new not in cols:
            rename_map[old] = new
            renamed += 1
    if rename_map:
        df = df.rename(columns=rename_map)

    # 2. 合并 vol+volume 共存的情况（union_by_name 副作用）
    cols_after = list(df.columns)
    if "vol" in cols_after and "volume" in cols_after:
        df["volume"] = df["volume"].fillna(df["vol"])
        df = df.drop(columns=["vol"])
        dropped += 1

    if renamed > 0 or dropped > 0:
        df.to_parquet(path, index=False)

    return renamed, dropped


def main() -> None:
    root = Path(MARKET_DATA_DIR) / "stock_daily"
    if not root.exists():
        print(f"目录不存在: {root}")
        return

    parquet_files = sorted(root.rglob("data.parquet"))
    print(f"扫描 {len(parquet_files)} 个文件 ...")

    fixed = 0
    total_renamed = 0
    total_dropped = 0

    for fp in parquet_files:
        try:
            r, d = fix_file(fp)
            if r > 0 or d > 0:
                fixed += 1
                total_renamed += r
                total_dropped += d
                print(f"  修复: {fp.relative_to(root.parent)}  (重命名 {r}, 去重 {d})")
        except Exception as e:
            logger.warning("跳过 %s: %s", fp, e)

    print(f"\n完成: {fixed}/{len(parquet_files)} 个文件已修复, "
          f"共重命名 {total_renamed} 列, 去重 {total_dropped} 列")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    main()
