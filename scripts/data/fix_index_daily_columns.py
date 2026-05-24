"""修复 index_daily parquet 中的列名问题

问题：2026-05-12/13 的 parquet 用了 tushare 原始列名 (ts_code, trade_date, vol)
而非标准列名 (index_code, date, volume)，导致 storage.py:get_index_daily 读取失败。

修复内容：
  1. ts_code → index_code
  2. vol → volume
  3. 删除 tushare 独有列: trade_date, pre_close, change, pct_chg
  4. 确保必选列 index_code, date, open, high, low, close, volume, amount 存在

用法: python scripts/data/fix_index_daily_columns.py
"""

import os
import glob

import pandas as pd

INDEX_DAILY_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "data_cache",
    "market_data",
    "daily",
    "index_daily",
)

REQUIRED_COLS = {"index_code", "date", "open", "high", "low", "close", "volume", "amount"}
TUSHARE_EXTRAS = {"trade_date", "pre_close", "change", "pct_chg"}


def fix_parquet(filepath: str) -> bool:
    try:
        df = pd.read_parquet(filepath)
    except Exception as e:
        print(f"  [SKIP] 读取失败: {e}")
        return False

    col_map = {}
    for col in df.columns:
        lower = col.lower().strip()
        if lower == "vol":
            col_map[col] = "volume"
        elif lower == "ts_code":
            col_map[col] = "index_code"

    renamed = False
    if col_map:
        drop_cols = {old for old, new in col_map.items() if new in df.columns and new != old}
        if drop_cols:
            df = df.drop(columns=drop_cols)
        df = df.rename(columns=col_map)
        renamed = True

    # 删除 tushare 独有列
    drop_extra = TUSHARE_EXTRAS & set(df.columns)
    if drop_extra:
        df = df.drop(columns=drop_extra)

    missing = REQUIRED_COLS - set(df.columns)
    filled_missing = False
    if missing:
        for col in missing:
            df[col] = None
        filled_missing = True

    if not renamed and not filled_missing and not drop_extra:
        return False

    df.to_parquet(filepath, index=False)
    label = os.path.basename(os.path.dirname(filepath))
    parts = []
    if col_map:
        parts.append(f"重命名 {col_map}")
    if drop_extra:
        parts.append(f"删除 {drop_extra}")
    if filled_missing:
        parts.append(f"补列 {missing}")
    print(f"  [FIX] {label}; {'; '.join(parts)}")
    return True


def main():
    print(f"扫描目录: {INDEX_DAILY_DIR}")
    pattern = os.path.join(INDEX_DAILY_DIR, "**/data.parquet")
    files = sorted(glob.glob(pattern, recursive=True))
    print(f"找到 {len(files)} 个 parquet 文件\n")

    fixed = 0
    skipped = 0
    for fpath in files:
        if fix_parquet(fpath):
            fixed += 1
        else:
            skipped += 1

    print(f"\n完成: {fixed} 个已修复, {skipped} 个无需修改")


if __name__ == "__main__":
    main()
