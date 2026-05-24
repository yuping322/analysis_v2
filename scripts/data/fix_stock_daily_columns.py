"""修复 stock_daily parquet 中的列名问题

问题：某些日期的 parquet 用了 tushare 原始列名 (vol, ts_code, trade_date)
而非标准列名 (volume, symbol, date)，导致 factor-batch 的 DuckDB 查询读不到 volume。

修复内容：
  1. vol → volume
  2. ts_code → symbol
  3. trade_date → date
  4. 确保必选列 date, symbol, open, high, low, close, volume, amount 存在

用法: python scripts/data/fix_stock_daily_columns.py
"""

import os
import glob

import pandas as pd

STOCK_DAILY_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "data_cache",
    "market_data",
    "daily",
    "stock_daily",
)

REQUIRED_COLS = {"date", "symbol", "open", "high", "low", "close", "volume", "amount"}


def _fix_date_col(df: pd.DataFrame) -> bool:
    """规范化 date 列：将 datetime/Timestamp 转为字符串 YYYY-MM-DD"""
    if "date" not in df.columns:
        return False
    if len(df) == 0:
        return False
    sample = df["date"].iloc[0]
    # Timestamp / datetime 类型 → 转为字符串
    if hasattr(sample, "strftime"):
        df["date"] = df["date"].apply(
            lambda x: x.strftime("%Y-%m-%d") if hasattr(x, "strftime") else str(x)
        )
        return True
    # 字符串类型带时间后缀
    if isinstance(sample, str) and "00:00:00" in sample:
        df["date"] = df["date"].str.replace(r"\s+00:00:00.*$", "", regex=True)
        return True
    return False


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
            col_map[col] = "symbol"
        elif lower == "trade_date":
            col_map[col] = "date"

    renamed = False
    if col_map:
        drop_cols = {old for old, new in col_map.items() if new in df.columns and new != old}
        if drop_cols:
            df = df.drop(columns=drop_cols)
        df = df.rename(columns=col_map)
        renamed = True

    missing = REQUIRED_COLS - set(df.columns)
    date_fixed = _fix_date_col(df)
    filled_missing = False
    if missing:
        for col in missing:
            df[col] = None
        filled_missing = True

    if not renamed and not filled_missing and not date_fixed:
        return False  # 无需修改

    df.to_parquet(filepath, index=False)

    label = os.path.basename(os.path.dirname(filepath))
    parts = []
    if col_map:
        parts.append(f"重命名 {col_map}")
    if filled_missing:
        parts.append(f"补列 {missing}")
    if date_fixed:
        parts.append("修复 date 格式")
    print(f"  [FIX] {label}: {'; '.join(parts)}")
    return True


def main():
    print(f"扫描目录: {STOCK_DAILY_DIR}")
    pattern = os.path.join(STOCK_DAILY_DIR, "**/data.parquet")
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
