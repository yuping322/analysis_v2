"""补齐 adj_factor 缺失的 2 个 partition (2026-07-20 / 2026-07-21).

背景：
  adj_factor 通过 _auto_handler 通用路径写入，没有专属 register_handler。
  daily sync 跑过但这两个天的 partition 没生成（可能 sync 跳过）。
  通过 tushare API 直接拉所有股票的 adj_factor，按日 partition 写入。

策略：
  对每个缺失日，把市场上所有~5200 只股票按 ts_code 全部拉一遍
  tushare adj_factor 限制单次 5000 行，按日 trade_date 拉是
  一次性 5000-6000 行刚好够。

用法：
  uv run python3 scripts/data/backfill_adj_factor_missing.py
"""

from __future__ import annotations

import logging
import os
import sys
import time
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("backfill_adj_factor")

TARGET_DATES = ["2026-07-20", "2026-07-21"]
TABLE_DIR = Path("data_cache/market_data/daily/adj_factor")


def get_tushare_pro():
    """初始化 tushare pro 接口。"""
    env = Path(".env")
    if env.exists():
        for line in env.read_text().split("\n"):
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ[k] = v.strip('"').strip("'")
    import tushare as ts

    token = os.environ.get("TUSHARE_TOKEN") or os.environ.get("ANALYSIS_TUSHARE_TOKEN")
    if not token:
        msg = "TUSHARE_TOKEN / ANALYSIS_TUSHARE_TOKEN not set"
        raise RuntimeError(msg)
    return ts.pro_api(token)


def fetch_one_date(pro, date: str) -> pd.DataFrame:
    """拉一天的 adj_factor (全市场)，tushare 5000 行限制可能要分批。"""
    date_int = date.replace("-", "")
    dfs = []
    # 用 trade_date 拉全市场，单次 5800 行左右（5000 行限制可能切）
    offset = 0
    limit = 5000
    while True:
        df = pro.adj_factor(trade_date=date_int, offset=offset, limit=limit)
        if df is None or df.empty:
            break
        dfs.append(df)
        if len(df) < limit:
            break
        offset += limit
    if not dfs:
        return pd.DataFrame()
    raw = pd.concat(dfs, ignore_index=True)
    logger.info(f"  {date}: fetched {len(raw)} rows")
    # normalize
    df = raw.rename(columns={"trade_date": "date"})
    df["date"] = pd.to_datetime(df["date"])
    # schema expected cols: ts_code, adj_factor, date, _source
    if "adj_factor" in df.columns and "ts_code" in df.columns:
        # normalize symbol to uppercase format
        df["symbol"] = df["ts_code"].str.upper()
        df = df.drop(columns=["ts_code"], errors="ignore")
        df["_source"] = "tushare"
    return df


def write_partition(df: pd.DataFrame, date: str) -> None:
    """按 schema 写到 data_cache/market_data/daily/adj_factor/date=YYYY-MM-DD/data.parquet.

    使用显式 Arrow schema以保证物理类型与历史 3276 partition 一致:
      symbol: string (not large_string)
      date: date32[day] (not timestamp[us])
      adj_factor: double
      _source: string
    """
    out_dir = TABLE_DIR / f"date={date}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_fp = out_dir / "data.parquet"

    # Reorder cols to schema: symbol, date, adj_factor, _source
    keep = [c for c in ["symbol", "date", "adj_factor", "_source"] if c in df.columns]
    df = df[keep]

    # Ensure date is date32 (not timestamp)
    df["date"] = pd.to_datetime(df["date"]).dt.date

    schema = pa.schema(
        [
            pa.field("symbol", pa.string()),
            pa.field("date", pa.date32()),
            pa.field("adj_factor", pa.float64()),
            pa.field("_source", pa.string()),
        ]
    )
    table = pa.Table.from_pandas(df, preserve_index=False, schema=schema)
    tmp_fp = out_fp.with_suffix(".tmp")
    pq.write_table(table, tmp_fp, compression="snappy")
    tmp_fp.replace(out_fp)
    logger.info(f"  wrote {out_fp}: {len(df)} rows")


def main() -> int:
    pro = get_tushare_pro()
    t0 = time.time()
    for date in TARGET_DATES:
        existing = TABLE_DIR / f"date={date}" / "data.parquet"
        if existing.exists():
            try:
                rows = pq.ParquetFile(existing).read().num_rows
                if rows > 1000:
                    logger.info(f"{date}: already exists ({rows} rows), skipping")
                    continue
            except Exception:
                pass
        logger.info(f"fetching adj_factor for {date}...")
        try:
            df = fetch_one_date(pro, date)
            if df.empty:
                logger.warning(f"  {date}: no data returned")
                continue
            write_partition(df, date)
        except Exception as e:
            logger.error(f"  {date}: {e}", exc_info=True)
    print(f"\nDONE in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
