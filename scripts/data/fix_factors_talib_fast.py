"""Fast-path 修复 factors_talib: 直接使用 panel_utils.compute_talib_factors
走 vectorized groupby 路径,补足 T3/TRIX 大周期 (50/60/120) 的 lookback.

原 fix_factors_talib_fast.py 用 260 天 lookback, 不足以覆盖 T3(120) 的
6*120 EMA chain warmup (~720 trading days). T3_50/60/120/TRIX_120 全部
100% NaN. 此版本用 DuckDB 一次性读 1500 天 + 单次 groupby 计算.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import duckdb
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from analysis_v2.factor_batch.panel_utils import compute_talib_factors

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("fix_talib")


def load_panel_via_duckdb(
    start_date: str, end_date: str, lookback_days: int
) -> pd.DataFrame:
    """用 DuckDB 一次性读取 lookback 区间内所有 adjust=none 的行情.

    比原版的逐日 pd.read_parquet 快 30x+.
    """
    target_start = pd.Timestamp(start_date)
    cur = target_start - pd.Timedelta(days=lookback_days)
    end = pd.Timestamp(end_date)
    sql = f"""
        SELECT symbol, date, open, high, low, close, volume
        FROM read_parquet(
            'data_cache/market_data/daily/stock_daily/date=*/data.parquet',
            hive_partitioning=true, union_by_name=true
        )
        WHERE adjust = 'none'
          AND date >= DATE '{cur.strftime("%Y-%m-%d")}'
          AND date <= DATE '{end.strftime("%Y-%m-%d")}'
    """
    con = duckdb.connect()
    df = con.execute(sql).df()
    con.close()
    df["date"] = df["date"].astype(str)
    return df.sort_values(["symbol", "date"]).reset_index(drop=True)


def compute_talib_per_date(
    panel: pd.DataFrame, start_date: str, end_date: str
) -> dict[str, pd.DataFrame]:
    if panel.empty:
        return {}
    result = compute_talib_factors(panel)
    if result.empty:
        return {}
    grouped: dict[str, pd.DataFrame] = {}
    for dt, sub in result.groupby("date"):
        if start_date <= str(dt) <= end_date:
            grouped[str(dt)] = sub.reset_index(drop=True)
    return grouped


def merge_with_existing(new_df: pd.DataFrame, existing_path: Path) -> pd.DataFrame:
    """合并新结果与已存在文件 (按 symbol 去重, new 优先)."""
    if not existing_path.exists():
        return new_df
    existing = pd.read_parquet(existing_path)
    merged = pd.concat([existing, new_df], ignore_index=True)
    merged = merged.drop_duplicates(subset=["symbol"], keep="last")
    return merged.reset_index(drop=True)


def write_talib(target_date: str, df: pd.DataFrame, factors_dir: Path) -> None:
    out_dir = factors_dir / target_date[:4] / target_date
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "factors_talib.parquet"
    final = merge_with_existing(df, out_path)
    final.to_parquet(out_path, index=False)
    log.info(
        "[OK] %s: wrote %d rows (%d cols)",
        target_date,
        len(final),
        len(final.columns),
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-date", required=True)
    parser.add_argument("--end-date", required=True)
    parser.add_argument(
        "--lookback-days",
        type=int,
        default=1500,
        help="滚动指标历史预热窗口 (默认 1500, 覆盖 T3_120)",
    )
    parser.add_argument(
        "--factors-dir",
        default=str(PROJECT_ROOT / "data_cache" / "factors"),
    )
    args = parser.parse_args()

    factors_dir = Path(args.factors_dir)
    log.info(
        "Loading panel via DuckDB: %s -> %s (lookback=%d)",
        args.start_date,
        args.end_date,
        args.lookback_days,
    )
    panel = load_panel_via_duckdb(args.start_date, args.end_date, args.lookback_days)
    log.info(
        "Panel rows: %d, syms: %d, dates: %d",
        len(panel),
        panel.symbol.nunique(),
        panel.date.nunique(),
    )

    log.info("Running compute_talib_factors on full panel ...")
    by_date = compute_talib_per_date(panel, args.start_date, args.end_date)
    log.info("Got %d dates", len(by_date))

    for dt, sub in sorted(by_date.items()):
        write_talib(dt, sub, factors_dir)

    return 0


if __name__ == "__main__":
    sys.exit(main())
