"""仅修复 factors_talib 的 T3/TRIX 大周期列 (50/60/120).

compute_talib_factors 全量算一次要 5+ 分钟 (5500 syms × 80+ factors).
此脚本只跑 T3_50/60/120 + TRIX_120 四个 broken 列, 直接读行情 numpy array
按 symbol 调 TA-Lib, 然后 merge 进已有 factors_talib.parquet.
"""

from __future__ import annotations

import argparse
import logging
import pathlib
import sys
import time

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("fix_t3_trix")

LOOKBACK_DAYS = 1500  # 覆盖 T3_120 全 warmup (~720 trading days)


def _load_panel(con, target_date: str):
    """读取 target_date 之前 lookback_days 内的 adjust=none 行情."""
    target = pd.Timestamp(target_date)
    cur = target - pd.Timedelta(days=LOOKBACK_DAYS)
    sql = f"""
        SELECT symbol, date, open, high, low, close, volume
        FROM read_parquet(
            'data_cache/market_data/daily/stock_daily/date=*/data.parquet',
            hive_partitioning=true, union_by_name=true
        )
        WHERE adjust = 'none'
          AND date >= DATE '{cur.strftime("%Y-%m-%d")}'
          AND date <= DATE '{target.strftime("%Y-%m-%d")}'
    """
    df = con.execute(sql).df()
    df["date"] = df["date"].astype(str)
    return df.sort_values(["symbol", "date"]).reset_index(drop=True)


def _compute_talib_only(df: pd.DataFrame) -> pd.DataFrame:
    """只算 T3_50/60/120 + TRIX_120 四个列."""
    import talib

    close = df["close"].values
    syms = df["symbol"].values
    dates = df["date"].values

    sym_unique, sym_idx = np.unique(syms, return_inverse=True)
    sym_codes = pd.Categorical(syms).codes
    ng = len(sym_unique)
    print(f"  total rows={len(df)}, syms={ng}")

    out = {
        "talib_t3_50": np.full(len(df), np.nan),
        "talib_t3_60": np.full(len(df), np.nan),
        "talib_t3_120": np.full(len(df), np.nan),
        "talib_trix_120": np.full(len(df), np.nan),
    }

    t0 = time.time()
    for g in range(ng):
        mask = sym_idx == g
        g_close = close[mask]
        if len(g_close) < 121:
            continue
        out["talib_t3_50"][mask] = talib.T3(g_close, timeperiod=50, vfactor=0.7)
        out["talib_t3_60"][mask] = talib.T3(g_close, timeperiod=60, vfactor=0.7)
        out["talib_t3_120"][mask] = talib.T3(g_close, timeperiod=120, vfactor=0.7)
        out["talib_trix_120"][mask] = talib.TRIX(g_close, timeperiod=120)
        if (g + 1) % 1000 == 0:
            print(f"    processed {g + 1}/{ng} syms, {time.time() - t0:.1f}s")
    print(f"  TA-Lib compute: {time.time() - t0:.1f}s")

    result = pd.DataFrame({"symbol": syms, "date": dates})
    for col, arr in out.items():
        result[col] = arr

    # only keep target_date rows for output
    target_date = df["date"].max()
    return result[result["date"] == target_date].reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", required=True)
    parser.add_argument("--factors-path", default=None)
    args = parser.parse_args()

    target_date = args.date
    factors_path = pathlib.Path(
        args.factors_path
        or f"data_cache/factors/{target_date[:4]}/{target_date}/factors_talib.parquet"
    )
    if not factors_path.exists():
        log.error("missing %s - cannot patch", factors_path)
        raise SystemExit(1)

    con = duckdb.connect()
    t0 = time.time()
    panel = _load_panel(con, target_date)
    log.info("load panel: %d rows, %.1fs", len(panel), time.time() - t0)

    t0 = time.time()
    new_t3_trix = _compute_talib_only(panel)
    log.info("compute T3/TRIX: %d rows, %.1fs", len(new_t3_trix), time.time() - t0)

    for col in ["talib_t3_50", "talib_t3_60", "talib_t3_120", "talib_trix_120"]:
        n = new_t3_trix[col].notna().sum()
        print(
            f"  {col}: valid={n}/{len(new_t3_trix)} ({n * 100 / len(new_t3_trix):.1f}%)"
        )

    existing = pd.read_parquet(factors_path)
    log.info("existing factors_talib: shape=%s", existing.shape)

    # drop broken cols if present, then merge new
    for col in ["talib_t3_50", "talib_t3_60", "talib_t3_120", "talib_trix_120"]:
        if col in existing.columns:
            existing = existing.drop(columns=[col])

    # ensure types compatible
    for c in ("symbol", "date"):
        existing[c] = existing[c].astype(str)
        new_t3_trix[c] = new_t3_trix[c].astype(str)

    merged = existing.merge(new_t3_trix, on=["symbol", "date"], how="left")
    log.info("merged: shape=%s", merged.shape)
    for col in ["talib_t3_50", "talib_t3_60", "talib_t3_120", "talib_trix_120"]:
        n = merged[col].isna().sum() if col in merged.columns else "missing"
        log.info("  %s NaN=%s", col, n)

    merged.to_parquet(factors_path, index=False)
    log.info("wrote %s (%.1f KB)", factors_path, factors_path.stat().st_size / 1024)


if __name__ == "__main__":
    main()
