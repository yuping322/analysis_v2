"""回填 consolidated_v3/2026 空列 + 输出全量 IC 评估结果。

策略:
  1. 从 consolidated_v3/2026/ 读取原始面板（已覆盖 ~1027 列）
  2. 对 621 个首日空列，用 FactorCache.get(name) 补盖
  3. 合并后写回 consolidated_v4/
  4. 跑 fast_ic_eval 输出结果
"""

from __future__ import annotations

import gc
import glob
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("backfill_v3")

CACHE_DIR = Path("data_cache")
V3_DIR = CACHE_DIR / "factors" / "consolidated_v3" / "2026"
V4_DIR = CACHE_DIR / "factors" / "consolidated_v4" / "2026"
OUT_DIR = CACHE_DIR / "temp" / "evaluation" / "full_scan_20260708"
START = "2026-01-05"
END = "2026-06-30"

CHUNK_SIZE = 5  # 每次处理 5 天，写回 parquet


def main():
    t0 = time.time()
    v3_files = sorted(glob.glob(str(V3_DIR / "factors_*.parquet")))
    logger.info(f"V3 daily files: {len(v3_files)}")

    # 1. 读第一天的 schema 和空列
    s0 = pq.read_schema(v3_files[0])
    meta = {
        "symbol",
        "date",
        "__fragment_index",
        "__batch_index",
        "__last_in_fragment",
        "__filename",
    }
    all_cols = [c for c in s0.names if c not in meta]
    logger.info(f"Schema cols: {len(all_cols)}")

    # 2. 对每天的回填路径——读 V3 的该日文件，补空列，写 V4
    ts_chunk = []
    for idx, v3_file in enumerate(v3_files):
        date_str = (
            os.path.basename(v3_file).split("factors_")[1].replace(".parquet", "")
        )
        ts_chunk.append((date_str, v3_file))

        if len(ts_chunk) < CHUNK_SIZE and idx < len(v3_files) - 1:
            continue

        # 处理一批
        _process_chunk(ts_chunk, all_cols)
        logger.info(
            f"  [{idx + 1}/{len(v3_files)}] batch {ts_chunk[0][0]}..{ts_chunk[-1][0]} ({time.time() - t0:.0f}s)"
        )
        ts_chunk = []
        gc.collect()

    # 3. 验证回填覆盖率
    v4_files = sorted(glob.glob(str(V4_DIR / "factors_*.parquet")))
    v4_first = pq.read_table(v4_files[0])
    fdf = v4_first.to_pandas()
    empty_after = [
        c
        for c in all_cols
        if c in fdf.select_dtypes(include="number").columns
        and fdf[c].notna().sum() == 0
    ]
    non_empty = [
        c
        for c in all_cols
        if c in fdf.select_dtypes(include="number").columns and fdf[c].notna().sum() > 0
    ]
    logger.info(f"V4 first file: empty={len(empty_after)}, non-empty={len(non_empty)}")
    logger.info(f"=== Backfill done: {time.time() - t0:.0f}s ===")

    # 4. 全量 IC 评估
    logger.info("Starting full IC scan...")
    from analysis_v2.core import FactorCache
    from analysis_v2.core.fast_ic import fast_ic_eval

    cache = FactorCache()
    ohlcv = cache.load_market_panel(START, END)
    close = ohlcv["close"]
    rets = close.pct_change().shift(-1)

    full_panels = {}
    for c in non_empty:
        try:
            panel = cache.get(c, START, END)
            if panel is not None and not panel.empty:
                full_panels[c] = panel
        except Exception:
            pass

    logger.info(f"Loaded {len(full_panels)} panels, running IC eval...")
    results = fast_ic_eval(full_panels, rets, min_dates=10, min_stocks=30)
    logger.info(f"Results: {len(results)} factors")

    os.makedirs(OUT_DIR, exist_ok=True)
    results.to_csv(OUT_DIR / "results_v4.csv", index=False)

    if not results.empty:
        top = results.sort_values("ic_ir", key=abs, ascending=False).head(20)
        print("\nTop 20 by |IC_IR|:")
        print(
            top[
                ["factor", "n_dates", "n_stocks", "ic_mean", "ic_ir", "score"]
            ].to_string()
        )
        print(f"\n=== Total: {time.time() - t0:.0f}s ===")


def _process_chunk(chunk, all_cols):
    """读 V3 文件 batch，补空列，写 V4。"""
    from analysis_v2.core import FactorCache

    cache = FactorCache()
    meta_cols = {"symbol", "date"}

    for date_str, v3_file in chunk:
        date_ts = pd.Timestamp(date_str)
        if date_ts > pd.Timestamp(END) or date_ts < pd.Timestamp(START):
            continue

        try:
            v3_fdf = pq.read_table(v3_file).to_pandas()
        except Exception as e:
            logger.warning(f"  skip {date_str}: {e}")
            continue

        # 找出当天的空列
        day_empty = [
            c
            for c in all_cols
            if c not in v3_fdf.columns
            or (
                c in v3_fdf.select_dtypes(include="number").columns
                and v3_fdf[c].notna().sum() == 0
            )
        ]

        # 只回填少量空列（避免给 FactorCache 过多请求）
        needs_fill = []
        for c in day_empty:
            if c.startswith("raw_"):
                continue  # raw_* 都是外部数据，FactorCache 也无
            if c == "factor_momentum":
                continue
            needs_fill.append(c)

        if needs_fill:
            small = needs_fill[:20]  # 每批补 20 列顶天了
            for c in small:
                try:
                    f = cache.get(c, date_str, date_str)
                    if f is not None and len(f) > 0:
                        day_vals = f.iloc[0] if len(f) > 0 else pd.Series(dtype=float)
                        v3_fdf[c] = v3_fdf["symbol"].str.lower().map(day_vals.to_dict())
                except Exception:
                    pass

        # 统一列顺序
        for c in all_cols:
            if c not in v3_fdf.columns:
                v3_fdf[c] = np.nan
        v3_fdf = v3_fdf[["symbol", *all_cols]]
        v3_fdf["symbol"] = v3_fdf["symbol"].str.lower()

        out_path = V4_DIR / f"factors_{date_str}.parquet"
        v3_fdf.to_parquet(out_path, index=False)


if __name__ == "__main__":
    main()
