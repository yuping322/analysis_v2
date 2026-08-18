#!/usr/bin/env python3
"""Phase 2b: 2017-2023 因子回填 — 修改版，防 OOM + 防覆盖已有数据。

使用:
    uv run python3 scripts/phase2b_backfill_fix.py [--year 2017] [--chunk-days 20]
"""

import argparse
import gc
import glob
import logging
import os
import shutil
import sys
import time
from pathlib import Path

import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJ = os.path.dirname(_HERE)
if _PROJ not in sys.path:
    sys.path.insert(0, _PROJ)

BACKFILL_OUTPUT_DIR = os.path.join(_PROJ, "data_cache", "factors_backfill")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("phase2b")


def _resolve_pool_symbols(pool_name: str, date: str) -> list[str]:
    from analysis_v2.core.symbols import get_stock_pool

    return get_stock_pool(pool_name, date=date)


def _clean_duckdb_temp():
    """清理 DuckDB 临时文件，防 stale temp file 错误。"""
    for p in Path(_PROJ).rglob(".tmp/duckdb_temp_storage*"):
        try:
            p.unlink()
        except Exception:
            pass
    for p in Path(_PROJ).rglob("*.tmp"):
        if p.parent.name == ".tmp":
            try:
                p.unlink()
            except Exception:
                pass
    shutil.rmtree(os.path.join(_PROJ, ".tmp"), ignore_errors=True)


def _get_existing_columns(date_dir: str) -> set:
    """读取某个 date dir 中已有的列名集合（不读数据）。"""
    import pyarrow.parquet as pq

    cols: set = set()
    if not os.path.isdir(date_dir):
        return cols
    for f in os.listdir(date_dir):
        if not f.endswith(".parquet"):
            continue
        try:
            schema = pq.read_schema(os.path.join(date_dir, f))
            cols.update(set(schema.names) - {"symbol", "date"})
        except Exception:
            continue
    return cols


def _merge_cols_into_stable(date_dir: str, stable_date_dir: str):
    """将 backfill 算出的新列合并到主目录（只追加不覆盖）。"""
    import pandas as pd

    if not os.path.isdir(date_dir):
        return
    os.makedirs(stable_date_dir, exist_ok=True)
    existing = _get_existing_columns(stable_date_dir)
    for f in sorted(os.listdir(date_dir)):
        if not f.endswith(".parquet"):
            continue
        fpath = os.path.join(date_dir, f)
        try:
            df = pd.read_parquet(fpath)
        except Exception:
            continue
        new_cols = [
            c for c in df.columns if c not in existing and c not in ("symbol", "date")
        ]
        if not new_cols:
            continue
        out_df = df[["symbol", "date", *new_cols]]
        out_path = os.path.join(stable_date_dir, f"backfill_{f}")
        out_df.to_parquet(out_path, index=False)
        existing.update(new_cols)
        logger.info(
            "  Merged %d new cols from %s → %s", len(new_cols), f, stable_date_dir
        )


def run_backfill(
    start_date: str,
    end_date: str,
    window_months: int = 12,
    workers: int = 1,
    chunk_days: int = 20,
    factor_batch_size: int = 10,
    independent_output: bool = True,
):
    """对指定日期范围运行 factor_batch 回填。

    independent_output=True：回填结果写到独立目录，后续 merge 到主目录。
    这样不会覆盖 Phase 2a 已有的 500+ 列数据。
    """
    from analysis_v2.factor_batch.pipeline import run as pipeline_run
    from analysis_v2.factor_batch.types import BatchConfig

    output_dir = (
        os.path.join(BACKFILL_OUTPUT_DIR, f"{start_date}_{end_date}")
        if independent_output
        else None
    )

    # 解析股票池
    symbols = _resolve_pool_symbols("AA", end_date)
    logger.info("Pool AA resolved: %d symbols", len(symbols))

    # 分解成窗口
    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)
    total_months = (end.year - start.year) * 12 + (end.month - start.month) + 1
    if window_months and total_months > window_months and window_months > 0:
        windows = []
        cur = start
        while cur < end:
            wn = cur + pd.DateOffset(months=window_months)
            wn = min(wn, end)
            windows.append(
                (
                    cur.strftime("%Y-%m-%d"),
                    (wn - pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                )
            )
            cur = wn + pd.Timedelta(days=1)
    else:
        windows = [(start_date, end_date)]

    logger.info(
        "Phase 2b: %s ~ %s → %d windows (~%d months each)",
        start_date,
        end_date,
        len(windows),
        window_months or total_months,
    )
    logger.info(
        "  chunk_days=%d, factor_batch_size=%d, workers=%d, output=%s",
        chunk_days,
        factor_batch_size,
        workers,
        output_dir or "DEFAULT",
    )

    for i, (ws, we) in enumerate(windows):
        _clean_duckdb_temp()

        logger.info("═══ Window %d/%d: %s ~ %s ═══", i + 1, len(windows), ws, we)

        config = BatchConfig(
            symbols=symbols,
            start_date=ws,
            end_date=we,
            output_dir=output_dir,
            chunk_days=chunk_days,
            lookback_days=60,
            workers=workers,
            factor_batch_size=factor_batch_size,
            force=False,
        )

        t0 = time.time()
        result = pipeline_run(config)
        elapsed = time.time() - t0
        logger.info(
            "Window %d done: status=%s, dates=%d/%d, factors=%d, elapsed=%.1fs",
            i + 1,
            result.status,
            result.dates_processed,
            result.dates_total,
            result.factors_total,
            elapsed,
        )

        if result.failed_factor_names:
            logger.warning(
                "Window %d failed factors: %s",
                i + 1,
                sorted(result.failed_factor_names),
            )
        if result.errors:
            logger.warning("Window %d errors (%d):", i + 1, len(result.errors))
            for err in result.errors[:5]:
                logger.warning("  - %s", err)

        # 合并新列到主目录
        if independent_output and output_dir:
            for date_dir in sorted(glob.glob(os.path.join(output_dir, "*", "*", "*"))):
                if not os.path.isdir(date_dir):
                    continue
                # date_dir = output_dir/YYYY/YYYY-MM-DD -> stable: data_cache/factors/YYYY/YYYY-MM-DD
                rel = os.path.relpath(date_dir, output_dir)
                stable_dir = os.path.join(_PROJ, "data_cache", "factors", rel)
                _merge_cols_into_stable(date_dir, stable_dir)

        _clean_duckdb_temp()
        gc.collect()

    logger.info("═══ Phase 2b ALL DONE ═══")
    logger.info("Range: %s ~ %s, Windows: %d", start_date, end_date, len(windows))


def main():
    parser = argparse.ArgumentParser(
        description="Phase 2b: 2017-2023 因子回填（防 OOM 版）"
    )
    parser.add_argument(
        "--year", type=str, default=None, help="单年（如 2017），不指定则全量 2017-2023"
    )
    parser.add_argument(
        "--window-months", type=int, default=12, help="每窗月数（默认 12）"
    )
    parser.add_argument(
        "--workers", type=int, default=1, help="并行度（默认 1，防 OOM）"
    )
    parser.add_argument(
        "--chunk-days", type=int, default=20, help="每块天数（默认 20）"
    )
    parser.add_argument(
        "--factor-batch-size", type=int, default=10, help="每批因子数（默认 10）"
    )
    parser.add_argument(
        "--independent-output",
        action="store_true",
        default=True,
        help="输出到独立目录然后 merge",
    )
    parser.add_argument(
        "--no-independent-output", action="store_false", dest="independent_output"
    )
    args = parser.parse_args()

    if args.year:
        start = f"{args.year}-01-01"
        end = f"{args.year}-12-31"
    else:
        start = "2017-01-01"
        end = "2023-12-31"

    run_backfill(
        start,
        end,
        window_months=args.window_months,
        workers=args.workers,
        chunk_days=args.chunk_days,
        factor_batch_size=args.factor_batch_size,
        independent_output=args.independent_output,
    )


if __name__ == "__main__":
    main()
