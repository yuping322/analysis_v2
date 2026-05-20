#!/usr/bin/env python3
"""按股票数量做因子全量计算基准（输出到 temp，不影响线上）。

示例:
    uv run python scripts/debug/benchmark_factor_scale.py --date 2026-05-15 --sizes 20 100
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from analysis_v2.core.config import ALL_SYMBOLS_FILE, TEMP_DIR
from analysis_v2.core.logging_config import setup_logging
from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.data.session_cache import SessionDataSource
from analysis_v2.data.storage import StorageDataSource
from analysis_v2.factor_batch.config import DEFAULT_EXCLUDE_CATEGORIES
from analysis_v2.factor_batch.pipeline import run
from analysis_v2.factor_batch.types import BatchConfig
from analysis_v2.factors import FactorRegistry
from analysis_v2.data._error import API_EXCEPTIONS, _MUST_RERAISE

LOG_DIR = Path("logs/factor_batch")
META_COLS = frozenset({"date", "symbol", "stock_code", "trade_date"})


class _ProgressHeartbeat:
    def __init__(self, interval_sec: float = 60.0) -> None:
        self._interval = interval_sec
        self._stop = threading.Event()
        self._t0 = time.time()
        self._log = logging.getLogger(__name__)

    def __enter__(self) -> _ProgressHeartbeat:
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *args: object) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)

    def _loop(self) -> None:
        while not self._stop.wait(self._interval):
            self._log.info(
                "[heartbeat] 仍在计算… 已耗时 %.0fs",
                time.time() - self._t0,
            )


@dataclass
class RunStats:
    n_symbols: int
    elapsed_sec: float
    status: str
    factors_planned: int
    rows: int
    factor_columns: int
    all_nan: int
    partial_nan: int
    valid: int
    null_cell_pct: float
    output_dir: str
    errors: int


def _load_symbols(n: int) -> list[str]:
    with open(ALL_SYMBOLS_FILE) as f:
        symbols = [line.strip() for line in f if line.strip()]
    return symbols[:n]


def _planned_factor_count() -> int:
    exclude = set(DEFAULT_EXCLUDE_CATEGORIES)
    n = 0
    for name in FactorRegistry.list_factors():
        try:
            cat = FactorRegistry.get(name).category or ""
        except API_EXCEPTIONS:
            continue
        if cat not in exclude:
            n += 1
    return n


def _merge_day_parquets(date_dir: Path) -> pd.DataFrame | None:
    if not date_dir.is_dir():
        return None
    base: pd.DataFrame | None = None
    keys = ["date", "symbol"]
    for fp in sorted(date_dir.glob("*.parquet")):
        if "corrupted" in fp.name:
            continue
        df = pd.read_parquet(fp)
        if base is None:
            base = df
            continue
        extra = [c for c in df.columns if c not in base.columns and c not in META_COLS]
        if not extra:
            continue
        merge_keys = [k for k in keys if k in df.columns and k in base.columns]
        if not merge_keys:
            continue
        base = base.merge(df[merge_keys + extra], on=merge_keys, how="outer")
    return base


def _analyze_output(output_dir: str, date: str, n_symbols: int) -> tuple[int, int, int, int, float]:
    date_dir = Path(output_dir) / date[:4] / date
    df = _merge_day_parquets(date_dir)
    if df is None or df.empty:
        return 0, 0, 0, 0, 100.0
    factor_cols = [c for c in df.columns if c not in META_COLS]
    if not factor_cols:
        return 0, 0, 0, 0, 100.0
    null_pct = df[factor_cols].isna().mean()
    all_nan = int((null_pct >= 1.0).sum())
    partial_nan = int(((null_pct > 0) & (null_pct < 1.0)).sum())
    valid = len(factor_cols) - all_nan - partial_nan
    cell_null = float(df[factor_cols].isna().sum().sum()) / (
        len(df) * len(factor_cols)
    ) * 100.0
    return len(factor_cols), all_nan, partial_nan, valid, cell_null


def _run_one(
    *,
    date: str,
    n_symbols: int,
    force: bool,
    log: logging.Logger,
    skip_batch: bool = False,
) -> RunStats:
    symbols = _load_symbols(n_symbols)
    output_dir = str(TEMP_DIR / f"factors_bench_n{n_symbols}")
    os.makedirs(output_dir, exist_ok=True)

    log.info("=" * 60)
    log.info("基准 run | n=%d symbols | output=%s", n_symbols, output_dir)
    log.info("股票样例: %s", ", ".join(symbols[:5]) + (" ..." if len(symbols) > 5 else ""))

    config = BatchConfig(
        symbols=symbols,
        start_date=date,
        end_date=date,
        categories=None,
        output_dir=output_dir,
        force=force,
        workers=1,
        skip_batch=skip_batch,
    )
    if skip_batch:
        log.info("  (skip_batch: 仅路径 B，不含 Phase1 向量化列)")

    base_ds = StorageDataSource()
    session_ds = SessionDataSource(base_ds, config.symbols, config.end_date)
    DataSourceContext.set_data_source(session_ds)

    t0 = time.time()
    with _ProgressHeartbeat(interval_sec=60.0):
        result = run(config)
    elapsed = time.time() - t0

    n_cols, all_nan, partial_nan, valid, cell_null = _analyze_output(
        output_dir, date, n_symbols
    )

    stats = RunStats(
        n_symbols=n_symbols,
        elapsed_sec=elapsed,
        status=result.status,
        factors_planned=result.factors_total,
        rows=result.rows_written,
        factor_columns=n_cols,
        all_nan=all_nan,
        partial_nan=partial_nan,
        valid=valid,
        null_cell_pct=cell_null,
        output_dir=output_dir,
        errors=len(result.errors),
    )
    log.info(
        "完成 n=%d | status=%s | %.1fs | parquet列=%d | 全空=%d 部分空=%d 有效=%d | 单元格空值=%.1f%% | errors=%d",
        n_symbols,
        stats.status,
        stats.elapsed_sec,
        stats.factor_columns,
        stats.all_nan,
        stats.partial_nan,
        stats.valid,
        stats.null_cell_pct,
        stats.errors,
    )
    if result.phase_timings:
        log.info("阶段耗时: %s", result.phase_timings)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="2026-05-15")
    parser.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=[20, 100],
        help="股票数量列表，如 20 100",
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--skip-batch",
        action="store_true",
        help="跳过 Phase1 向量化（仅测路径 B + 共享缓存）",
    )
    args = parser.parse_args()

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"factor_bench_{ts}.log"
    setup_logging(log_dir=str(LOG_DIR), single_file=log_path.name, level="INFO")
    log = logging.getLogger(__name__)

    planned = _planned_factor_count()
    log.info("注册因子（默认排除9类）: %d", planned)
    log.info("日志: %s", log_path.resolve())

    results: list[RunStats] = []
    for n in args.sizes:
        results.append(
            _run_one(
                date=args.date,
                n_symbols=n,
                force=args.force,
                log=log,
                skip_batch=args.skip_batch,
            )
        )

    print("\n" + "=" * 72)
    print(f"日期 {args.date} | 计划因子约 {planned} | 全类别（默认排除9类）")
    print("=" * 72)
    print(
        f"{'N股':>6} {'耗时(s)':>10} {'状态':>8} {'行数':>6} "
        f"{'parquet列':>10} {'全空列':>8} {'部分空':>8} {'有效列':>8} {'单元格空%':>10} {'错误':>6}"
    )
    for s in results:
        print(
            f"{s.n_symbols:>6} {s.elapsed_sec:>10.1f} {s.status:>8} {s.rows:>6} "
            f"{s.factor_columns:>10} {s.all_nan:>8} {s.partial_nan:>8} {s.valid:>8} "
            f"{s.null_cell_pct:>10.1f} {s.errors:>6}"
        )
    print("\n输出目录:")
    for s in results:
        print(f"  n={s.n_symbols}: {s.output_dir}")


if __name__ == "__main__":
    main()
