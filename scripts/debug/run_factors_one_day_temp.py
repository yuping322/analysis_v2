#!/usr/bin/env python3
"""临时脚本：用最新因子代码跑一天数据，输出到 temp 目录，不影响线上环境。

Phase 1 OHLCV 加载顺序（``BatchConfig.ohlcv_source=auto`` 默认）：
SessionDataSource 缓存 → DuckDB parquet（data_dir）→ StorageDataSource 逐票。
Session 预热主要服务 Phase 2/3；Phase 1 在 auto 模式下同样优先读 session。

用法:
    cd /Users/fengzhi/Downloads/git2/analysis_v2

    # 最小集 smoke test（默认 3 只股票）
    uv run python scripts/debug/run_factors_one_day_temp.py --date 2026-05-15

    # 另开终端跟踪日志
    tail -f logs/factor_batch/factor_temp_*.log

    # 全市场（慢）
    uv run python scripts/debug/run_factors_one_day_temp.py --date 2026-05-15 --full
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from analysis_v2.core.config import ALL_SYMBOLS_FILE, TEMP_DIR
from analysis_v2.core.logging_config import setup_logging
from analysis_v2.core.symbols import get_stock_pool
from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.data.session_cache import SessionDataSource
from analysis_v2.data.storage import StorageDataSource
from analysis_v2.factor_batch.pipeline import run
from analysis_v2.factor_batch.types import BatchConfig
from analysis_v2.factors import FactorRegistry

LOG_DIR = Path("logs/factor_batch")

    # 最小 smoke：大盘蓝筹 + 深市代表。Session 预热供 Phase1（_load_ohlcv_panel）与 Phase2/3。
MINI_SYMBOLS = ["000001.SZ", "600519.SH", "002594.SZ"]

# 仅路径 A 向量化类别，跳过 financial/sentiment/market 等重路径
SMOKE_CATEGORIES = [
    "technical",
    "momentum",
    "volatility",
    "return_derived",
    "talib",
    "gs_quant",
]


def setup_log() -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_file = f"factor_temp_{ts}.log"
    setup_logging(log_dir=str(LOG_DIR), single_file=log_file, level="INFO")
    # 确保 factor_batch / factors 进度打到文件和控制台
    for name in (
        "analysis_v2.factor_batch",
        "analysis_v2.factor_batch.pipeline",
        "analysis_v2.factor_batch.batch_engine",
        "analysis_v2.factors",
        "analysis_v2.factors.base",
    ):
        logging.getLogger(name).setLevel(logging.INFO)
    return LOG_DIR / log_file


class _ProgressHeartbeat:
    """主线程阻塞在 pipeline 时定期打心跳，避免长时间无日志。"""

    def __init__(self, interval_sec: float = 30.0) -> None:
        self._interval = interval_sec
        self._stop = threading.Event()
        self._t0 = time.time()
        self._logger = logging.getLogger(__name__)

    def __enter__(self) -> _ProgressHeartbeat:
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *args: object) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)

    def _loop(self) -> None:
        while not self._stop.wait(self._interval):
            elapsed = time.time() - self._t0
            self._logger.info(
                "[heartbeat] pipeline 仍在运行… 已耗时 %.0fs（可用 tail -f 跟日志）",
                elapsed,
            )


def _resolve_symbols(
    date: str,
    *,
    full: bool,
    pool: str | None,
    symbols_arg: str | None,
) -> list[str]:
    if symbols_arg:
        return [s.strip() for s in symbols_arg.split(",") if s.strip()]
    if pool:
        return get_stock_pool(pool, date=date)
    if full:
        return _load_default_symbols()
    return list(MINI_SYMBOLS)


def _load_default_symbols() -> list[str]:
    try:
        with open(ALL_SYMBOLS_FILE) as f:
            return [line.strip() for line in f if line.strip()]
    except OSError:
        return list(MINI_SYMBOLS)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="2026-05-15", help="日期 YYYY-MM-DD")
    parser.add_argument("--categories", nargs="+", default=None, help="按类别过滤")
    parser.add_argument("--force", action="store_true", help="覆盖已有 parquet")
    parser.add_argument("--pool", default=None, help="股票池 HS300/ZZ500 等")
    parser.add_argument(
        "--symbols",
        default=None,
        help="逗号分隔股票代码，如 000001.SZ,600519.SH",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="使用 all_symbols.txt 全量（默认仅最小 3 只）",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="仅 OHLCV 向量化类别（默认在 mini 模式下开启）",
    )
    parser.add_argument(
        "--all-categories",
        action="store_true",
        help="mini 模式下也计算全部类别（慢，可能占大量内存）",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    log_path = setup_log()
    logger = logging.getLogger(__name__)

    output_dir = str(TEMP_DIR / "factors_test")
    os.makedirs(output_dir, exist_ok=True)

    symbols = _resolve_symbols(
        args.date,
        full=args.full,
        pool=args.pool,
        symbols_arg=args.symbols,
    )

    logger.info("=" * 60)
    logger.info("临时因子计算验证")
    logger.info("  日期:       %s", args.date)
    logger.info("  输出目录:    %s", output_dir)
    logger.info("  线上目录:    不写入 data_cache/factors")
    logger.info("  股票:       %s (%d 只)", ", ".join(symbols), len(symbols))
    use_smoke = args.smoke or (
        not args.full and not args.all_categories and args.categories is None
    )
    categories = list(SMOKE_CATEGORIES) if use_smoke else args.categories
    logger.info(
        "  分类过滤:    %s",
        ", ".join(categories) if categories else "全部（默认排除9类）",
    )
    if use_smoke:
        logger.info("  (smoke: 仅路径 A 向量化，跳过 financial/sentiment/market)")
    logger.info("  日志文件:    %s", log_path.resolve())
    logger.info("  跟踪命令:    tail -f %s", log_path.resolve())
    logger.info("=" * 60)

    all_cats = FactorRegistry.list_categories()
    logger.info("已注册类别 (%d): %s", len(all_cats), ", ".join(sorted(all_cats)))

    if args.dry_run:
        logger.info("Dry-run, 退出。")
        return

    config = BatchConfig(
        symbols=symbols,
        start_date=args.date,
        end_date=args.date,
        categories=categories,
        output_dir=output_dir,
        force=args.force,
        workers=1,
    # 单日 smoke：chunk_days=0 或依赖 pipeline 日历 lookback；Phase1 优先 Session 缓存。
    chunk_days=0,
    ohlcv_source="auto",
    )

    logger.info("加载行情缓存 …")
    base_ds = StorageDataSource()
    session_ds = SessionDataSource(base_ds, config.symbols, config.end_date)
    DataSourceContext.set_data_source(session_ds)
    logger.info("缓存就绪，开始 pipeline")

    t0 = time.time()
    with _ProgressHeartbeat(interval_sec=30.0):
        result = run(config)
    elapsed = time.time() - t0

    logger.info(
        "完成 | status=%s dates=%d/%d factors=%d batch_written=%d failed=%d rows=%d elapsed=%.1fs",
        result.status,
        result.dates_processed,
        result.dates_total,
        result.factors_total,
        result.factors_written_cols,
        result.factors_failed,
        result.rows_written,
        elapsed,
    )
    if result.missing_batch_factors:
        preview = ", ".join(result.missing_batch_factors[:10])
        suffix = "..." if len(result.missing_batch_factors) > 10 else ""
        logger.warning(
            "缺列 batch 因子 %d 个（前 10）: %s%s",
            len(result.missing_batch_factors),
            preview,
            suffix,
        )
    if result.phase_timings:
        logger.info("阶段耗时: %s", result.phase_timings)
    if result.category_results:
        for cr in result.category_results:
            logger.info(
                "  file_group %-12s ok=%s fail=%s elapsed=%ss",
                cr.get("category"),
                cr.get("ok"),
                cr.get("fail"),
                cr.get("elapsed"),
            )
    if result.errors:
        logger.warning("错误数 %d，前 10 条:", len(result.errors))
        for err in result.errors[:10]:
            logger.warning("  %s", err)

    print(f"\n{'='*60}")
    print(f"Status:       {result.status}")
    print(
        f"Dates:        {result.dates_processed}/{result.dates_total}"
        f" (skipped={result.dates_skipped}, failed={result.dates_failed})"
    )
    print(
        f"Factors:      {result.factors_total}"
        f" (batch={result.factors_batch}, individual={result.factors_individual})"
    )
    print(f"Rows written: {result.rows_written}")
    print(
        f"Batch cols:   {result.factors_written_cols} written / "
        f"{result.factors_batch} requested, {result.factors_failed} failed"
    )
    if result.missing_batch_factors:
        preview = result.missing_batch_factors[:10]
        suffix = "..." if len(result.missing_batch_factors) > 10 else ""
        print(
            f"Missing cols ({len(result.missing_batch_factors)}): "
            f"{', '.join(preview)}{suffix}"
        )
    print(f"Elapsed:      {elapsed:.1f}s")
    print(f"Log file:     {log_path.resolve()}")
    print(f"Output dir:   {output_dir}")
    if result.errors:
        print(f"Errors ({len(result.errors)}):")
        for err in result.errors[:10]:
            print(f"  - {err}")

    print("\n生成文件:")
    out = Path(output_dir)
    if not out.exists():
        print("  (无)")
    else:
        for fp in sorted(out.rglob("*.parquet")):
            print(f"  {fp}  ({fp.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
