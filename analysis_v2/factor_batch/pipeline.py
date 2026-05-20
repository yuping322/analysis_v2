"""因子批量计算主流水线 — 4 阶段版本

Phase A: 初始化 + DataCube + 因子分类
Phase B: 统一因子计算（原 Phase 1+2+3+3b）
Phase C: 后处理 + 归一化写入（原 Phase 4+6）
Phase D: 慢因子回填（原 Phase 5）
"""

from __future__ import annotations

import gc
import logging
import time

import numpy as np
import pandas as pd

from . import config as _cfg
from ._pipeline_core import (
    _phase1_batch, _phase2_individual, _phase2B_by_stock,
    _phase3_raw_and_expr, _compute_size_derived_factors,
    _apply_postprocess, _phase4_normalize_write, _phase6_backfill,
)
from ._pipeline_helpers import (
    validate_config, resolve_factors, check_unknown_categories,
    get_existing_cols, needs_recompute, get_peak_memory_mb,
    write_audit_log,
)
from ._pipeline_io import load_ohlcv_panel, write_factors
from .config import classify_factors
from .data_cube import register_standard_data_cubes
from .data_normalize import resolve_trading_dates
from .types import BatchConfig, BatchResult
from ..data._error import API_EXCEPTIONS
from ..core.config import CACHE_DIR, FACTOR_CACHE_DIR
from ..data.abstract_data_source import DataSourceContext
from ..data.session_cache import SessionDataSource
from ..data.storage import StorageDataSource

logger = logging.getLogger(__name__)

_cfg.DEFAULT_DATA_DIR = str(CACHE_DIR / "market_data" / "daily" / "stock_daily")
_cfg.DEFAULT_OUTPUT_DIR = str(FACTOR_CACHE_DIR)


def run(config: BatchConfig) -> BatchResult:
    if config.background:
        return _run_background(config)
    start_time = time.time()
    result = BatchResult()
    try:
        _run_impl(config, result, start_time)
    except API_EXCEPTIONS as e:
        logger.exception("Fatal error in pipeline")
        result.status = "error"
        result.errors.append(str(e))
    return result


def _run_background(config: BatchConfig) -> BatchResult:
    import threading
    result = BatchResult()
    result.status = "background"
    def _bg_worker():
        start_time = time.time()
        try:
            _run_impl(config, result, start_time)
        except API_EXCEPTIONS as e:
            result.status = "error"
            result.errors.append(str(e))
    t = threading.Thread(target=_bg_worker, daemon=True)
    t.start()
    return result


def _run_impl(config, result, start_time=None):
    if start_time is None:
        start_time = time.time()
    # ── Phase A: 初始化 + DataCube + 因子分类 ──
    t0 = time.time()
    validate_config(config)
    data_dir = str(config.data_dir or _cfg.DEFAULT_DATA_DIR)
    output_dir = str(config.output_dir or _cfg.DEFAULT_OUTPUT_DIR)
    current_ds = DataSourceContext.get_data_source()
    if current_ds is not None and not isinstance(current_ds, SessionDataSource):
        DataSourceContext.set_data_source(
            SessionDataSource(StorageDataSource(), list(config.symbols), end_date=config.end_date)
        )
    dates = resolve_trading_dates(data_dir, config.start_date, config.end_date)
    if not dates:
        logger.warning("No trading dates found")
        result.status = "error"
        result.dates_total = 0
        return
    dates = sorted(set(_resolve_trading_day(d) for d in dates))
    result.dates_total = len(dates)
    _ds = DataSourceContext.get_data_source()
    if _ds is not None:
        try:
            register_standard_data_cubes(
                symbols=list(config.symbols), trading_dates=list(dates),
                start_date=config.start_date, end_date=config.end_date,
                data_source=_ds, adjust=config.adjust or "qfq",
                data_dir=data_dir, populate_industry=True,
            )
        except API_EXCEPTIONS as e:
            logger.warning("DataCubeRegistry skipped: %s", e)
    all_factors = resolve_factors(config)
    result.factors_total = len(all_factors)
    batch_factors, file_groups = classify_factors(all_factors)
    result.factors_batch = len(batch_factors)
    result.factors_individual = sum(len(v) for v in file_groups.values())
    check_unknown_categories(file_groups)
    if not config.force:
        for d in dates:
            _, nan_cols, is_corrupted = get_existing_cols(d, output_dir)
            if is_corrupted:
                result.dates_renamed += 1
            if nan_cols:
                result.dates_nan_refilled = max(result.dates_nan_refilled, len(nan_cols))
    if config.mode == "incremental" and not config.force:
        all_names = list(batch_factors) + [f for fg in file_groups.values() for f in fg]
        dates = [d for d in dates if needs_recompute(d, all_names, output_dir)]
        result.dates_skipped = result.dates_total - len(dates)
    result.phase_timings["phase_a_init"] = time.time() - t0
    logger.info("Phase A: %d dates, %d factors", len(dates), result.factors_total)

    processed_dates: set[str] = set()

    # ── Phase B: 统一因子计算 ──
    t1 = time.time()
    _phase_b_unified_compute(config, dates, result, processed_dates, batch_factors, file_groups, data_dir, output_dir)
    result.phase_timings["phase_b_compute"] = time.time() - t1

    # ── Phase C: 后处理 + 归一化写入 ──
    t2 = time.time()
    if config.postprocess:
        _apply_postprocess(config, dates, output_dir)
    _phase4_normalize_write(config, dates, result, output_dir)
    result.phase_timings["phase_c_postprocess_write"] = time.time() - t2

    # ── Phase D: 慢因子回填 ──
    t3 = time.time()
    _phase6_backfill(dates, output_dir)
    result.phase_timings["phase_d_backfill"] = time.time() - t3

    result.dates_processed = len(processed_dates)
    result.peak_memory_mb = get_peak_memory_mb()
    result.elapsed_seconds = time.time() - start_time
    result.status = "ok" if not result.errors else "partial"
    logger.info("Pipeline done: %s, %d/%d dates, %.1fs",
                result.status, result.dates_processed, result.dates_total, result.elapsed_seconds)
    write_audit_log("pipeline_done", {
        "dates": len(dates), "factors": result.factors_total,
        "elapsed": result.elapsed_seconds, "status": result.status,
    })


def _phase_b_unified_compute(config, dates, result, processed_dates, batch_factors, file_groups, data_dir, output_dir):
    if batch_factors and not config.skip_batch:
        _phase1_batch(config, batch_factors, dates, result, data_dir, output_dir, processed_dates)
    elif batch_factors and config.skip_batch:
        logger.info("Phase B1 skipped (skip_batch=True)")
    gc.collect()
    if file_groups:
        mode = (config.computation_mode or _cfg.DEFAULT_COMPUTATION_MODE).lower()
        if mode == "auto":
            mode = "by_stock" if len(dates) > 30 else "by_date"
        if mode == "by_stock":
            _phase2B_by_stock(config, file_groups, dates, result, output_dir, processed_dates)
        else:
            _phase2_individual(config, file_groups, dates, result, output_dir, processed_dates)
    gc.collect()
    _phase3_raw_and_expr(config, dates, result, output_dir)
    gc.collect()
    _compute_size_derived_factors(config, dates, result, output_dir)
    gc.collect()


def _resolve_trading_day(date: str) -> str:
    from ..data.abstract_data_source import DataSourceContext
    ds = DataSourceContext.get_data_source()
    if ds is None:
        return date
    try:
        cal = ds.get_trading_calendar(end_date=date, count=1)
        return str(cal[-1].date()) if cal is not None and len(cal) > 0 else date
    except API_EXCEPTIONS:
        return date
