"""因子批量计算主流水线

提供 run() 作为统一入口。分 5 个阶段执行：

- Phase 0: 初始化 & 因子分类
- Phase 1: 路径 A 向量化因子
- Phase 2: 路径 B 逐文件组逐日期并发
- Phase 3: raw_ 展开 + 表达式因子
- Phase 4: 后处理 (winsorize / demean)
- Phase 5: 慢变因子自动回填 (跨日期值传播)
- Phase 6: 最终合并 & 归一化写入
"""

from __future__ import annotations

import gc
import logging
import os
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from typing import Any

import numpy as np
import pandas as pd

from . import config as _cfg
from .batch_engine import compute_batch_factors
from .config import classify_factors
from .duckdb_parquet import query_distinct_symbols, query_long_ohlcv
from .data_normalize import normalize_ohlcv, normalize_output, resolve_trading_dates
from .types import BatchConfig, BatchResult

logger = logging.getLogger(__name__)

# 每文件写入锁（不同文件并发，同一文件串行）
_write_locks: dict[str, threading.Lock] = {}
_write_locks_ctl = threading.Lock()


def _get_write_lock(file_path: str) -> threading.Lock:
    with _write_locks_ctl:
        if file_path not in _write_locks:
            _write_locks[file_path] = threading.Lock()
        return _write_locks[file_path]


def run(config: BatchConfig) -> BatchResult:
    """统一入口。自动识别单日/批量模式。

    Parameters
    ----------
    config : BatchConfig
        计算配置。

    Returns
    -------
    BatchResult
        计算结果摘要。
    """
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
    """后台模式：在 daemon 线程中运行流水线，立即返回。"""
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
    logger.info("Pipeline started in background mode (thread=%s)", t.name)
    return result


def _run_impl(
    config: BatchConfig, result: BatchResult, start_time: float | None = None
) -> None:
    if start_time is None:
        start_time = time.time()
    """流水线内部实现。"""
    # ── Phase 0: 初始化 ──
    t0 = time.time()
    _validate_config(config)

    data_dir = str(config.data_dir or _cfg.DEFAULT_DATA_DIR)
    output_dir = str(config.output_dir or _cfg.DEFAULT_OUTPUT_DIR)

    # 交易日
    dates = resolve_trading_dates(data_dir, config.start_date, config.end_date)
    if not dates:
        # 非交易日退避：回退到最近交易日
        resolved_start = _resolve_trading_day(config.start_date)
        resolved_end = _resolve_trading_day(config.end_date)
        if resolved_start != config.start_date or resolved_end != config.end_date:
            logger.info(
                "No trading dates in %s ~ %s, fallback to %s ~ %s",
                config.start_date,
                config.end_date,
                resolved_start,
                resolved_end,
            )
            config.start_date = resolved_start
            config.end_date = resolved_end
            dates = resolve_trading_dates(data_dir, resolved_start, resolved_end)
    if not dates:
        logger.warning(
            "No trading dates found in range %s ~ %s",
            config.start_date,
            config.end_date,
        )
        result.status = "error"
        result.dates_total = 0
        return

    # 非交易日退避到最近交易日（保险兜底）
    unresolved_dates = [_resolve_trading_day(d) for d in dates]
    dates = sorted(set(unresolved_dates))
    result.dates_total = len(dates)

    # DataCubeRegistry：OHLCV +（可选）宏观/情绪宽表 — 供 Factor.inputs 批量路径与市场类因子对齐
    try:
        from ..data.abstract_data_source import DataSourceContext
        from .data_cube import register_standard_data_cubes

        _ds = DataSourceContext.get_data_source()
        if _ds is not None:
            register_standard_data_cubes(
                symbols=list(config.symbols),
                trading_dates=list(dates),
                start_date=config.start_date,
                end_date=config.end_date,
                data_source=_ds,
                adjust=config.adjust or "qfq",
                data_dir=data_dir,
                populate_industry=True,
            )
        else:
            logger.debug("DataCubeRegistry: skip (no active DataSourceContext)")
    except API_EXCEPTIONS as e:
        logger.warning("DataCubeRegistry registration skipped: %s", e)

    # 因子分类
    all_factors = _resolve_factors(config)
    result.factors_total = len(all_factors)
    batch_factors, file_groups = classify_factors(all_factors)
    result.factors_batch = len(batch_factors)
    result.factors_individual = sum(len(v) for v in file_groups.values())

    # 未知 category 校验
    _check_unknown_categories(file_groups)

    # ── Phase 0a: 自动探测 — 损坏 parquet / 全 NaN 列 ──
    corrupted_count = 0
    if not config.force:
        all_nan_cols: set = set()
        for d in dates:
            _, nan_cols, is_corrupted = _get_existing_cols(d, output_dir)
            all_nan_cols.update(nan_cols)
            if is_corrupted:
                corrupted_count += 1
        n_nan = len(all_nan_cols)
        if corrupted_count:
            logger.warning(
                "Phase 0: %d corrupted parquet files renamed, will be recomputed",
                corrupted_count,
            )
        if n_nan:
            result.dates_nan_refilled = n_nan
            logger.info(
                "Phase 0: %d all-NaN columns detected across dates, will be refilled",
                n_nan,
            )

    logger.info(
        "Phase 0 done: %d dates, %d batch factors, %d individual factors (%.1fs)%s%s",
        len(dates),
        len(batch_factors),
        result.factors_individual,
        time.time() - t0,
        f", {corrupted_count} corrupted" if corrupted_count else "",
        f", {result.dates_nan_refilled} all-NaN cols"
        if result.dates_nan_refilled
        else "",
    )
    result.phase_timings["phase0_init"] = time.time() - t0

    # ── Phase 0b: incremental 模式 — 按日期过滤 ──
    if config.mode == "incremental" and not config.force:
        all_factor_names = list(batch_factors) + [
            f for fg in file_groups.values() for f in fg
        ]
        dates_needing_compute: list[str] = []
        dates_complete: list[str] = []
        for d in dates:
            needs = needs_recompute(d, all_factor_names, output_dir)
            if needs:
                dates_needing_compute.append(d)
            else:
                dates_complete.append(d)
        n_skipped = len(dates_complete)
        if n_skipped:
            logger.info(
                "Phase 0b (incremental): %d/%d dates already complete, skipped",
                n_skipped,
                len(dates),
            )
            result.dates_skipped += n_skipped
        dates = dates_needing_compute
        logger.info(
            "Phase 0b (incremental): %d dates to compute", len(dates),
        )

    processed_dates: set[str] = set()

    # ── Phase 1: 路径 A — 向量化因子 ──
    t1 = time.time()
    if batch_factors:
        _phase1_batch(
            config, batch_factors, dates, result, data_dir, output_dir, processed_dates
        )
    phase1_elapsed = time.time() - t1
    result.phase_timings["phase1_batch"] = phase1_elapsed
    logger.info("Phase 1 done: %.1fs", phase1_elapsed)
    gc.collect()

    # ── Phase 2: 路径 B — 按日并发 (by_date) 或 按票进程池 (by_stock) ──
    t2 = time.time()
    if file_groups:
        mode = (config.computation_mode or _cfg.DEFAULT_COMPUTATION_MODE).lower()
        if mode == "auto":
            mode = "by_stock" if len(dates) > 30 else "by_date"
        if mode == "by_stock":
            _phase2B_by_stock(
                config, file_groups, dates, result, output_dir, processed_dates
            )
            result.phase_timings["phase2_by_stock"] = time.time() - t2
        else:
            _phase2_individual(
                config, file_groups, dates, result, output_dir, processed_dates
            )
            result.phase_timings["phase2_individual"] = time.time() - t2
    phase2_elapsed = time.time() - t2
    logger.info("Phase 2 done: %.1fs", phase2_elapsed)
    gc.collect()

    # ── Phase 3: raw_ 展开 + 表达式因子 ──
    t3 = time.time()
    _phase3_raw_and_expr(config, dates, result, output_dir)
    phase3_elapsed = time.time() - t3
    result.phase_timings["phase3_raw_expr"] = phase3_elapsed
    logger.info("Phase 3 done: %.1fs", phase3_elapsed)
    gc.collect()

    # ── Phase 3b: Size 衍生因子正交化 ──
    t3b = time.time()
    _compute_size_derived_factors(config, dates, result, output_dir)
    phase3b_elapsed = time.time() - t3b
    result.phase_timings["phase3b_size_derived"] = phase3b_elapsed
    logger.info("Phase 3b done: %.1fs", phase3b_elapsed)
    gc.collect()

    # ── Phase 4: 后处理 (winsorize / demean) ──
    t4 = time.time()
    if config.postprocess:
        _apply_postprocess(config, dates, output_dir)
    phase4_elapsed = time.time() - t4
    result.phase_timings["phase4_postprocess"] = phase4_elapsed
    logger.info("Phase 4 done: %.1fs", phase4_elapsed)

    # ── Phase 5: 慢变因子自动回填 ──
    t5 = time.time()
    _phase6_backfill(dates, output_dir)
    phase5_elapsed = time.time() - t5
    result.phase_timings["phase5_backfill"] = phase5_elapsed
    logger.info("Phase 5 done: %.1fs", phase5_elapsed)

    # ── Phase 6: 最终归一化 & 写入 ──
    t6 = time.time()
    _phase4_normalize_write(config, dates, result, output_dir)
    phase6_elapsed = time.time() - t6
    result.phase_timings["phase6_normalize"] = phase6_elapsed
    logger.info("Phase 6 done: %.1fs", phase6_elapsed)

    result.dates_processed = len(processed_dates)
    result.peak_memory_mb = _get_peak_memory_mb()
    result.elapsed_seconds = time.time() - start_time
    _finalize_batch_observability(config, result, batch_factors)
    logger.info(
        "Pipeline done: status=%s, %d/%d dates, %d errors, "
        "%d written cols, %d failed factors in %.1fs",
        result.status,
        result.dates_processed,
        result.dates_total,
        len(result.errors),
        result.factors_written_cols,
        result.factors_failed,
        result.elapsed_seconds,
    )


def _validate_config(config: BatchConfig) -> None:
    """验证配置参数。"""
    if not config.symbols:
        raise ValueError("symbols must not be empty")
    if not config.start_date or not config.end_date:
        raise ValueError("start_date and end_date are required")
    if config.start_date > config.end_date:
        raise ValueError(f"start_date {config.start_date} > end_date {config.end_date}")

    # Symbol 校验：过滤掉 market_data 中不存在的 symbol
    data_dir = str(config.data_dir or _cfg.DEFAULT_DATA_DIR)
    valid = _filter_valid_symbols(config.symbols, data_dir)
    if not valid:
        raise ValueError("No valid symbols found in market data cache")
    if len(valid) < len(config.symbols):
        logger.info(
            "Filtered %d invalid symbols: %d remain",
            len(config.symbols) - len(valid),
            len(valid),
        )
        config.symbols[:] = valid


def _filter_valid_symbols(symbols: list[str], data_dir: str) -> list[str]:
    """检查哪些 symbol 在 market_data 缓存中存在，过滤无效 symbol。"""
    import glob

    parquet_files = glob.glob(os.path.join(data_dir, "**/data.parquet"), recursive=True)
    if not parquet_files:
        return symbols  # 无法验证时放行

    import duckdb

    con = duckdb.connect(":memory:")
    try:
        found = query_distinct_symbols(con, data_dir + "/**/data.parquet", symbols)
        valid = {str(s) for s in found}
        return [s for s in symbols if s in valid]
    except API_EXCEPTIONS:
        return symbols
    finally:
        con.close()


def _resolve_trading_day(date: str) -> str:
    """非交易日退避到前一交易日。"""
    try:
        from ..data.abstract_data_source import DataSourceContext

        ds = DataSourceContext.get_data_source()
        if ds is None:
            return date
        cal = ds.get_trading_calendar(end_date=date, count=1)
        if cal is not None and len(cal) > 0:
            last = str(cal[-1].date())
            if last != date:
                logger.debug("%s 非交易日 → %s", date, last)
            return last
    except API_EXCEPTIONS:
        pass
    return date


def _resolve_factors(config: BatchConfig) -> list[str]:
    """解析最终因子列表。

    如果 config.factors 未指定，则从 FactorRegistry 获取全量因子。
    如果 config.categories 指定，只保留匹配的因子。
    """
    from ..factors import FactorRegistry

    factors = list(config.factors) if config.factors else FactorRegistry.list_factors()
    exclude = set(config.exclude_categories or ())
    if config.categories:
        exclude -= set(config.categories)
    factors = [f for f in factors if _get_category(f) not in exclude]

    if config.categories:
        cat_set = set(config.categories)
        factors = [f for f in factors if _get_category(f) in cat_set]

    return factors


def _get_category(name: str) -> str | None:
    """获取因子的 category。"""
    try:
        from ..factors import FactorRegistry

        return FactorRegistry.get(name).category
    except API_EXCEPTIONS:
        return None


def _check_unknown_categories(file_groups: dict[str, list[str]]) -> None:
    """检查是否有大量因子落入 'other' 文件组。"""
    other = file_groups.get("other", [])
    if len(other) > 5:
        logger.warning(
            "%d factors in 'other' file group — update get_file_group_for_category()",
            len(other),
        )


# ═══════════════════════════════════════════════════════════════
# Phase 1: 路径 A — 向量化因子
# ═══════════════════════════════════════════════════════════════


def _derive_max_window(batch_factors: list[str]) -> int:
    """从因子声明推导最大滚动窗口（交易日），用于 chunk 预热宽度。"""
    from ..factors import FactorRegistry

    max_w = 0
    for name in batch_factors:
        try:
            f_inst = FactorRegistry.get(name)
        except ValueError:
            continue
        params = getattr(f_inst, "params", None)
        if not isinstance(params, dict):
            params = {}
        w = max(
            int(params.get("window") or 0),
            int(params.get("period") or 0),
            int(params.get("span") or 0),
        )
        if w > max_w:
            max_w = w
    return max(max_w, 60)


def _record_phase1_batch_errors(
    result: BatchResult, batch_errors: list[tuple[str, str]]
) -> None:
    """累计 Phase1 batch 错误并统计失败因子名（去重）。"""
    for group_name, err_msg in batch_errors:
        result.errors.append(f"[Phase 1] Group '{group_name}': {err_msg}")
        if group_name.startswith(("eval_group:", "eval_fallback:")):
            result.failed_factor_names.add(group_name.split(":", 1)[1])


def _record_phase1_batch_errors_chunk(
    result: BatchResult,
    prog: str,
    batch_errors: list[tuple[str, str]],
) -> None:
    for group_name, err_msg in batch_errors:
        result.errors.append(f"[Phase 1] {prog} Group '{group_name}': {err_msg}")
        if group_name.startswith(("eval_group:", "eval_fallback:")):
            result.failed_factor_names.add(group_name.split(":", 1)[1])


def _finalize_batch_observability(
    config: BatchConfig,
    result: BatchResult,
    batch_factors: list[str],
) -> None:
    """根据错误与 batch 缺列更新 status 与统计字段。"""
    from .batch_expand import expand_batch_factor_names

    result.factors_written_cols = len(result.written_factor_cols)
    result.factors_failed = len(result.failed_factor_names)
    if batch_factors:
        expanded = set(expand_batch_factor_names(batch_factors))
        missing = sorted(expanded - result.written_factor_cols)
        result.missing_batch_factors = missing
        if missing and not any("missing batch factors" in e for e in result.errors):
            preview = ", ".join(missing[:10])
            suffix = "..." if len(missing) > 10 else ""
            msg = f"Phase 1: {len(missing)} missing batch factors: {preview}{suffix}"
            result.warnings.append(msg)
            result.errors.append(msg)
    if result.errors or result.missing_batch_factors:
        result.status = "partial"
    else:
        result.status = "ok"


def _phase1_ohlcv_load_start(
    dates: list[str],
    load_start_idx: int,
    lookback_days: int,
) -> str:
    """Phase1 OHLCV 起始日：交易日列表无前序 bar 时按日历回溯（与 chunk_days<=0 一致）。"""
    import datetime

    if load_start_idx <= 0 and dates:
        first = datetime.datetime.strptime(dates[0], "%Y-%m-%d")
        min_dt = first - datetime.timedelta(days=int(lookback_days * 1.5))
        return min_dt.strftime("%Y-%m-%d")
    return dates[load_start_idx]


def _phase1_batch(
    config: BatchConfig,
    batch_factors: list[str],
    dates: list[str],
    result: BatchResult,
    data_dir: str,
    output_dir: str,
    processed_dates: set[str],
) -> None:
    """路径 A：加载 OHLCV，向量化计算 batch 因子。

    chunk_days > 0 时按交易日分块加载 + 预热 overlap，降低峰值内存；
    chunk_days <= 0 时保持单日历回溯扩展行为（lookback_days * 1.5）。
    """
    logger.info(
        "=" * 60
    )
    logger.info(">>> Phase 1 START: 向量化因子计算")
    logger.info(
        ">>> %d batch factors, %d dates, output_dir=%s",
        len(batch_factors),
        len(dates),
        output_dir,
    )
    logger.info(
        "=" * 60
    )

    from .batch_expand import expand_batch_factor_names

    batch_factors_expanded = expand_batch_factor_names(batch_factors)
    import datetime

    t_phase_start = time.time()

    def _warn_missing_symbols(daily: pd.DataFrame) -> None:
        loaded_symbols = set(daily["symbol"].unique())
        loaded_lower = {s.lower() for s in loaded_symbols}
        missing_symbols = [s for s in config.symbols if s.lower() not in loaded_lower]
        if missing_symbols:
            logger.warning(
                "Phase 1: %d/%d symbols missing from OHLCV data: %s...",
                len(missing_symbols),
                len(config.symbols),
                missing_symbols[:5],
            )

    def _write_batch_days(
        batch_df: pd.DataFrame,
        dates_slice: list[str],
        prog_label: str,
    ) -> None:
        if batch_df.empty:
            return
        bdf = batch_df.copy()
        bdf["date_str"] = bdf["date"].astype(str)
        batch_col_names: set[str] = {
            c for c in bdf.columns if c not in ("date", "symbol", "date_str")
        }
        for i, date in enumerate(dates_slice):
            if not config.force:
                existing_cols, _, _ = _get_existing_cols(date, output_dir)
                if batch_col_names.issubset(existing_cols):
                    result.dates_skipped += 1
                    logger.debug(
                        "Phase 1: %s skipped (all %d batch factors exist) [%d/%d] %s",
                        date,
                        len(batch_col_names),
                        i + 1,
                        len(dates_slice),
                        prog_label,
                    )
                    continue

            t_date = time.time()
            day_df = bdf[bdf["date_str"] == date].copy()
            if day_df.empty:
                logger.info("Phase 1: %s skipped (no data) %s", date, prog_label)
                continue

            day_df = day_df.drop(columns=["date_str"], errors="ignore")
            day_df = normalize_output(day_df)

            for col in day_df.columns:
                if col in ("date", "symbol"):
                    continue
                if day_df[col].notna().any():
                    result.written_factor_cols.add(col)

            _write_factors_incremental(
                day_df,
                date,
                "factors",
                config.force,
                result,
                output_dir,
            )
            processed_dates.add(date)
            logger.info(
                "Phase 1: %s written %d rows (%.1fs) [%d/%d] %s",
                date,
                len(day_df),
                time.time() - t_date,
                i + 1,
                len(dates_slice),
                prog_label,
            )

    chunk_size = int(getattr(config, "chunk_days", 0) or 0)

    if chunk_size <= 0:
        lookback = config.lookback_days
        load_start = _phase1_ohlcv_load_start(dates, 0, lookback)
        load_end = dates[-1]

        logger.info(
            ">>> Phase 1: Loading OHLCV data from %s to %s (%d symbols) ...",
            load_start,
            load_end,
            len(config.symbols),
        )
        daily = _load_ohlcv_panel(
            data_dir,
            config.symbols,
            load_start,
            load_end,
            config.adjust,
            config,
        )
        if daily.empty:
            logger.warning(
                "No OHLCV data loaded for range %s ~ %s", load_start, load_end
            )
            result.errors.append("No OHLCV data loaded for Phase 1")
            return

        daily = normalize_ohlcv(daily)
        logger.info(
            ">>> Phase 1: OHLCV loaded %d rows, %d symbols, date range %s ~ %s",
            len(daily),
            daily["symbol"].nunique(),
            daily["date"].min(),
            daily["date"].max(),
        )

        hfq_daily = pd.DataFrame()
        try:
            raw_hfq = _load_ohlcv_panel(
                data_dir,
                config.symbols,
                load_start,
                load_end,
                "hfq",
                config,
            )
            if not raw_hfq.empty:
                hfq_daily = normalize_ohlcv(raw_hfq)
                logger.info(">>> Phase 1: HFQ data loaded %d rows", len(hfq_daily))
        except API_EXCEPTIONS:
            logger.debug("HFQ data load failed, ATR_raw will use QFQ values")

        _warn_missing_symbols(daily)

        logger.info(
            ">>> Phase 1: Starting batch factor computation (%d factors) ...",
            len(batch_factors_expanded),
        )
        batch_df, batch_errors = compute_batch_factors(
            daily, batch_factors_expanded, hfq_daily=hfq_daily
        )
        _record_phase1_batch_errors(result, batch_errors)

        if batch_df.empty:
            logger.warning("Batch computation returned empty result")
            return

        logger.info(
            ">>> Phase 1: Batch computation done, result shape: %s",
            batch_df.shape,
        )
        factor_cols = [c for c in batch_df.columns if c not in ("date", "symbol")]
        logger.info(
            ">>> Phase 1: Batch factors computed (%d): %s",
            len(factor_cols),
            factor_cols,
        )

        _write_batch_days(batch_df, dates, "[full]")
        logger.info(
            "=" * 60
        )
        logger.info(
            ">>> Phase 1 DONE: %d dates x %d batch factors (%.1fs)",
            len(dates),
            len(batch_factors_expanded),
            time.time() - t_phase_start,
        )
        logger.info(
            "=" * 60
        )
        return

    max_window = _derive_max_window(batch_factors_expanded)
    warmup_trading_days = int(max_window * 2)
    n_chunks = (len(dates) + chunk_size - 1) // chunk_size

    for c_idx, chunk_start in enumerate(range(0, len(dates), chunk_size)):
        t_chunk_start = time.time()
        chunk_dates = dates[chunk_start : chunk_start + chunk_size]
        load_start_idx = max(0, chunk_start - warmup_trading_days)
        load_start = _phase1_ohlcv_load_start(
            dates, load_start_idx, config.lookback_days
        )
        load_end = chunk_dates[-1]
        prog = f"[chunk {c_idx + 1}/{n_chunks}]"

        logger.info(
            ">>> Phase 1 %s: Loading OHLCV from %s to %s ...",
            prog,
            load_start,
            load_end,
        )
        daily = _load_ohlcv_panel(
            data_dir,
            config.symbols,
            load_start,
            load_end,
            config.adjust,
            config,
        )
        if daily.empty:
            logger.warning(
                "Phase 1: no OHLCV for %s ~ %s %s", load_start, load_end, prog
            )
            continue

        daily = normalize_ohlcv(daily)
        logger.info(
            ">>> Phase 1 %s: OHLCV loaded %d rows, date range %s ~ %s",
            prog,
            len(daily),
            daily["date"].min(),
            daily["date"].max(),
        )

        hfq_daily = pd.DataFrame()
        try:
            raw_hfq = _load_ohlcv_panel(
                data_dir,
                config.symbols,
                load_start,
                load_end,
                "hfq",
                config,
            )
            if not raw_hfq.empty:
                hfq_daily = normalize_ohlcv(raw_hfq)
        except API_EXCEPTIONS:
            logger.debug("HFQ data load failed, ATR_raw will use QFQ values")

        if chunk_start == 0:
            _warn_missing_symbols(daily)

        logger.info(
            ">>> Phase 1 %s: Starting batch computation (%d factors) ...",
            prog,
            len(batch_factors_expanded),
        )
        batch_df, batch_errors = compute_batch_factors(
            daily, batch_factors_expanded, hfq_daily=hfq_daily
        )
        _record_phase1_batch_errors_chunk(result, prog, batch_errors)

        if batch_df.empty:
            del daily, hfq_daily
            gc.collect()
            continue

        logger.info(
            ">>> Phase 1 %s: Batch done, shape %s",
            prog,
            batch_df.shape,
        )
        _write_batch_days(batch_df, chunk_dates, prog)
        del daily, hfq_daily, batch_df
        gc.collect()

    logger.info(
        "=" * 60
    )
    logger.info(
        ">>> Phase 1 DONE (chunk_days=%d): %d dates x %d batch factors (%.1fs)",
        chunk_size,
        len(dates),
        len(batch_factors_expanded),
        time.time() - t_phase_start,
    )
    logger.info(
        "=" * 60
    )


def _load_ohlcv_from_session(
    symbols: list[str],
    start: str,
    end: str,
    adjust: str,
) -> pd.DataFrame:
    """从 SessionDataSource 缓存拼接 long-format OHLCV。"""
    from ..data.abstract_data_source import DataSourceContext
    from ..data.session_cache import SessionDataSource

    ds = DataSourceContext.get_data_source()
    if not isinstance(ds, SessionDataSource):
        return pd.DataFrame()

    s0, e0 = pd.Timestamp(start), pd.Timestamp(end)
    frames: list[pd.DataFrame] = []
    for sym in symbols:
        raw = ds.get_stock_daily(sym, start_date=start, end_date=end, adjust=adjust)
        if raw is None or not isinstance(raw, pd.DataFrame) or raw.empty:
            continue
        part = raw.reset_index()
        if "date" not in part.columns:
            if "index" in part.columns:
                part = part.rename(columns={"index": "date"})
            else:
                part = part.rename(columns={part.columns[0]: "date"})
        part["symbol"] = str(sym).lower()
        dt = pd.to_datetime(part["date"], errors="coerce")
        part = part.loc[(dt >= s0) & (dt <= e0)]
        if not part.empty:
            frames.append(part)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _load_ohlcv_from_storage(
    symbols: list[str],
    start: str,
    end: str,
    adjust: str,
) -> pd.DataFrame:
    """StorageDataSource 逐票拼接（parquet / session 不可用时的回退）。"""
    from ..data.abstract_data_source import DataSourceContext
    from ..data.storage import StorageDataSource

    ds = DataSourceContext.get_data_source()
    if ds is None:
        ds = StorageDataSource()
        DataSourceContext.set_data_source(ds)

    frames: list[pd.DataFrame] = []
    for sym in symbols:
        raw = ds.get_stock_daily(sym, start_date=start, end_date=end, adjust=adjust)
        if raw is None or not isinstance(raw, pd.DataFrame) or raw.empty:
            continue
        part = raw.reset_index()
        if "date" not in part.columns:
            if "index" in part.columns:
                part = part.rename(columns={"index": "date"})
        part["symbol"] = str(sym).lower()
        frames.append(part)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _load_ohlcv_panel(
    data_dir: str,
    symbols: list[str],
    start: str,
    end: str,
    adjust: str,
    config: BatchConfig | None = None,
) -> pd.DataFrame:
    """Phase1 OHLCV：session 缓存 → DuckDB parquet → Storage 回退。"""
    mode = (getattr(config, "ohlcv_source", None) or "auto").lower() if config else "auto"

    if mode in ("auto", "session"):
        panel = _load_ohlcv_from_session(symbols, start, end, adjust)
        if not panel.empty:
            logger.debug(
                "OHLCV panel from SessionDataSource: %d rows [%s ~ %s]",
                len(panel),
                start,
                end,
            )
            return panel
        if mode == "session":
            return pd.DataFrame()

    if mode in ("auto", "parquet"):
        panel = _load_ohlcv(data_dir, symbols, start, end, adjust)
        if not panel.empty:
            return panel
        if mode == "parquet":
            return pd.DataFrame()

    panel = _load_ohlcv_from_storage(symbols, start, end, adjust)
    if not panel.empty:
        logger.debug(
            "OHLCV panel from StorageDataSource: %d rows [%s ~ %s]",
            len(panel),
            start,
            end,
        )
    return panel


def _load_ohlcv(
    data_dir: str,
    symbols: list[str],
    start: str,
    end: str,
    adjust: str,
) -> pd.DataFrame:
    """从 parquet / DuckDB 加载 OHLCV 数据。"""
    import glob

    data_glob = os.path.join(data_dir, "**/data.parquet")
    if not glob.glob(data_glob, recursive=True):
        logger.warning("No parquet files found in %s", data_dir)
        return pd.DataFrame()

    import duckdb

    con = duckdb.connect(":memory:")
    try:
        return query_long_ohlcv(
            con,
            data_dir + "/*/data.parquet",
            list(symbols),
            start,
            end,
            adjust=adjust,
            include_amount=True,
        )
    finally:
        con.close()


def _compute_one_stock_phase2b_worker(
    symbol: str,
    factor_names: tuple[str, ...],
    start_date: str,
    end_date: str,
    temp_dir: str,
    data_dir: str,
    adjust: str,
) -> tuple[str, bool, str | None]:
    """子进程内：单票全区间因子列 → 临时 parquet。spawn 下须在顶层可 pickle。"""
    _ = data_dir
    try:
        from pathlib import Path

        import analysis_v2.factors  # noqa: F401 — 触发 FactorRegistry 注册

        import numpy as np
        import pandas as pd

        from analysis_v2.data.abstract_data_source import DataSourceContext
        from analysis_v2.data.storage import StorageDataSource
        from analysis_v2.factors.base import Factor, FactorRegistry
        from analysis_v2.factors.context import DataContext

        DataSourceContext.set_data_source(StorageDataSource())
        ds = DataSourceContext.get_data_source()

        fetch_count = max(
            3000,
            int(
                (pd.Timestamp(end_date) - pd.Timestamp(start_date)).days + 500,
            ),
        )
        df = ds.get_stock_daily(
            symbol,
            end_date=end_date,
            count=int(fetch_count),
            adjust=adjust or "qfq",
        )
        if df is None or df.empty:
            return symbol, False, "No OHLCV"

        dfc = df.reset_index()
        first_col = dfc.columns[0]
        if first_col != "date":
            dfc = dfc.rename(columns={first_col: "date"})
        dfc["date"] = pd.to_datetime(dfc["date"], errors="coerce")
        dfc["symbol"] = symbol
        mask = (dfc["date"] >= pd.Timestamp(start_date)) & (
            dfc["date"] <= pd.Timestamp(end_date)
        )
        combined = dfc.loc[mask].copy()
        if combined.empty:
            return symbol, False, "Empty date range"
        combined = combined.sort_values("date").reset_index(drop=True)

        result_cols: dict[str, np.ndarray] = {}
        dt_index = pd.DatetimeIndex(combined["date"])

        for fname in factor_names:
            try:
                fac = FactorRegistry.get(fname)
            except ValueError:
                continue
            fac_inputs = getattr(type(fac), "inputs", {}) or {}
            if isinstance(fac, Factor) and fac_inputs:
                ctx = DataContext.from_df(
                    combined,
                    fac_inputs,
                    mode="single",
                    symbol_col="symbol",
                )
                result_cols[fname] = np.asarray(fac.evaluate(ctx), dtype=np.float32)
            else:
                ser = fac.compute(symbol, end_date=end_date)
                if isinstance(ser, pd.DataFrame):
                    continue
                if ser is None or ser.empty:
                    result_cols[fname] = np.full(
                        len(combined), np.nan, dtype=np.float32
                    )
                    continue
                idx = pd.to_datetime(ser.index, errors="coerce")
                s2 = pd.Series(np.asarray(ser.values, dtype=float), index=idx)
                start_t = dt_index.min()
                end_t = dt_index.max()
                with pd.option_context("mode.chained_assignment", None):
                    try:
                        sub = s2.loc[start_t:end_t]
                    except API_EXCEPTIONS:
                        sub = s2
                aligned = sub.reindex(dt_index)
                result_cols[fname] = np.asarray(aligned.values, dtype=np.float32)

        out = pd.DataFrame(
            {"date": combined["date"].values, "symbol": symbol, **result_cols}
        )
        safe = symbol.replace(".", "_").replace("/", "_")
        out.to_parquet(Path(temp_dir) / f"{safe}.parquet", index=False)
        return symbol, True, None
    except API_EXCEPTIONS as e:
        return symbol, False, str(e)


def _phase2B_by_stock(
    config: BatchConfig,
    file_groups: dict[str, list[str]],
    dates: list[str],
    result: BatchResult,
    output_dir: str,
    processed_dates: set[str],
) -> None:
    """Phase 2B：按 stock 进程池全序列计算，合并后按日写入与 Phase2 相同目录结构。"""
    import multiprocessing as mp
    import shutil
    import tempfile
    from pathlib import Path

    import duckdb

    all_factors = tuple(dict.fromkeys(f for fg in file_groups.values() for f in fg))
    temp_dir = Path(tempfile.mkdtemp(prefix="phase2b_stock_"))
    data_dir = str(config.data_dir or _cfg.DEFAULT_DATA_DIR)
    workers = max(1, int(getattr(config, "stock_workers", 4) or 4))
    syms = list(config.symbols or [])

    try:
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=mp.get_context("spawn")
        ) as ex:
            futs = [
                ex.submit(
                    _compute_one_stock_phase2b_worker,
                    sym,
                    all_factors,
                    dates[0],
                    dates[-1],
                    str(temp_dir),
                    data_dir,
                    config.adjust,
                )
                for sym in syms
            ]
            for i, fut in enumerate(as_completed(futs)):
                sym, ok, err = fut.result()
                if not ok:
                    result.errors.append(f"[Phase2B] {sym}: {err}")
                if (i + 1) % 200 == 0:
                    logger.info("Phase2B: %d/%d stocks", i + 1, len(futs))

        if not list(temp_dir.glob("*.parquet")):
            logger.warning("Phase2B: no per-stock parquet outputs to merge")
            return

        globs = str(temp_dir / "*.parquet")
        con = duckdb.connect(":memory:")
        try:
            try:
                con.execute(
                    f"""
                    CREATE OR REPLACE TABLE all_phase2b AS
                    SELECT *,
                      strftime(cast(date AS TIMESTAMP), '%Y-%m-%d') AS date_str
                    FROM read_parquet({globs!r}, union_by_name=true)
                    """
                )
            except API_EXCEPTIONS as e:
                logger.warning("Phase2B: merge read_parquet failed: %s", e)
            else:
                for date in dates:
                    full = con.execute(
                        "SELECT * FROM all_phase2b WHERE date_str = ?",
                        [date],
                    ).df()
                    if full.empty:
                        continue
                    for fg_name, fg_list in file_groups.items():
                        use = ["date", "symbol"] + [
                            c for c in fg_list if c in full.columns
                        ]
                        if len(use) <= 2:
                            continue
                        sub = full[use]
                        _write_factors(
                            sub, date, fg_name, config.force, result, output_dir
                        )
                    processed_dates.add(date)
        finally:
            con.close()
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


# ═══════════════════════════════════════════════════════════════
# Phase 2: 路径 B — 逐文件组逐日期并发
# ═══════════════════════════════════════════════════════════════


def _phase2_individual(
    config: BatchConfig,
    file_groups: dict[str, list[str]],
    dates: list[str],
    result: BatchResult,
    output_dir: str,
    processed_dates: set[str],
) -> None:
    """路径 B：按文件组顺序，组内日期并发。

    每个文件组内部用 ThreadPoolExecutor 并发处理日期（或子进程隔离）。
    文件组之间顺序执行（组间无依赖，但避免同时加载过多数据源）。
    """
    from ..factors import FactorRegistry

    for fg_name, fg_factors in file_groups.items():
        logger.info(
            "Phase 2: computing file group '%s' (%d factors, %d dates, %d workers)",
            fg_name,
            len(fg_factors),
            len(dates),
            config.workers,
        )
        fg_start = time.time()
        fg_ok = 0
        fg_fail = 0

        with ThreadPoolExecutor(max_workers=config.workers) as ex:
            if config.isolate:
                submit_fn = _submit_isolated
            else:
                submit_fn = _submit_normal

            futures = {}
            for d in dates:
                future = submit_fn(
                    ex, config, fg_factors, fg_name, d, output_dir, result
                )
                futures[future] = d

            for future in as_completed(futures):
                date, status, err = future.result()
                if status == "ok":
                    fg_ok += 1
                    processed_dates.add(date)
                else:
                    fg_fail += 1
                    result.errors.append(f"[Phase 2] {fg_name} {date}: {err}")
                    result.dates_failed += 1

        elapsed = time.time() - fg_start
        result.category_results.append(
            {
                "category": fg_name,
                "dates": len(dates),
                "ok": fg_ok,
                "fail": fg_fail,
                "elapsed": round(elapsed, 1),
            }
        )
        logger.info(
            "File group '%s' done: %d/%d ok, %d fail (%.1fs)",
            fg_name,
            fg_ok,
            len(dates),
            fg_fail,
            elapsed,
        )


def _submit_normal(
    executor: ThreadPoolExecutor,
    config: BatchConfig,
    fg_factors: list[str],
    fg_name: str,
    date: str,
    output_dir: str,
    result: BatchResult,
):
    """在线程池中提交日期计算任务。"""
    from ..factors import FactorRegistry

    def compute_one_date(date: str):
        t0 = time.time()
        last_err = None

        factors_to_compute = _filter_existing_factors(
            fg_factors, date, fg_name, output_dir
        )
        logger.info(
            "Phase 2: %s %s starting (%d/%d factors to compute, %d symbols) ...",
            fg_name,
            date,
            len(factors_to_compute),
            len(fg_factors),
            len(config.symbols),
        )

        for attempt in range(max(1, config.retries + 1)):
            try:
                if attempt > 0:
                    gc.collect()

                if not factors_to_compute:
                    logger.info("Phase 2: %s %s skipped (all exist)", fg_name, date)
                    return date, "ok", None

                from ..data.abstract_data_source import DataSourceContext
                from .phase2_cache import phase2_cache_scope

                ds = DataSourceContext.get_data_source()
                if ds is None:
                    msg = "No DataSourceContext for Phase 2"
                    raise RuntimeError(msg)
                with phase2_cache_scope(
                    list(config.symbols),
                    date,
                    ds,
                    adjust=config.adjust or "qfq",
                    preload_macro=(fg_name == "market"),
                ):
                    res = FactorRegistry.compute_factors_batch(
                        factors_to_compute,
                        config.symbols,
                        date,
                    )
                merged = _merge_results(res, date, config.symbols)
                _write_factors(merged, date, fg_name, config.force, result, output_dir)
                elapsed = time.time() - t0
                logger.info(
                    "Phase 2: %s %s done (%d factors, %.1fs)",
                    fg_name,
                    date,
                    len(factors_to_compute),
                    elapsed,
                )
                return date, "ok", None
            except API_EXCEPTIONS as e:
                last_err = str(e)
                continue
        elapsed = time.time() - t0
        logger.error(
            "Phase 2: %s %s FAILED (%.1fs) - %s", fg_name, date, elapsed, last_err
        )
        return date, "fail", last_err

    return executor.submit(compute_one_date, date)


def _submit_isolated(
    executor: ThreadPoolExecutor,
    config: BatchConfig,
    fg_factors: list[str],
    fg_name: str,
    date: str,
    output_dir: str,
    result: BatchResult,
):
    """在子进程中提交日期计算任务（内存隔离）。"""
    import multiprocessing as _mp

    def _isolated_worker(
        symbols: list[str],
        factors: list[str],
        date: str,
        fg_name: str,
        output_dir: str,
        force: bool,
    ) -> tuple[str, str, str | None]:
        try:
            # 子进程内重新导入
            from ..factors import FactorRegistry

            res = FactorRegistry.compute_factors_batch(factors, symbols, date)
            merged = _merge_results(res, date, symbols)
            _write_factors(
                merged, date, fg_name, force, result=None, output_dir=output_dir
            )
            return date, "ok", None
        except API_EXCEPTIONS as e:
            return date, "fail", str(e)

    t0 = time.time()
    ctx = _mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(
        target=lambda q: q.put(
            _isolated_worker(
                config.symbols,
                fg_factors,
                date,
                fg_name,
                output_dir,
                config.force,
            )
        ),
        args=(q,),
    )
    p.start()
    p.join(timeout=600)
    elapsed = time.time() - t0
    if p.is_alive():
        p.kill()
        p.join()
        logger.error("Phase 2: %s %s TIMEOUT (%.1fs)", fg_name, date, elapsed)
        future = executor.submit(lambda: (date, "fail", "Isolated process timeout"))
    else:
        date_res = q.get()
        status = date_res[1]
        if status == "ok":
            logger.info(
                "Phase 2: %s %s done (%d factors, %.1fs) [isolated]",
                fg_name,
                date,
                len(fg_factors),
                elapsed,
            )
        else:
            logger.error(
                "Phase 2: %s %s FAILED (%.1fs) - %s [isolated]",
                fg_name,
                date,
                elapsed,
                date_res[2],
            )
        future = executor.submit(lambda: date_res)

    return future


def _is_backfill_category(factor_name: str) -> bool:
    """判断因子是否属于慢变回填分类（季报/年报驱动型）。"""
    from .config import needs_backfill

    return needs_backfill(factor_name)


def _merge_results(
    results: dict[str, pd.DataFrame],
    date: str,
    symbols: list[str],
) -> pd.DataFrame:
    """将 FactorRegistry.compute_factors_batch 结果合并为长格式 DataFrame。

    输入: {factor_name: DataFrame(index=Date, columns=Symbols)}
    输出: DataFrame(date, symbol, factor1, factor2, ...)
    """
    frames: list[pd.DataFrame] = []
    for factor_name, panel in results.items():
        if panel is None or panel.empty:
            continue
        # panel: index=Date, columns=Symbols
        panel = panel.ffill()
        date_str = str(date)
        idx_str = panel.index.astype(str)
        if date_str in idx_str.values:
            panel = panel.loc[idx_str == date_str]
        elif _is_backfill_category(factor_name):
            # 慢变因子：目标日期不在季报索引 → NaN，由 Phase 6 backfill 回填
            panel = pd.DataFrame(index=[date_str], columns=panel.columns)
        else:
            panel = panel.iloc[-1:]
        # 宽→长：stack columns (symbols) 转 rows，按请求的 symbol 顺序
        long_df = panel.stack(future_stack=True).reset_index()
        long_df.columns = ["date", "symbol", factor_name]
        # 统一 date 列为字符串类型，避免 merge 时 datetime64 vs object 冲突
        long_df["date"] = (
            pd.to_datetime(long_df["date"], errors="coerce")
            .dt.strftime("%Y-%m-%d")
            .fillna(date_str)
        )
        # 只保留请求的 symbol
        long_df = long_df[long_df["symbol"].isin(symbols)]
        frames.append(long_df)

    if not frames:
        if symbols:
            return pd.DataFrame({"date": [date] * len(symbols), "symbol": symbols})
        return pd.DataFrame()

    if len(frames) == 1:
        result_df = frames[0]
    else:
        result_df = frames[0]
        for f in frames[1:]:
            result_df = result_df.merge(f, on=["date", "symbol"], how="outer")
    return result_df


# ═══════════════════════════════════════════════════════════════
# Phase 3: raw_ 展开 + 表达式因子
# ═══════════════════════════════════════════════════════════════


def _phase3_raw_and_expr(
    config: BatchConfig,
    dates: list[str],
    result: BatchResult,
    output_dir: str,
) -> None:
    """Phase 3: 解析因子依赖 → 展开 raw_ 列 → 求值表达式因子。

    如今还没有 FactorRegistry 的运行时依赖图，做简化实现：
    对于每个日期，调用 raw_formatter 展开 raw_ 列，再在已有因子 df 上求值表达式因子。
    """
    try:
        from .raw_formatter import batch_format_raw_data
    except ImportError:
        logger.debug("raw_formatter not available, skipping Phase 3")
        return

    # 收集所有日期需计算的表达式因子
    exprs = _get_expr_factors(config)
    if not exprs:
        logger.info("Phase 3: no expression factors, skipped")
        return

    # ── 初始化 SessionDataSource 加速 raw_ 数据读取 ──
    # raw_ 展开需要逐 symbol 逐类型访问数据（行情/估值/财务/资金流等）。
    # 无 SessionDataSource 时每项访问都触发 DuckDB 查询，极慢。
    from ..data.abstract_data_source import DataSourceContext
    from ..data.session_cache import SessionDataSource
    from ..data.storage import StorageDataSource

    current_ds = DataSourceContext.get_data_source()
    if not isinstance(current_ds, SessionDataSource):
        session_ds = SessionDataSource(
            StorageDataSource(),
            config.symbols,
            end_date=dates[-1],
        )
        DataSourceContext.set_data_source(session_ds)
    # ──────────────────────────────────────────────────────

    # 批量展开 raw_ 列
    raw_results = batch_format_raw_data(dates, config.symbols)
    for date, raw_df in raw_results.items():
        result.factors_raw += len(raw_df.columns) - 2  # minus date/symbol
        _write_factors(
            raw_df, date, "raw", force=False, result=None, output_dir=output_dir
        )

    if exprs:
        for date in dates:
            resolved = _resolve_trading_day(date)
            if resolved != date:
                logger.info("Phase 3: %s resolved to %s", date, resolved)
            try:
                _evaluate_expressions(
                    resolved, config.symbols, exprs, output_dir, result
                )
                result.factors_expr += len(exprs)
            except API_EXCEPTIONS as e:
                logger.warning("Expression eval failed for %s: %s", resolved, e)
                result.errors.append(f"[Phase 3] expr {resolved}: {e}")


def _get_expr_factors(config: BatchConfig) -> list[Any]:
    """获取表达式因子列表（按 categories 过滤）。"""
    from ..factors import FactorRegistry
    from ..factors.base import ExpressionFactor

    factors = config.factors or FactorRegistry.list_factors()
    exclude = set(config.exclude_categories or ())
    if config.categories:
        exclude -= set(config.categories)
    factors = [f for f in factors if _get_category(f) not in exclude]
    if config.categories:
        cat_set = set(config.categories)
        factors = [f for f in factors if _get_category(f) in cat_set]
    exprs = []
    for name in factors:
        try:
            f = FactorRegistry.get(name)
            if isinstance(f, ExpressionFactor):
                exprs.append(f)
        except API_EXCEPTIONS:
            continue
    return exprs


def _topological_sort_exprs(expr_factors: list[Any]) -> list[Any]:
    """按依赖关系拓扑排序表达式因子。

    使用 resolve_dependencies() 提取每个因子的依赖，通过 Kahn 算法排序。
    检测到循环依赖时记录警告并追加到末尾。

    Parameters
    ----------
    expr_factors : list[Any]
        ExpressionFactor 实例列表。

    Returns
    -------
    list[Any]
        拓扑排序后的因子列表。
    """
    from ..factors.compound import resolve_dependencies

    name_to_factor: dict[str, Any] = {}
    for f in expr_factors:
        name_to_factor[f.name] = f

    # 构建依赖图
    dep_graph: dict[str, set[str]] = {}  # factor_name -> set of dependency names
    for f in expr_factors:
        deps = resolve_dependencies(f.expression)
        # 只保留也在 expr_factors 中的依赖（外部因子已通过其他路径计算）
        dep_graph[f.name] = {d for d in deps if d in name_to_factor}

    # Kahn 算法
    in_degree: dict[str, int] = {name: len(deps) for name, deps in dep_graph.items()}
    adj: dict[str, list[str]] = {name: [] for name in dep_graph}  # dep -> dependents
    for name, deps in dep_graph.items():
        for dep in deps:
            adj.setdefault(dep, []).append(name)

    queue = [name for name, deg in in_degree.items() if deg == 0]
    sorted_names: list[str] = []

    while queue:
        node = queue.pop(0)
        sorted_names.append(node)
        for dependent in adj.get(node, []):
            in_degree[dependent] -= 1
            if in_degree[dependent] == 0:
                queue.append(dependent)

    unsorted = [n for n, deg in in_degree.items() if deg > 0]
    if unsorted:
        logger.warning(
            "Expression factor dependency cycle detected: %s. "
            "Appending unsorted factors to end.",
            unsorted,
        )
        sorted_names.extend(unsorted)

    return [name_to_factor[n] for n in sorted_names]


def _evaluate_expressions(
    date: str,
    symbols: list[str],
    expr_factors: list[Any],
    output_dir: str,
    result: BatchResult | None = None,
) -> None:
    """在已有因子 df 上求值表达式因子。

    使用拓扑排序确保 exprA 依赖 exprB 时 exprB 先计算。
    """
    from ..factors import FactorRegistry

    # 拓扑排序以确保依赖顺序
    sorted_exprs = _topological_sort_exprs(expr_factors)

    for expr_factor in sorted_exprs:
        try:
            result_df = FactorRegistry.compute_batch(
                expr_factor.name,
                symbols,
                end_date=date,
            )
            if result_df is not None and not result_df.empty:
                # 写入表达式因子到对应的文件组
                cat = getattr(expr_factor, "category", None)
                fg = (
                    _cfg.CATEGORY_TO_FILE_GROUP.get(cat, "factors")
                    if cat
                    else "factors"
                )
                long_df = result_df.stack().reset_index()
                long_df.columns = ["date", "symbol", expr_factor.name]
                _write_factors(
                    long_df, date, fg, force=False, result=result, output_dir=output_dir
                )
        except API_EXCEPTIONS as e:
            logger.debug(
                "Expression factor %s failed for %s: %s", expr_factor.name, date, e
            )


# ═══════════════════════════════════════════════════════════════
# Phase 3b: Size 衍生因子正交化
# ═══════════════════════════════════════════════════════════════


def _compute_size_derived_factors(
    config: BatchConfig,
    dates: list[str],
    result: BatchResult,
    output_dir: str,
) -> None:
    """计算 size 衍生因子：cube_of_size, non_linear_size。

    对每个日期：
    1. 取所有 symbol 的 market_cap（流通市值）
    2. z = zscore(ln(market_cap))
    3. cube_of_size = OLS(z^3 ~ z + intercept) 的残差（正交化）
    4. non_linear_size = z^3 - 0.5 * z (Barra 公式)
    """
    try:
        from ..data.abstract_data_source import DataSourceContext
    except ImportError:
        logger.debug("DataSourceContext not available, skipping size derived factors")
        return

    ds = DataSourceContext.get_data_source()
    if ds is None:
        logger.debug("No data source, skipping size derived factors")
        return

    for i, date in enumerate(dates):
        t_date = time.time()
        try:
            mc_values: dict[str, float] = {}
            for symbol in config.symbols:
                try:
                    val = ds.get_valuation(symbol, end_date=date)
                    if val is not None and not val.empty:
                        row = val.iloc[-1]
                        mc = row.get("market_cap") or row.get("circulating_market_cap")
                        if mc is not None and mc > 0:
                            mc_values[symbol] = float(mc)
                except API_EXCEPTIONS:
                    continue

            if len(mc_values) < 5:
                logger.info(
                    "Phase 3b: %s skipped (%d symbols, %.1fs) [%d/%d]",
                    date,
                    len(mc_values),
                    time.time() - t_date,
                    i + 1,
                    len(dates),
                )
                continue

            symbols_list = list(mc_values.keys())
            ln_mc = np.log(np.array([mc_values[s] for s in symbols_list]))
            z = (ln_mc - ln_mc.mean()) / (ln_mc.std() + 1e-12)
            z3 = z**3

            # OLS 正交化: z^3 = beta * z + residual
            z_design = np.column_stack([np.ones_like(z), z])
            beta, _, _, _ = np.linalg.lstsq(z_design, z3, rcond=None)
            residual = z3 - z_design @ beta

            # non_linear_size: Barra 公式 = z^3 - 0.5 * z
            non_linear = z3 - 0.5 * z

            rows = []
            for j, s in enumerate(symbols_list):
                rows.append(
                    {
                        "date": date,
                        "symbol": s,
                        "cube_of_size": float(residual[j]),
                        "non_linear_size": float(non_linear[j]),
                    }
                )
            df = pd.DataFrame(rows)
            _write_factors(
                df, date, "factors", force=False, result=result, output_dir=output_dir
            )
            logger.info(
                "Phase 3b: %s done (%d symbols, %.1fs) [%d/%d]",
                date,
                len(symbols_list),
                time.time() - t_date,
                i + 1,
                len(dates),
            )
        except API_EXCEPTIONS as e:
            logger.error(
                "Phase 3b: %s FAILED (%.1fs) - %s", date, time.time() - t_date, e
            )
            result.errors.append(f"[Phase 3b] size_derived {date}: {e}")


# ═══════════════════════════════════════════════════════════════
# Phase 4: 最终归一化 & 写入
# ═══════════════════════════════════════════════════════════════


def _phase4_normalize_write(
    config: BatchConfig,
    dates: list[str],
    result: BatchResult,
    output_dir: str,
) -> None:
    """Phase 4: 归一化写入 + NaN 列检测 + 别名消歧。"""
    import glob

    for i, date in enumerate(dates):
        t_date = time.time()
        date_dir = os.path.join(output_dir, date[:4], date)
        if not os.path.isdir(date_dir):
            logger.info("Phase 4: %s skipped (no dir) [%d/%d]", date, i + 1, len(dates))
            continue

        files = glob.glob(os.path.join(date_dir, "*.parquet"))
        file_count = 0
        for parquet_file in files:
            try:
                df = pd.read_parquet(parquet_file)
                if "date" not in df.columns or "symbol" not in df.columns:
                    continue
                normalized = normalize_output(df)

                # 别名消歧：将大小写/分隔符变体归并为同一列
                factor_cols = [
                    c for c in normalized.columns if c not in ("date", "symbol")
                ]
                seen_keys: set = set()
                dedup_cols: list[str] = ["date", "symbol"]
                for c in sorted(factor_cols):
                    key = c.lower().replace("_", "")
                    if key in seen_keys:
                        continue
                    seen_keys.add(key)
                    dedup_cols.append(c)
                if len(dedup_cols) < len(normalized.columns):
                    normalized = normalized.loc[:, dedup_cols]
                    logger.debug(
                        "[%s] Deduplicated %d alias columns",
                        date,
                        len(normalized.columns) - len(dedup_cols),
                    )

                # 零 IO NaN 检测：通过 parquet stats 检查输出是否仍有全 NaN 列
                try:
                    normalized.to_parquet(parquet_file, index=False)
                    nan_cols = _detect_nan_columns(
                        date,
                        parquet_file,
                        {c for c in normalized.columns if c not in ("date", "symbol")},
                    )
                    if nan_cols:
                        logger.warning(
                            "[%s] %d all-NaN columns remain after compute: %s",
                            date,
                            len(nan_cols),
                            sorted(nan_cols)[:10],
                        )
                except API_EXCEPTIONS as e:
                    logger.warning("Write failed for %s: %s", parquet_file, e)

                file_count += 1
            except API_EXCEPTIONS as e:
                logger.warning(
                    "Phase 4: %s normalize failed for %s: %s", date, parquet_file, e
                )
        logger.info(
            "Phase 4: %s done (%d files, %.1fs) [%d/%d]",
            date,
            file_count,
            time.time() - t_date,
            i + 1,
            len(dates),
        )

    logger.info("Phase 4 done: normalized %d date directories", len(dates))


# ═══════════════════════════════════════════════════════════════
# Phase 5: 后处理
# ═══════════════════════════════════════════════════════════════


def _apply_postprocess(config: BatchConfig, dates: list[str], output_dir: str) -> None:
    """后处理：winsorize / demean"""
    pp = config.postprocess
    if not pp:
        return

    import glob as _glob

    factor_cols = lambda df: [c for c in df.columns if c not in ("date", "symbol")]

    for i, date in enumerate(dates):
        t_date = time.time()
        date_dir = os.path.join(output_dir, date[:4], date)
        if not os.path.isdir(date_dir):
            logger.info("Phase 5: %s skipped (no dir) [%d/%d]", date, i + 1, len(dates))
            continue
        file_count = 0
        for parquet_file in _glob.glob(os.path.join(date_dir, "*.parquet")):
            try:
                df = pd.read_parquet(parquet_file)
                if df.empty:
                    continue
                if pp.get("winsorize"):
                    for col in factor_cols(df):
                        lo, hi = df[col].quantile(0.01), df[col].quantile(0.99)
                        df[col] = df[col].clip(lo, hi)
                if pp.get("demean"):
                    for col in factor_cols(df):
                        df[col] = df[col] - df[col].mean()
                for col in factor_cols(df):
                    df[col] = pd.to_numeric(df[col], errors="coerce")
                    if (
                        pd.api.types.is_float_dtype(df[col])
                        and df[col].dtype != np.float32
                    ):
                        df[col] = df[col].astype(np.float32)
                df.to_parquet(parquet_file, index=False)
                file_count += 1
            except API_EXCEPTIONS as e:
                logger.warning(
                    "Phase 5: %s postprocess failed for %s: %s", date, parquet_file, e
                )
        logger.info(
            "Phase 5: %s done (%d files, %.1fs) [%d/%d]",
            date,
            file_count,
            time.time() - t_date,
            i + 1,
            len(dates),
        )

    logger.info("Phase 5 done: postprocess applied")


def _get_peak_memory_mb() -> float:
    """获取进程峰值内存（MB）"""
    try:
        import platform, resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return rss / (1024 * 1024) if platform.system() == "Darwin" else rss / 1024
    except API_EXCEPTIONS:
        return 0.0


def _write_audit_log(event_type: str, data: dict) -> None:
    """写入审计日志到 TEMP_AUDIT_DIR。"""
    import json
    from datetime import datetime

    try:
        _audit_dir = TEMP_AUDIT_DIR
        _audit_dir.mkdir(parents=True, exist_ok=True)
        log_file = _audit_dir / f"pipeline_{datetime.now().strftime('%Y%m%d')}.jsonl"
        record = {"ts": datetime.now().isoformat(), "event": event_type, **data}
        with open(log_file, "a") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except API_EXCEPTIONS:
        pass


# ═══════════════════════════════════════════════════════════════
# 运维检测: NaN 列 / 损坏 parquet / 别名消歧
# ═══════════════════════════════════════════════════════════════


def _detect_nan_columns(date: str, parquet_file: str, cols: set) -> set:
    """零 IO 检测全 NaN 列 — 读取 Parquet metadata null_count。

    不加载实际数据，仅通过 row group statistics 判断列是否全为 null。
    从 factor_compute/recompute.py _get_nan_columns() 移植。
    """
    import pyarrow.parquet as pq

    try:
        pf = pq.ParquetFile(str(parquet_file))
        total_rows = pf.metadata.num_rows
        if total_rows == 0:
            return set()
        col_to_idx = {c: i for i, c in enumerate(pf.schema_arrow.names)}
        nan_cols: set = set()
        # 检查每列是否在所有 row group 中都为全 null
        for c in cols:
            idx = col_to_idx.get(c)
            if idx is None:
                continue
            all_nan = True
            for rg in range(pf.metadata.num_row_groups):
                col_meta = pf.metadata.row_group(rg).column(idx)
                if col_meta.statistics is None:
                    continue
                if col_meta.statistics.null_count < col_meta.num_values:
                    all_nan = False
                    break
            if all_nan:
                nan_cols.add(c)
        for c in nan_cols:
            logger.debug("[%s] Column '%s' is all-null", date, c)
        return nan_cols
    except API_EXCEPTIONS:
        return set()


def _get_existing_cols(
    date: str, output_dir: str, exclude_nan: bool = True
) -> tuple[set, set, bool]:
    """检查日期对应的已有 parquet 文件，返回 (existing_cols, nan_cols, is_corrupted)。

    遍历 factors.parquet + factors_*.parquet 合并结果。
    exclude_nan=True 时 all-NaN 列不视为"已存在"。
    损坏的 parquet 自动重命名。
    从 factor_compute/recompute.py get_existing_columns() 移植。
    """
    import glob as _glob
    import pyarrow.parquet as pq

    date_dir = os.path.join(output_dir, date[:4], date)
    if not os.path.isdir(date_dir):
        return set(), set(), False

    all_cols: set = set()
    all_nan: set = set()
    seen_corrupted = False
    for parquet_file in _glob.glob(os.path.join(date_dir, "*.parquet")):
        try:
            pf = pq.ParquetFile(parquet_file)
            cols = set(pf.schema_arrow.names) - {"date", "symbol"}
            # 数据完整性校验：尝试读取第一个 column chunk
            if pf.metadata.num_row_groups > 0:
                pf.read_row_group(0, columns=list(cols)[:1] if cols else None)
        except FileNotFoundError:
            continue
        except API_EXCEPTIONS as e:
            # 损坏 parquet → 重命名 + 审计日志
            corrupted_path = parquet_file + f".corrupted.{int(time.time())}.parquet"
            try:
                os.replace(parquet_file, corrupted_path)
                logger.warning(
                    "[%s] Corrupted parquet renamed to %s: %s", date, corrupted_path, e
                )
                _write_audit_log(
                    "corrupted_parquet",
                    {
                        "date": date,
                        "original": parquet_file,
                        "renamed_to": corrupted_path,
                        "error": str(e),
                    },
                )
            except API_EXCEPTIONS:
                pass
            seen_corrupted = True
            continue

        if exclude_nan and cols:
            nan_cols = _detect_nan_columns(date, parquet_file, cols)
            all_cols.update(c for c in cols if c not in nan_cols)
            all_nan.update(nan_cols)
        else:
            all_cols.update(cols)

    return all_cols, all_nan, seen_corrupted


# ═══════════════════════════════════════════════════════════════
# 增量计算: 列级别检查
# ═══════════════════════════════════════════════════════════════


def _filter_existing_factors(
    factors: list[str],
    date: str,
    fg_name: str,
    output_dir: str,
) -> list[str]:
    """按列级别检查已有 parquet 文件，只返回尚未计算的因子。

    如果文件不存在或 force 模式，返回全量因子。
    """
    year = date[:4]
    file_name = (
        f"factors_{fg_name}.parquet" if fg_name != "factors" else "factors.parquet"
    )
    file_path = os.path.join(output_dir, year, date, file_name)

    try:
        import pyarrow.parquet as pq

        existing_cols = set(pq.ParquetFile(file_path).schema.names)
    except API_EXCEPTIONS:
        return factors  # 文件不存在或读取失败 → 全量计算

    existing_cols.discard("date")
    existing_cols.discard("symbol")
    needed = [f for f in factors if f not in existing_cols]
    return needed


def needs_recompute(
    date: str,
    factor_names: list[str],
    output_dir: str,
) -> list[str]:
    """检查哪些因子在该日期缺失或全NaN，返回需要重算的因子列表。

    在 incremental 模式下，已有且非全 NaN 的因子会被跳过。
    """
    existing, nan_cols, _ = _get_existing_cols(date, output_dir)
    return [f for f in factor_names if f not in existing or f in nan_cols]


def _write_factors_incremental(
    df: pd.DataFrame,
    date: str,
    category: str,
    force: bool,
    result: BatchResult | None,
    output_dir: str | None = None,
) -> None:
    """写入因子，支持列级增量：已有列保留，只追加新列。

    用于 Phase 1 向量化计算，避免新增一个 batch 因子时必须 force=True
    全部重写。
    """
    if output_dir is None:
        from ..core.config import FACTOR_CACHE_DIR

        output_dir = str(FACTOR_CACHE_DIR)

    year = date[:4]
    date_dir = os.path.join(output_dir, year, date)
    os.makedirs(date_dir, exist_ok=True)

    file_name = (
        f"factors_{category}.parquet" if category != "factors" else "factors.parquet"
    )
    file_path = os.path.join(date_dir, file_name)

    lock = _get_write_lock(file_path)
    with lock:
        if force or not os.path.exists(file_path):
            normalized = normalize_output(df)
            normalized.to_parquet(file_path, index=False)
            if result:
                result.rows_written += len(normalized)
            return

        import pyarrow.parquet as pq

        try:
            existing_cols = set(pq.ParquetFile(file_path).schema.names)
        except API_EXCEPTIONS:
            existing_cols = set()

        existing_cols.discard("date")
        existing_cols.discard("symbol")

        new_cols = [
            c
            for c in df.columns
            if c not in existing_cols and c not in ("date", "symbol")
        ]
        if not new_cols:
            if result:
                result.dates_skipped += 1
            return

        df_new = df[["date", "symbol"] + new_cols].copy()
        existing_df = pd.read_parquet(file_path)

        # 确保 date 列类型一致：pyarrow 可能将 str 日期推断为 datetime64
        # 而 normalize_output 以 str 写入，合并前统一为 str
        existing_df["date"] = existing_df["date"].astype(str)
        df_new["date"] = df_new["date"].astype(str)

        merged = existing_df.merge(df_new, on=["date", "symbol"], how="outer")
        merged = normalize_output(merged)
        merged.to_parquet(file_path, index=False)
        if result:
            result.rows_written += len(merged)


# ═══════════════════════════════════════════════════════════════
# 写入工具
# ═══════════════════════════════════════════════════════════════


def _write_factors(
    df: pd.DataFrame,
    date: str,
    category: str,
    force: bool,
    result: BatchResult | None,
    output_dir: str | None = None,
) -> None:
    """将因子 DataFrame 写入 parquet 文件。

    Parameters
    ----------
    df : pd.DataFrame
        归一化后的因子数据。
    date : str
        日期 "YYYY-MM-DD"。
    category : str
        文件组名 (如 "factors", "financial", "alpha")。
    force : bool
        是否覆盖已有文件。
    result : BatchResult | None
        用于累加写入统计。
    output_dir : str | None
        输出目录，默认 FACTOR_CACHE_DIR。
    """
    if output_dir is None:
        from ..core.config import FACTOR_CACHE_DIR

        output_dir = str(FACTOR_CACHE_DIR)

    year = date[:4]
    date_dir = os.path.join(output_dir, year, date)
    os.makedirs(date_dir, exist_ok=True)

    # 输出文件名: factors_{category}.parquet, 但 batch 路径 A 保持 factors.parquet
    file_name = (
        f"factors_{category}.parquet" if category != "factors" else "factors.parquet"
    )
    file_path = os.path.join(date_dir, file_name)

    lock = _get_write_lock(file_path)
    with lock:
        if force or not os.path.exists(file_path):
            normalized = normalize_output(df)
            normalized.to_parquet(file_path, index=False)
            if result:
                result.rows_written += len(normalized)
            return

        import pyarrow.parquet as pq

        try:
            existing_cols = set(pq.ParquetFile(file_path).schema.names)
        except API_EXCEPTIONS:
            existing_cols = set()

        existing_cols.discard("date")
        existing_cols.discard("symbol")

        new_cols = [
            c
            for c in df.columns
            if c not in existing_cols and c not in ("date", "symbol")
        ]
        if not new_cols:
            if result:
                result.dates_skipped += 1
            return

        df_new = df[["date", "symbol"] + new_cols].copy()
        existing_df = pd.read_parquet(file_path)

        existing_df["date"] = existing_df["date"].astype(str)
        df_new["date"] = df_new["date"].astype(str)

        merged = existing_df.merge(df_new, on=["date", "symbol"], how="outer")
        merged = normalize_output(merged)
        merged.to_parquet(file_path, index=False)
        if result:
            result.rows_written += len(merged)


def _phase6_backfill(dates: list[str], output_dir: str) -> None:
    """Phase 6: 慢变因子自动回填 — 跨日期值传播。

    对 BACKFILL_CATEGORIES 中定义的季报/年报驱动型因子，
    按 symbol + date 排序后做 ffill + bfill，将新发布的报告值
    传播到历史空白日期。
    """
    from .backfill import backfill_slow_factors

    backfill_slow_factors(dates, output_dir)


from ..core.config import CACHE_DIR, FACTOR_CACHE_DIR, TEMP_AUDIT_DIR
from analysis_v2.data._error import API_EXCEPTIONS, _MUST_RERAISE

# 实际数据是 Hive 分区格式：daily/stock_daily/date=YYYY-MM-DD/data.parquet
_cfg.DEFAULT_DATA_DIR = str(CACHE_DIR / "market_data" / "daily" / "stock_daily")
_cfg.DEFAULT_OUTPUT_DIR = str(FACTOR_CACHE_DIR)
