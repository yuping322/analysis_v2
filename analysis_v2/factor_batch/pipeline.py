"""因子批量计算主流水线

提供 run() 作为统一入口。按业务逻辑分三个阶段：

- Stage 1: 数据准备 (_prepare_data) — 校验、交易日解析、因子分类、损坏探测
- Stage 2: 因子计算 (_compute_all_factors) — Phase 0 (file_groups) →
   raw → cross → post
- Stage 3: 写入 (_write_output) — 归一化、去重、写盘、NaN 检测
"""

from __future__ import annotations

import gc
import logging
import os
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor
from concurrent.futures import wait as fut_wait
from dataclasses import dataclass, field

import numpy as np
import psutil
import pandas as pd

from ..core.config import CACHE_DIR, FACTOR_CACHE_DIR, TEMP_AUDIT_DIR
from . import config as _cfg
from ._pipeline_helpers import filter_valid_symbols, get_write_lock
from .config import classify_factors
from ..core.schemas.factor_schemas import FACTOR_BASE_SCHEMA
from ..core.store.normalize import normalize_for_storage
from ..core.store.parquet import write_atomic_parquet
from .data_normalize import (
    normalize_factors_cross_sectional,
    resolve_trading_dates,
)
from .types import BatchConfig, BatchResult


# ── P0-1: 内存准入护栏 ──
_MEMORY_RESERVE_MB = 512  # 保留给系统的内存（MB）
_MEMORY_MIN_AVAILABLE_MB = 1024  # 最低可用内存（MB），低于此不派发新组

def _check_memory_available() -> tuple[bool, float, str]:
    """检查可用内存，返回 (can_dispatch, available_mb, msg)"""
    try:
        mem = psutil.virtual_memory()
        available_mb = mem.available / (1024 * 1024)
        reserved_mb = _MEMORY_RESERVE_MB
        effective_mb = available_mb - reserved_mb

        if effective_mb < _MEMORY_MIN_AVAILABLE_MB:
            return (False, available_mb,
                    f"Available memory {available_mb:.0f}MB < MIN {_MEMORY_MIN_AVAILABLE_MB}MB "
                    f"(after {reserved_mb}MB reserve), cannot dispatch new group")
        return (True, available_mb,
                f"Available memory {available_mb:.0f}MB, can dispatch")
    except Exception as e:
        logging.getLogger(__name__).warning("Memory check failed: %s", e)
        return (True, float("inf"), f"Memory check unavailable ({e}), allowing dispatch")


def _estimate_budget_mb(symbols: int, lookback: int, chunk_len: int, per_factor_cols: float = 12) -> float:
    """估算每个文件组的内存预算（MB）。"""
    rows = symbols * (lookback + chunk_len)
    bytes_per_factor = rows * 8  # float64
    return (bytes_per_factor * per_factor_cols) / (1024 * 1024)



def _write_factor_result(
    df: pd.DataFrame,
    file_path: str,
) -> None:
    normalized = normalize_for_storage(
        df,
        schema=FACTOR_BASE_SCHEMA,
        primary_key=["symbol", "date"],
        preserve_extra=True,
    )
    write_atomic_parquet(normalized, file_path, schema=FACTOR_BASE_SCHEMA)


# ═══════════════════════════════════════════════════════════════
# 流水线上下文
# ═══════════════════════════════════════════════════════════════


@dataclass
class _PipelineCtx:
    """流水线上下文：Stage 1 产出，Stage 2/3 消费。"""

    config: BatchConfig
    dates: list[str]
    output_dir: str
    file_groups: dict[str, list[str]]
    processed_dates: set[str] = field(default_factory=set)


def _try_release_session_caches() -> None:
    """Release SessionDataSource & fin_cache after heavy compute phases.

    Called after Phase post (before Stage 3 write) to free peak memory.
    The SessionDataSource may be reused for small lookups after this, but
    its bulk data (daily, raw_cache, etc.) is no longer needed.
    """
    try:
        from ..data.abstract_data_source import DataSourceContext
        from ..data.session_cache import SessionDataSource

        ds = DataSourceContext.get_data_source()
        if isinstance(ds, SessionDataSource):
            # Clear StoreManager DataCache in the underlying StorageDataSource
            base_ds = getattr(ds, "_ds", None)
            if base_ds is not None:
                mgr = getattr(base_ds, "_manager", None)
                if mgr is not None and hasattr(mgr, "clear_cache"):
                    mgr.clear_cache()
            ds.close()
            logger.info("Released SessionDataSource caches after compute phases")
    except Exception as e:
        logger.warning("SessionDataSource clear skipped: %s", e)

    try:
        from ..core.fin_cache import clear as _clear_fin_cache

        _clear_fin_cache()
    except Exception as e:
        logger.warning("fin_cache clear skipped: %s", e)


def _release_daily_caches() -> None:
    """Release daily/valuation caches from SessionDataSource.

    Keeps raw_cache (financial data) and engine alive so subsequent
    phases can still access financial data without a full reload.
    """
    try:
        from ..data.abstract_data_source import DataSourceContext
        from ..data.session_cache import SessionDataSource

        ds = DataSourceContext.get_data_source()
        if isinstance(ds, SessionDataSource):
            ds.release_daily_caches()
            logger.info("Released daily/valuation caches")
    except Exception as e:
        logger.debug("Daily cache release skipped: %s", e)


def _log_memory(phase: str) -> None:
    """Log current RSS after a pipeline phase."""
    try:
        import platform
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        mb = rss / (1024 * 1024) if platform.system() == "Darwin" else rss / 1024
        logger.info("Memory after %s: %.0f MB RSS", phase, mb)
    except Exception:
        pass


logger = logging.getLogger(__name__)


def _get_write_lock(file_path: str) -> threading.Lock:
    return get_write_lock(file_path)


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
    except Exception as e:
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
        except Exception as e:
            result.status = "error"
            result.errors.append(str(e))

    t = threading.Thread(target=_bg_worker, daemon=True)
    t.start()
    logger.info("Pipeline started in background mode (thread=%s)", t.name)
    return result


# ═══════════════════════════════════════════════════════════════
# Stage 1: 数据准备
# ═══════════════════════════════════════════════════════════════


def _prepare_data(config: BatchConfig, result: BatchResult) -> _PipelineCtx | None:
    """Stage 1: 校验、交易日解析、因子分类、损坏/NaN 探测。"""
    t0 = time.time()

    t = time.time()
    _validate_config(config)
    result.phase_timings["stage1_prepare/validate_config"] = time.time() - t

    data_dir = str(config.data_dir or _cfg.DEFAULT_DATA_DIR)
    output_dir = str(config.output_dir or _cfg.DEFAULT_OUTPUT_DIR)

    # 交易日
    t = time.time()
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
            dates = resolve_trading_dates(data_dir, resolved_start, resolved_end)
    if not dates:
        logger.warning(
            "No trading dates found in range %s ~ %s",
            config.start_date,
            config.end_date,
        )
        result.status = "error"
        result.dates_total = 0
        return None

    # 非交易日退避到最近交易日（保险兜底）
    unresolved_dates = _resolve_trading_days_batch(dates)
    dates = sorted(set(unresolved_dates))
    result.dates_total = len(dates)
    result.phase_timings["stage1_prepare/resolve_dates"] = time.time() - t

    # 因子分类
    t = time.time()
    all_factors = _resolve_factors(config)
    result.factors_total = len(all_factors)
    file_groups = classify_factors(all_factors)
    result.factors_individual = sum(len(v) for v in file_groups.values())
    _check_unknown_categories(file_groups)
    result.phase_timings["stage1_prepare/classify_factors"] = time.time() - t

    # 自动探测 — 损坏 parquet / 全 NaN 列
    t = time.time()
    corrupted_count = 0
    all_nan_cols: set = set()
    for d in dates:
        _, nan_cols, is_corrupted = _get_existing_cols(d, output_dir)
        all_nan_cols.update(nan_cols)
        if is_corrupted:
            corrupted_count += 1
    n_nan = len(all_nan_cols)
    if corrupted_count:
        logger.warning(
            "Stage 1: %d corrupted parquet files renamed, will be recomputed",
            corrupted_count,
        )
    if n_nan:
        result.dates_nan_refilled = n_nan
        logger.info(
            "Stage 1: %d all-NaN columns detected across dates, will be refilled",
            n_nan,
        )
    result.phase_timings["stage1_prepare/detect_corruption"] = time.time() - t

    logger.info(
        "Stage 1 done: %d dates, %d factors in %d file groups (%.1fs)%s%s",
        len(dates),
        result.factors_total,
        len(file_groups),
        time.time() - t0,
        f", {corrupted_count} corrupted" if corrupted_count else "",
        f", {result.dates_nan_refilled} all-NaN cols"
        if result.dates_nan_refilled
        else "",
    )
    result.phase_timings["stage1_prepare"] = time.time() - t0

    return _PipelineCtx(
        config=config,
        dates=dates,
        output_dir=output_dir,
        file_groups=file_groups,
    )


# ═══════════════════════════════════════════════════════════════
# Stage 2: 因子计算
# ═══════════════════════════════════════════════════════════════


def _get_slow_file_groups() -> set[str]:
    """需要优先计算 + 立即回填的文件组（季报/年报驱动型因子）。"""
    from .backfill import _BACKFILL_CATEGORIES
    from .config import get_file_group_for_category

    return {get_file_group_for_category(cat) for cat in _BACKFILL_CATEGORIES}


def _compute_all_factors(ctx: _PipelineCtx, result: BatchResult) -> None:
    """Stage 2: 因子计算（按 phase 编排）。

    Phase | 内容
    ------|------
    0     | file_groups 因子（慢组写入时自动 bfill，消除独立回填）
    raw   | raw_ 列展开
    cross | 横截面变换（rank/zscore/FF3，注：size 衍生因子已注册为 FactorBase）
    post  | winsorize/demean（归一化之前）
    """
    slow_groups = _get_slow_file_groups()

    # ── Phase 0: file_groups 因子（慢组 bfill 合并在写入步骤）──
    t2 = time.time()
    _phase2_individual(
        ctx.config,
        ctx.file_groups,
        ctx.dates,
        result,
        ctx.output_dir,
        ctx.processed_dates,
        slow_groups=slow_groups,
    )
    phase2_elapsed = time.time() - t2
    result.phase_timings["stage2_file_groups"] = phase2_elapsed
    logger.info("Phase 0 file groups done: %.1fs", phase2_elapsed)
    gc.collect()
    _log_memory("phase0_file_groups")

    # ── Phase raw: raw_ 数据展开 ──
    t3 = time.time()
    _phase_raw(ctx.config, ctx.dates, result, ctx.output_dir)
    phase3_elapsed = time.time() - t3
    result.phase_timings["stage2_raw"] = phase3_elapsed
    logger.info("Phase raw done: %.1fs", phase3_elapsed)
    gc.collect()
    _log_memory("phase_raw")

    # ── Phase cross: 横截面变换（通过 CrossSectionalFactor 注册表发现）──
    t_cs = time.time()
    _phase_cross_sectional(ctx.config, ctx.dates, result, ctx.output_dir)
    cs_elapsed = time.time() - t_cs
    result.phase_timings["stage2_cross_sectional"] = cs_elapsed
    logger.info("Phase cross done: %.1fs", cs_elapsed)
    _log_memory("phase_cross")

    # ── Phase cross barra: 独立横截面因子（cube_of_size, non_linear_size）──
    t_cs_barra = time.time()
    _phase_cross_sectional_barra(ctx.config, ctx.dates, result, ctx.output_dir)
    cs_barra_elapsed = time.time() - t_cs_barra
    result.phase_timings["stage2_cross_sectional_barra"] = cs_barra_elapsed
    logger.info("Phase cross barra done: %.1fs", cs_barra_elapsed)
    _log_memory("phase_cross_barra")

    # ── Phase post: 后处理（winsorize/demean）— 归一化之前 ──
    t5 = time.time()
    if ctx.config.postprocess:
        _apply_postprocess(ctx.config, ctx.dates, ctx.output_dir, result)
    phase5_elapsed = time.time() - t5
    result.phase_timings["stage2_postprocess"] = phase5_elapsed
    logger.info("Phase post done: %.1fs", phase5_elapsed)

    # ── Release SessionDataSource & global caches to free peak memory ──
    gc.collect()
    _try_release_session_caches()
    _log_memory("after_caches_released")


# ═══════════════════════════════════════════════════════════════
# Stage 3: 写入
# ═══════════════════════════════════════════════════════════════


def _write_output(ctx: _PipelineCtx, result: BatchResult) -> None:
    """Stage 3: 归一化、去重别名、写盘、NaN 检测。"""
    t4 = time.time()
    _phase4_normalize_write(
        ctx.config,
        ctx.dates,
        result,
        ctx.output_dir,
    )
    phase4_elapsed = time.time() - t4
    result.phase_timings["stage3_write"] = phase4_elapsed
    logger.info("Stage 3 done: %.1fs", phase4_elapsed)


# ═══════════════════════════════════════════════════════════════
# 流水线入口
# ═══════════════════════════════════════════════════════════════


def _run_impl(
    config: BatchConfig, result: BatchResult, start_time: float | None = None
) -> None:
    """流水线内部实现：数据准备 → 因子计算 → 写入。"""
    if start_time is None:
        start_time = time.time()

    ctx = _prepare_data(config, result)
    if ctx is None:
        return

    try:
        from ..factors.ai_gen_factors import AiGenFactor

        AiGenFactor.preload_dates(ctx.dates)
    except Exception:
        pass

    _compute_all_factors(ctx, result)
    _write_output(ctx, result)
    _phase6_backfill(ctx.dates, ctx.output_dir)

    result.dates_processed = len(ctx.processed_dates)
    result.peak_memory_mb = _get_peak_memory_mb()
    result.elapsed_seconds = time.time() - start_time
    result.status = "ok" if not result.errors else "partial"
    logger.info(
        "Pipeline done: status=%s, %d/%d dates, %d errors in %.1fs",
        result.status,
        result.dates_processed,
        result.dates_total,
        len(result.errors),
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
    valid = filter_valid_symbols(config.symbols, data_dir)
    total_requested = len(config.symbols)
    if not valid:
        raise ValueError("No valid symbols found in market data cache")
    if len(valid) < total_requested:
        filter_ratio = 1.0 - len(valid) / total_requested
        if filter_ratio >= 0.90:
            logger.critical(
                "Filtered %d/%d invalid symbols (%.0f%%): %d remain "
                "- possible data format issue "
                "(e.g. stock_daily not in Hive-partitioned format)",
                total_requested - len(valid), total_requested,
                filter_ratio * 100, len(valid),
            )
        elif filter_ratio >= 0.50:
            logger.warning(
                "Filtered %d/%d invalid symbols (%.0f%%): %d remain",
                total_requested - len(valid), total_requested,
                filter_ratio * 100, len(valid),
            )
        else:
            logger.info(
                "Filtered %d invalid symbols: %d remain",
                total_requested - len(valid),
                len(valid),
            )
        config.symbols = list(valid)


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
    except Exception:
        pass
    return date


def _resolve_trading_days_batch(dates: list[str]) -> list[str]:
    """Batch resolve: fetch calendar once, map all dates via O(1) lookup."""
    try:
        from ..data.abstract_data_source import DataSourceContext

        ds = DataSourceContext.get_data_source()
        if ds is None:
            return dates
        cal = ds.get_trading_calendar()
        if cal is None or len(cal) == 0:
            return dates
        cal_strs = set(str(d.date()) for d in cal)
        resolved: list[str] = []
        for d in dates:
            if d in cal_strs:
                resolved.append(d)
                continue
            target = pd.Timestamp(d)
            while target.strftime("%Y-%m-%d") not in cal_strs:
                target -= pd.Timedelta(days=1)
            prev = target.strftime("%Y-%m-%d")
            logger.debug("%s 非交易日 → %s", d, prev)
            resolved.append(prev)
        return resolved
    except Exception as e:
        logger.warning("resolve_trading_days_batch failed: %s, using raw dates", e)
        return dates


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
    except Exception:
        return None


def _check_unknown_categories(file_groups: dict[str, list[str]]) -> None:
    """检查是否有大量因子落入 'other' 文件组。"""
    other = file_groups.get("other", [])
    if len(other) > 5:
        logger.warning(
            "%d factors in 'other' file group — update CATEGORY_TO_FILE_GROUP",
            len(other),
        )


# ═══════════════════════════════════════════════════════════════
# Phase 2: 路径 B — 逐文件组逐日期并发
# ═══════════════════════════════════════════════════════════════


# ═══════════════════════════════════════════════════════════════
# Phase 2: 路径 B — 逐文件组多日批量计算
# ═══════════════════════════════════════════════════════════════


def _phase2_individual(
    config: BatchConfig,
    file_groups: dict[str, list[str]],
    dates: list[str],
    result: BatchResult,
    output_dir: str,
    processed_dates: set[str],
    slow_groups: set[str] | None = None,
) -> None:
    """路径 B：每个文件组一次性多日批量计算，然后按日期切片写入。

    compute_batch 内部已处理日期区间（start_date/end_date）和 count 估算。
    pipeline 层只需传日期区间，不再逐日期循环。

    Parameters
    ----------
    slow_groups : set[str] | None
        需要回填的文件组集合。慢因子写入时做 ffill+bfill（消除独立回填阶段）。
    """
    if slow_groups is None:
        slow_groups = set()

    # 分离慢组（backfill）和快组，慢组串行（依赖日期连续性），快组并行
    slow_items = [(k, v) for k, v in file_groups.items() if k in slow_groups]
    fast_items = [(k, v) for k, v in file_groups.items() if k not in slow_groups]

    total_groups = len(slow_items) + len(fast_items)
    total_factors = sum(len(v) for _, v in file_groups.items())
    logger.info(
        "Total: %d factors across %d file groups (%d slow + %d fast)",
        total_factors,
        total_groups,
        len(slow_items),
        len(fast_items),
    )

    _overall_done = 0
    result_lock = threading.Lock()

    def _run_one_group(fg_name: str, fg_factors: list[str], backfill: bool) -> tuple:
        """运行一个文件组，返回 (fg_name, fg_ok, fg_fail, elapsed, fg_count)."""
        logger.info(
            "computing file group '%s' (%d factors, %d dates, %d workers)%s",
            fg_name,
            len(fg_factors),
            len(dates),
            config.workers,
            " [backfill]" if backfill else "",
        )
        fg_start = time.time()
        fg_ok, fg_fail = _phase2_multi_date(
            config,
            fg_factors,
            fg_name,
            dates,
            result,
            output_dir,
            processed_dates,
            backfill=backfill,
            _result_lock=result_lock,
        )
        elapsed = time.time() - fg_start
        return fg_name, fg_ok, fg_fail, elapsed, len(fg_factors)

    def _log_result(
        fg_name: str,
        fg_ok: int,
        fg_fail: int,
        elapsed: float,
        fg_count: int,
    ):
        nonlocal _overall_done
        _overall_done += fg_count
        pct = _overall_done * 100 // total_factors if total_factors else 0
        logger.info(
            "file group '%s' done: %d ok, %d fail, %.1fs"
            " — overall progress: %d/%d factors (%d%%)",
            fg_name,
            fg_ok,
            fg_fail,
            elapsed,
            _overall_done,
            total_factors,
            pct,
        )
        with result_lock:
            result.category_results.append(
                {
                    "category": fg_name,
                    "dates": len(dates),
                    "ok": fg_ok,
                    "fail": fg_fail,
                    "elapsed": round(elapsed, 1),
                }
            )

    # 慢组串行（backfill 需要顺序写入 + 跨日期 ffill/bfill）
    for fg_name, fg_factors in slow_items:
        name, ok_, fail_, elapsed, cnt = _run_one_group(
            fg_name,
            fg_factors,
            backfill=True,
        )
        _log_result(name, ok_, fail_, elapsed, cnt)
        gc.collect()

    # 快组并行
    if fast_items:
        # P0-1: 内存准入护栏 — 检查可用内存，超出阈值退化串行
        if len(fast_items) > 1:
            can_dispatch, avail_mb, mem_msg = _check_memory_available()
            logger.info("Memory guard: %s", mem_msg)
            if not can_dispatch:
                logger.warning(
                    "Memory pressure (%.0fMB available), reducing fast groups to serial (1 worker)",
                    avail_mb,
                )
                # 降低并发度到 1（退化串行），通过现有的 ThreadPoolExecutor 机制
                max_workers = 1
            else:
                max_workers = min(len(fast_items), max(1, (config.workers or 4)), 2)  # P0-2: 默认 ≤2
        else:
            max_workers = 1
        _file_group_timeout = 3600  # Bug A fixed, no longer needs 7200s band-aid

        ex = ThreadPoolExecutor(max_workers=max_workers)
        try:
            fut_map = {
                ex.submit(_run_one_group, fg_name, fg_factors, False): (
                    fg_name,
                    len(fg_factors),
                )
                for fg_name, fg_factors in fast_items
            }
            pending = set(fut_map)
            while pending:
                done, pending = fut_wait(
                    pending,
                    timeout=_file_group_timeout,
                    return_when=FIRST_COMPLETED,
                )
                if not done:
                    stuck_names = [fut_map[f][0] for f in list(pending)[:10]]
                    logger.error(
                        "file groups TIMEOUT after %ds, cancelling remaining: %s",
                        _file_group_timeout,
                        stuck_names,
                    )
                    for f in pending:
                        f.cancel()
                    break
                for fut in done:
                    fg_name, fg_count = fut_map[fut]
                    try:
                        _, ok_, fail_, elapsed, _ = fut.result()
                    except Exception as e:
                        logger.exception("[%s] failed: %s", fg_name, e)
                        ok_, fail_, elapsed = 0, len(dates), 0.0
                    _log_result(fg_name, ok_, fail_, elapsed, fg_count)
                    gc.collect()
        except KeyboardInterrupt:
            logger.warning("KeyboardInterrupt: cancelling file group tasks...")
            for f in list(pending):
                f.cancel()
            ex.shutdown(wait=True, cancel_futures=True)
            raise
        finally:
            ex.shutdown(wait=True, cancel_futures=True)


def _phase2_multi_date(
    config: BatchConfig,
    fg_factors: list[str],
    fg_name: str,
    dates: list[str],
    result: BatchResult,
    output_dir: str,
    processed_dates: set[str],
    backfill: bool = False,
    _result_lock: threading.Lock | None = None,
) -> tuple[int, int]:
    """正常模式：按 chunk_days 分块计算，每块独立 compute → ffill → write → free。

    避免一次性 compute 全日期区间导致 results dict 内存峰值过高。
    """
    from ..factors import FactorRegistry

    chunk_size = max(config.chunk_days or 20, 1)
    # P0-3: backfill 模式下也按 batch 分批计算，不再整组一批
    # 正常模式已验证分批路径，慢组对齐已验证路径
    factor_batch_size = max(config.factor_batch_size or 10, 1)

    logger.info(
        "  [%s] computing %d factors over %d dates (%s – %s) in chunks of %d"
        ", factor batches of %d%s",
        fg_name,
        len(fg_factors),
        len(dates),
        dates[0],
        dates[-1],
        chunk_size,
        factor_batch_size,
        " [backfill]" if backfill else "",
    )
    t0 = time.time()
    ok, fail = 0, 0
    s2_compute = 0.0
    s2_fillna = 0.0
    s2_write = 0.0

    for chunk_idx in range(0, len(dates), chunk_size):
        chunk_dates = dates[chunk_idx : chunk_idx + chunk_size]
        chunk_start, chunk_end = chunk_dates[0], chunk_dates[-1]

        num_batches = (len(fg_factors) + factor_batch_size - 1) // factor_batch_size
        accumulated: dict[str, pd.DataFrame] = {}
        for sub_start in range(0, len(fg_factors), factor_batch_size):
            sub_factors = fg_factors[sub_start : sub_start + factor_batch_size]
            batch_idx = sub_start // factor_batch_size + 1

            t = time.time()
            if backfill:
                res = FactorRegistry.compute_factors_batch(
                    sub_factors,
                    config.symbols,
                    start_date=None,
                    end_date=chunk_end,
                    factor_workers=config.factor_workers,
                    skip_panel_ctx=config.skip_batch,
                )
            else:
                res = FactorRegistry.compute_factors_batch(
                    sub_factors,
                    config.symbols,
                    start_date=chunk_start,
                    end_date=chunk_end,
                    factor_workers=config.factor_workers,
                    skip_panel_ctx=config.skip_batch,
                )
            compute_elapsed = time.time() - t
            s2_compute += compute_elapsed
            non_empty = sum(1 for v in res.values() if v is not None and not v.empty)
            factors_done = sub_start + len(sub_factors)
            logger.info(
                "  [%s] chunk %d/%d batch %d/%d: %d/%d results, %.1fs"
                " (factors %d/%d) (%s – %s)",
                fg_name,
                chunk_idx // chunk_size + 1,
                (len(dates) + chunk_size - 1) // chunk_size,
                batch_idx,
                num_batches,
                non_empty,
                len(sub_factors),
                compute_elapsed,
                factors_done,
                len(fg_factors),
                chunk_start,
                chunk_end,
            )

            t = time.time()
            for name, panel in res.items():
                if panel is not None and not panel.empty:
                    if backfill:
                        res[name] = panel.ffill().bfill()
                    else:
                        res[name] = panel.ffill()
            s2_fillna += time.time() - t

            accumulated.update(res)
            del res
            gc.collect()

        if accumulated:
            t = time.time()
            sub_ok, sub_fail = _write_multi_date_slices(
                accumulated,
                fg_factors,
                fg_name,
                chunk_dates,
                config,
                result,
                output_dir,
                processed_dates,
            )
            s2_write += time.time() - t
            ok += sub_ok
            fail += sub_fail
            del accumulated
            gc.collect()

    if _result_lock:
        with _result_lock:
            result.phase_timings["stage2_file_groups/compute"] = (
                result.phase_timings.get("stage2_file_groups/compute", 0.0) + s2_compute
            )
            result.phase_timings["stage2_file_groups/fillna"] = (
                result.phase_timings.get("stage2_file_groups/fillna", 0.0) + s2_fillna
            )
            result.phase_timings["stage2_file_groups/write"] = (
                result.phase_timings.get("stage2_file_groups/write", 0.0) + s2_write
            )
    else:
        result.phase_timings["stage2_file_groups/compute"] = (
            result.phase_timings.get("stage2_file_groups/compute", 0.0) + s2_compute
        )
        result.phase_timings["stage2_file_groups/fillna"] = (
            result.phase_timings.get("stage2_file_groups/fillna", 0.0) + s2_fillna
        )
        result.phase_timings["stage2_file_groups/write"] = (
            result.phase_timings.get("stage2_file_groups/write", 0.0) + s2_write
        )

    elapsed = time.time() - t0
    logger.info(
        "  [%s] write done: %d ok, %d fail, %.1fs total",
        fg_name,
        ok,
        fail,
        elapsed,
    )
    return ok, fail


def _write_multi_date_slices(
    all_res: dict[str, pd.DataFrame],
    _factors: list[str],
    fg_name: str,
    dates: list[str],
    config: BatchConfig,
    result: BatchResult,
    output_dir: str,
    processed_dates: set[str],
) -> tuple[int, int]:
    """从多日面板按日期切片，单线程写入 parquet。

    改动要点:
    1. 单线程顺序写入 — 消除 GIL 争抢导致的全体超时
    2. 逐日期从 panel 直接提取值数组，用 dict→DataFrame 构建，
       避免 stack/reset_index/concat/groupby 的临时对象
    3. 无全局超时 — 单个日期失败不影响其他日期
    4. 与已有 parquet merge — 解决增量模式覆盖丢列问题
    """
    ok, fail = 0, 0
    total = len(dates)
    symbol_set = set(config.symbols)
    _log_interval = max(total // 5, 1)

    for i, d in enumerate(dates):
        try:
            row_data: dict[str, tuple[np.ndarray, np.ndarray]] = {}

            for factor_name, panel in all_res.items():
                if panel is None or panel.empty:
                    continue

                try:
                    if isinstance(panel.index, pd.DatetimeIndex):
                        target_dt = pd.to_datetime(d)
                        mask = panel.index.normalize() == target_dt.normalize()
                        if mask.any():
                            row = panel.loc[mask]
                        else:
                            row = panel.iloc[-1:]
                    else:
                        idx_str = panel.index.astype(str)
                        if d in idx_str.values:
                            row = panel.loc[idx_str == d]
                        else:
                            row = panel.iloc[-1:]

                    if isinstance(row, pd.Series):
                        row = row.to_frame()
                    elif isinstance(row, pd.DataFrame) and len(row) > 1:
                        row = row.iloc[-1:]

                    vals = row.values.flatten()
                    cols = row.columns.values

                    valid = np.array([c in symbol_set for c in cols])
                    row_data[factor_name] = (vals[valid], cols[valid])
                except Exception as e:
                    logger.warning(
                        "  [%s] skip factor '%s' for %s: %s",
                        fg_name,
                        factor_name,
                        d,
                        e,
                    )

            if not row_data:
                ok += 1
                processed_dates.add(d)
                continue

            needed = _filter_existing_factors(
                list(row_data.keys()),
                d,
                fg_name,
                output_dir,
            )
            if not needed:
                ok += 1
                processed_dates.add(d)
                continue

            sym_sets = [set(row_data[fn][1]) for fn in needed if fn in row_data]
            common_syms = (
                np.array(sorted(set.union(*sym_sets)))
                if sym_sets
                else np.array([], dtype=str)
            )

            data: dict[str, object] = {"date": d, "symbol": common_syms}
            for fn in needed:
                vals, syms = row_data[fn]
                sym_to_val = dict(zip(syms, vals))
                arr = np.array([sym_to_val.get(s, np.nan) for s in common_syms])
                if len(arr) != len(common_syms):
                    continue
                data[fn] = arr
            if len(data) <= 2:
                continue
            df = pd.DataFrame(data)

            _write_factors_merge(df, d, fg_name, result, output_dir)
            ok += 1
            processed_dates.add(d)

        except Exception as e:
            fail += 1
            logger.exception("  [%s] write failed for %s", fg_name, d)
            result.errors.append(f"[Phase 2] {fg_name} {d}: {e}")
            result.dates_failed += 1

        if (i + 1) % _log_interval == 0 or (i + 1) == total:
            logger.debug(
                "  [%s] write progress: %d/%d dates (ok=%d fail=%d)",
                fg_name,
                i + 1,
                total,
                ok,
                fail,
            )

    return ok, fail


def _is_backfill_category(factor_name: str) -> bool:
    """判断因子是否属于慢变回填分类（季报/年报驱动型）。"""
    from ..factors import FactorRegistry
    from .backfill import _BACKFILL_CATEGORIES

    try:
        cat = FactorRegistry.get(factor_name).category
        return cat in _BACKFILL_CATEGORIES
    except (ValueError, KeyError):
        return False


def _merge_results(
    results: dict[str, pd.DataFrame],
    date: str,
    symbols: list[str],
) -> pd.DataFrame:
    """将 FactorRegistry.compute_factors_batch 结果合并为长格式 DataFrame。

    使用 dict→DataFrame 列拼接代替 stack/reset_index/concat/groupby，
    减少临时对象分配。
    """
    symbol_set = set(symbols)
    date_str = str(date)
    row_data: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for factor_name, panel in results.items():
        if panel is None or panel.empty:
            continue
        panel = panel.ffill()
        idx_str = panel.index.astype(str)
        if date_str in idx_str.values:
            row = panel.loc[idx_str == date_str]
        elif _is_backfill_category(factor_name):
            continue
        else:
            row = panel.iloc[-1:]

        if isinstance(row, pd.Series):
            row = row.to_frame()
        elif isinstance(row, pd.DataFrame) and len(row) > 1:
            row = row.iloc[:1]

        vals = row.values.flatten()
        cols = row.columns.values

        valid = np.array([c in symbol_set for c in cols])
        row_data[factor_name] = (vals[valid], cols[valid])

    if not row_data:
        return pd.DataFrame({"date": [date_str] * len(symbols), "symbol": symbols})

    sym_sets = [set(syms) for _, syms in row_data.values()]
    common_syms = (
        np.array(sorted(set.union(*sym_sets))) if sym_sets else np.array([], dtype=str)
    )

    data: dict[str, object] = {"date": date_str, "symbol": common_syms}
    for fn, (vals, syms) in row_data.items():
        sym_to_val = dict(zip(syms, vals))
        data[fn] = np.array([sym_to_val.get(s, np.nan) for s in common_syms])
    return pd.DataFrame(data)


def _extract_date_from_panels(
    results: dict[str, pd.DataFrame],
    date_str: str,
    symbols: list[str],
) -> pd.DataFrame:
    """从已 ffill/bfill 的多日面板提取单日期为长格式 DataFrame。

    用 dict→DataFrame 列拼接代替 stack/reset_index/concat/groupby，
    减少临时对象分配。
    """
    symbol_set = set(symbols)
    date_str = str(date_str)
    row_data: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for factor_name, panel in results.items():
        if panel is None or panel.empty:
            continue

        if isinstance(panel.index, pd.DatetimeIndex):
            target_dt = pd.to_datetime(date_str)
            mask = panel.index.normalize() == target_dt.normalize()
            if mask.any():
                row = panel.loc[mask]
            else:
                row = panel.iloc[-1:]
        else:
            idx_str = panel.index.astype(str)
            if date_str in idx_str.values:
                row = panel.loc[idx_str == date_str]
            else:
                row = panel.iloc[-1:]

        if isinstance(row, pd.Series):
            row = row.to_frame()
        elif isinstance(row, pd.DataFrame) and len(row) > 1:
            row = row.iloc[:1]

        vals = row.values.flatten()
        cols = row.columns.values

        valid = np.array([c in symbol_set for c in cols])
        row_data[factor_name] = (vals[valid], cols[valid])

    if not row_data:
        return pd.DataFrame({"date": [date_str] * len(symbols), "symbol": symbols})

    sym_sets = [set(syms) for _, syms in row_data.values()]
    common_syms = (
        np.array(sorted(set.union(*sym_sets))) if sym_sets else np.array([], dtype=str)
    )

    data: dict[str, object] = {"date": date_str, "symbol": common_syms}
    for fn, (vals, syms) in row_data.items():
        sym_to_val = dict(zip(syms, vals))
        data[fn] = np.array([sym_to_val.get(s, np.nan) for s in common_syms])
    return pd.DataFrame(data)


# ═══════════════════════════════════════════════════════════════
# Phase 3: raw_ 展开 + 表达式因子
# ═══════════════════════════════════════════════════════════════


def _phase_raw(
    config: BatchConfig,
    dates: list[str],
    result: BatchResult,
    output_dir: str,
) -> None:
    """Phase raw: 展开 raw_ 列。

    对每个日期调用 raw_formatter 展开结构化数据行情/估值/财务等列。
    """
    try:
        from .raw_formatter import format_raw_data
    except ImportError:
        logger.debug("raw_formatter not available, skipping Phase raw")
        return

    # ── 初始化 SessionDataSource 加速 raw_ 数据读取 ──
    from ..data.abstract_data_source import DataSourceContext
    from ..data.session_cache import SessionDataSource
    from ..data.storage import StorageDataSource

    current_ds = DataSourceContext.get_data_source()
    restore = False
    t = time.time()
    if not isinstance(current_ds, SessionDataSource):
        session_ds = SessionDataSource(
            StorageDataSource(),
            config.symbols,
            end_date=dates[-1],
        )
        DataSourceContext.set_data_source(session_ds)
        restore = True
    result.phase_timings["stage2_raw/init_session"] = time.time() - t

    s2raw_format = 0.0
    s2raw_write = 0.0
    try:
        for i, date in enumerate(dates, 1):
            t = time.time()
            try:
                raw_df = format_raw_data(date, config.symbols)
            except Exception as e:
                logger.warning("Phase raw failed for %s: %s", date, e)
                continue
            s2raw_format += time.time() - t

            if raw_df.empty:
                continue

            result.factors_raw += len(raw_df.columns) - 2
            t = time.time()
            _write_factors_merge(
                raw_df,
                date,
                "raw",
                result=None,
                output_dir=output_dir,
            )
            s2raw_write += time.time() - t
    finally:
        if restore:
            DataSourceContext.set_data_source(current_ds)
            if hasattr(session_ds, "clear"):
                session_ds.clear()
            if hasattr(session_ds, "close"):
                session_ds.close()
            from ..core.fin_cache import clear as _clear_fin_cache

            _clear_fin_cache()
            del session_ds
    result.phase_timings["stage2_raw/format"] = s2raw_format
    result.phase_timings["stage2_raw/write"] = s2raw_write


# ═══════════════════════════════════════════════════════════════
# Phase 4: 最终归一化 & 写入
# ═══════════════════════════════════════════════════════════════

# 注：size 衍生因子（cube_of_size, non_linear_size）已迁移到
# factors/size_derived.py 作为 FactorBase 子类，通过 file_groups 自动计算。


def _phase4_normalize_write(
    config: BatchConfig,
    dates: list[str],
    result: BatchResult,
    output_dir: str,
) -> None:
    """Phase 4: 读盘 → 归一化 → 写盘。"""
    if not dates:
        return

    s3_read = 0.0
    s3_normalize = 0.0
    s3_write = 0.0
    s3_nan_detect = 0.0
    _lock = threading.Lock()

    def _process_one_date(date: str) -> tuple[str, int, float, float, float, float]:
        date_dir = os.path.join(output_dir, date[:4], date)
        file_count = 0
        _read = 0.0
        _norm = 0.0
        _write = 0.0
        _nan = 0.0

        import glob

        if not os.path.isdir(date_dir):
            return date, 0, 0.0, 0.0, 0.0, 0.0
        t = time.time()
        entries = [
            (p, pd.read_parquet(p))
            for p in glob.glob(os.path.join(date_dir, "*.parquet"))
        ]
        _read = time.time() - t

        for path_or_category, df in entries:
            try:
                if "date" not in df.columns or "symbol" not in df.columns:
                    continue

                parquet_file = str(path_or_category)
                factor_cols = [c for c in df.columns if c not in ("date", "symbol")]
                if not factor_cols:
                    continue

                t = time.time()

                # 列消歧：data_normalize 已做基础归一化，此处只做别名去重
                seen_keys: set = set()
                dedup_cols: list[str] = ["date", "symbol"]
                for c in sorted(factor_cols):
                    key = c.lower().replace("_", "")
                    if key in seen_keys:
                        continue
                    seen_keys.add(key)
                    dedup_cols.append(c)

                processed = df
                if len(dedup_cols) < len(processed.columns):
                    processed = processed.loc[:, dedup_cols]

                if config.normalize_method != "none":
                    processed = normalize_factors_cross_sectional(
                        processed,
                        method=config.normalize_method,
                    )
                _norm += time.time() - t

                try:
                    t = time.time()
                    # 原子写：先写 .tmp 再 rename，避免写过程中崩溃损坏 parquet
                    processed = normalize_for_storage(
                        processed,
                        schema=FACTOR_BASE_SCHEMA,
                        primary_key=["symbol", "date"],
                        preserve_extra=True,
                    )
                    tmp_path = parquet_file + ".tmp"
                    processed.to_parquet(tmp_path, index=False)
                    os.replace(tmp_path, parquet_file)
                    _write += time.time() - t

                    t = time.time()
                    nan_cols = _detect_nan_columns(
                        date,
                        parquet_file,
                        {c for c in processed.columns if c not in ("date", "symbol")},
                    )
                    _nan += time.time() - t
                    if nan_cols:
                        logger.warning(
                            "[%s] %d all-NaN columns remain after compute: %s",
                            date,
                            len(nan_cols),
                            sorted(nan_cols)[:10],
                        )
                except Exception as e:
                    logger.warning("Write failed for %s: %s", parquet_file, e)

                file_count += 1
            except Exception as e:
                logger.warning(
                    "Phase 4: %s normalize failed: %s",
                    date,
                    e,
                )

        return date, file_count, _read, _norm, _write, _nan

    workers = min(len(dates), (os.cpu_count() or 4), 8)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_process_one_date, date) for date in dates]
        for fut in futures:
            date, file_count, _r, _n, _w, _nan = fut.result()
            with _lock:
                s3_read += _r
                s3_normalize += _n
                s3_write += _w
                s3_nan_detect += _nan
            logger.info("Phase 4: %s done (%d files)", date, file_count)

    result.phase_timings["stage3_write/read"] = s3_read
    result.phase_timings["stage3_write/normalize"] = s3_normalize
    result.phase_timings["stage3_write/write"] = s3_write
    result.phase_timings["stage3_write/nan_detect"] = s3_nan_detect
    logger.info("Phase 4 done: normalized %d date directories", len(dates))


# ═══════════════════════════════════════════════════════════════
# Phase 4.5: 横截面变换
# ═══════════════════════════════════════════════════════════════


def _phase_cross_sectional(
    config: BatchConfig,
    dates: list[str],
    result: BatchResult,
    output_dir: str,
) -> None:
    """横截面变换：按日期执行 CrossSectionalFactor 截面变换。"""
    from ..factors import FactorRegistry
    from ..factors.base import CrossSectionalFactor

    cross_factors: list[CrossSectionalFactor] = []
    for name in FactorRegistry.list_factors():
        f = FactorRegistry.get(name)
        if isinstance(f, CrossSectionalFactor):
            cross_factors.append(f)

    if not cross_factors:
        logger.info("Phase cross: no CrossSectionalFactor registered")
        return

    logger.info(
        "Phase cross: %d factors over %d dates (factors: %s)",
        len(cross_factors),
        len(dates),
        ", ".join(f.name for f in cross_factors),
    )

    from ..data.abstract_data_source import DataSourceContext

    data_source = DataSourceContext.get_data_source()
    min_stocks = 30
    transformed_count = 0

    required_cols: set[str] = set()
    for factor in cross_factors:
        if factor.depends_on:
            required_cols.update(factor.depends_on)

    s2cross_read = 0.0
    s2cross_merge = 0.0
    s2cross_transform = 0.0
    s2cross_write = 0.0

    for date in dates:
        date_dir = os.path.join(output_dir, date[:4], date)
        if not os.path.isdir(date_dir):
            continue

        t = time.time()
        dfs: list[pd.DataFrame] = []
        for p in sorted(os.listdir(date_dir)):
            if not p.endswith(".parquet"):
                continue
            parquet_file = os.path.join(date_dir, p)
            try:
                df = pd.read_parquet(parquet_file)
            except Exception:
                logger.warning("[%s] Failed to read %s", date, parquet_file)
                continue
            if df.empty:
                del df
                continue
            needed = {"date", "symbol", *required_cols}
            cols_to_keep = [c for c in df.columns if c in needed]
            if not any(c in required_cols for c in df.columns):
                del df
                continue
            dfs.append(df[cols_to_keep])
            del df
        s2cross_read += time.time() - t

        if not dfs:
            continue

        t = time.time()
        daily = dfs[0].copy()
        daily["date"] = pd.to_datetime(daily["date"])
        for part in dfs[1:]:
            part_cols = [c for c in part.columns if c not in daily.columns]
            if "date" in part.columns and "symbol" in part.columns:
                right = part[["date", "symbol"] + part_cols].copy()
                right["date"] = pd.to_datetime(right["date"])
                daily = daily.merge(right, on=["date", "symbol"], how="outer")
            del part
        del dfs

        date_symbols = list(daily["symbol"].values)
        df_columns = {
            c: daily[c].values for c in daily.columns if c not in ("date", "symbol")
        }
        del daily
        s2cross_merge += time.time() - t

        if len(date_symbols) < min_stocks:
            continue

        t = time.time()
        new_columns: dict[str, pd.Series] = {}
        seen_transforms: set[int] = set()
        for factor in cross_factors:
            deps = factor.depends_on or []
            if deps and not all(d in df_columns for d in deps):
                continue
            try:
                transform_fn = factor.cs_transform
                if hasattr(transform_fn, "__func__"):
                    transform_fn = transform_fn.__func__
                transform_key = id(transform_fn)
                if transform_key in seen_transforms:
                    continue
                seen_transforms.add(transform_key)
                result_cols = transform_fn(
                    date, date_symbols, df_columns, data_source=data_source
                )
                if result_cols:
                    new_columns.update(result_cols)
            except Exception:
                logger.exception(
                    "[%s] CrossSectionalFactor %s failed", date, factor.name
                )
        gc.collect()
        s2cross_transform += time.time() - t

        if not new_columns:
            continue

        t = time.time()
        df_new = pd.DataFrame({"date": date, "symbol": date_symbols})
        for col_name, series in new_columns.items():
            df_new[col_name] = series.values

        cross_path = os.path.join(date_dir, "factors_cross_sectional.parquet")
        if os.path.exists(cross_path):
            try:
                existing = pd.read_parquet(cross_path)
            except Exception:
                existing = None
            if existing is not None and not existing.empty:
                existing["date"] = existing["date"].astype(str)
                df_new["date"] = df_new["date"].astype(str)
                merged = existing.merge(
                    df_new, on=["date", "symbol"], how="outer", suffixes=("", "_cs")
                )
                for col_name in new_columns:
                    cs_col = col_name + "_cs"
                    if cs_col in merged.columns:
                        merged[col_name] = merged[cs_col].fillna(merged[col_name])
                        merged = merged.drop(columns=[cs_col])
                df_new = merged
        df_new = normalize_for_storage(
            df_new,
            schema=FACTOR_BASE_SCHEMA,
            primary_key=["symbol", "date"],
            preserve_extra=True,
        )
        df_new.to_parquet(cross_path, index=False)
        gc.collect()
        s2cross_write += time.time() - t

        transformed_count += len(new_columns)

    result.phase_timings["stage2_cross_sectional/read"] = s2cross_read
    result.phase_timings["stage2_cross_sectional/merge"] = s2cross_merge
    result.phase_timings["stage2_cross_sectional/transform"] = s2cross_transform
    result.phase_timings["stage2_cross_sectional/write"] = s2cross_write

    if transformed_count:
        logger.info(
            "Phase cross: %d columns transformed across %d dates",
            transformed_count,
            len(dates),
        )
    else:
        logger.info("Phase cross: no transforms applied")


def _phase_cross_sectional_barra(
    config: BatchConfig,
    dates: list[str],
    result: BatchResult,
    output_dir: str,
) -> None:
    """横截面因子（非 CrossSectionalFactor）：cube_of_size, non_linear_size 等。

    这些因子设了 cross_sectional=True 但不属于 CrossSectionalFactor，
    它们有独立的 compute_batch 实现，从底层数据源取数据做全截面计算。
    """
    from ..factors import FactorRegistry
    from ..factors.base import CrossSectionalFactor

    barra_factors = []
    for name in FactorRegistry.list_factors():
        f = FactorRegistry.get(name)
        if not isinstance(f, CrossSectionalFactor) and getattr(
            f, "cross_sectional", False
        ):
            barra_factors.append(f)

    if not barra_factors:
        return

    logger.info(
        "Phase cross barra: %d factors over %d dates (factors: %s)",
        len(barra_factors),
        len(dates),
        ", ".join(f.name for f in barra_factors),
    )

    min_stocks = 30

    for date in dates:
        date_dir = os.path.join(output_dir, date[:4], date)
        if not os.path.isdir(date_dir):
            continue

        symbols: set[str] = set()
        for p in sorted(os.listdir(date_dir)):
            if not p.endswith(".parquet"):
                continue
            try:
                df = pd.read_parquet(os.path.join(date_dir, p), columns=["symbol"])
                symbols.update(df["symbol"].dropna().unique())
            except Exception:
                continue
        if len(symbols) < min_stocks:
            continue
        symbol_list = sorted(symbols)

        for factor in barra_factors:
            factor_name = factor.name
            try:
                factor_df = factor.compute_batch(symbols=symbol_list, end_date=date)
                if factor_df.empty:
                    continue
                row_values = factor_df.iloc[0]
                valid_mask = row_values.notna()
                if valid_mask.sum() == 0:
                    continue
                valid_symbols = row_values.index[valid_mask].tolist()
                valid_vals = row_values[valid_mask].to_numpy()
                df_out = pd.DataFrame(
                    {
                        "date": date,
                        "symbol": valid_symbols,
                        factor_name: valid_vals,
                    }
                )

                file_name = (
                    f"factors_{factor.category}.parquet"
                    if factor.category != "factors"
                    else "factors.parquet"
                )
                file_path = os.path.join(date_dir, file_name)
                _write_factor_result(df_out, file_path)
            except Exception:
                logger.exception(
                    "[%s] Standalone cross-sectional factor %s failed",
                    date,
                    factor_name,
                )


# ═══════════════════════════════════════════════════════════════
# Phase 5: 后处理
# ═══════════════════════════════════════════════════════════════


def _apply_postprocess(
    config: BatchConfig,
    dates: list[str],
    output_dir: str,
    result: BatchResult,
) -> None:
    """后处理：winsorize / demean"""
    pp = config.postprocess
    if not pp:
        return

    def factor_cols(df):
        return [c for c in df.columns if c not in ("date", "symbol")]

    s2post_read = 0.0
    s2post_compute = 0.0
    s2post_write = 0.0

    for i, date in enumerate(dates):
        t_date = time.time()
        file_count = 0

        import glob as _glob

        date_dir = os.path.join(output_dir, date[:4], date)
        if not os.path.isdir(date_dir):
            logger.info("Phase 5: %s skipped (no dir) [%d/%d]", date, i + 1, len(dates))
            continue
        for parquet_file in _glob.glob(os.path.join(date_dir, "*.parquet")):
            try:
                t = time.time()
                df = pd.read_parquet(parquet_file)
                s2post_read += time.time() - t
                if df.empty:
                    continue

                t = time.time()
                if pp.get("winsorize"):
                    for col in factor_cols(df):
                        lo, hi = df[col].quantile(0.01), df[col].quantile(0.99)
                        df[col] = df[col].clip(lo, hi)
                if pp.get("demean"):
                    for col in factor_cols(df):
                        df[col] = df[col] - df[col].mean()
                s2post_compute += time.time() - t

                t = time.time()
                df = normalize_for_storage(
                    df,
                    schema=FACTOR_BASE_SCHEMA,
                    primary_key=["symbol", "date"],
                    preserve_extra=True,
                )
                df.to_parquet(parquet_file, index=False)
                s2post_write += time.time() - t
                file_count += 1
            except Exception as e:
                logger.warning(
                    "Phase 5: %s postprocess failed for %s: %s",
                    date,
                    parquet_file,
                    e,
                )
        logger.info(
            "Phase 5: %s done (%d files, %.1fs) [%d/%d]",
            date,
            file_count,
            time.time() - t_date,
            i + 1,
            len(dates),
        )

    result.phase_timings["stage2_postprocess/read"] = s2post_read
    result.phase_timings["stage2_postprocess/compute"] = s2post_compute
    result.phase_timings["stage2_postprocess/write"] = s2post_write
    logger.info("Phase 5 done: postprocess applied")


def _get_peak_memory_mb() -> float:
    """获取进程峰值内存（MB）"""
    try:
        import platform
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return rss / (1024 * 1024) if platform.system() == "Darwin" else rss / 1024
    except Exception:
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
    except Exception:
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
                if (
                    col_meta.statistics.null_count is not None
                    and col_meta.statistics.null_count < col_meta.num_values
                ):
                    all_nan = False
                    break
            if all_nan:
                nan_cols.add(c)
        for c in nan_cols:
            logger.debug("[%s] Column '%s' is all-null", date, c)
        return nan_cols
    except Exception:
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
        except Exception as e:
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
            except Exception as e:
                logger.error(
                    "[%s] Merge failed for %s: %s. Falling back to new data only.",
                    date, category, e,
                )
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
    """按列级别检查已有数据，只返回尚未计算的因子。

    委托 _get_existing_cols（基于 Parquet metadata statistics），
    避免重读数据采样导致的脆弱 NaN 检测和文件损坏时跳过全量计算的风险。
    """
    existing_cols, _, _ = _get_existing_cols(date, output_dir, exclude_nan=True)
    return [f for f in factors if f not in existing_cols]


# ═══════════════════════════════════════════════════════════════
# 写入工具
# ═══════════════════════════════════════════════════════════════


def _write_factors(
    df: pd.DataFrame,
    date: str,
    category: str,
    result: BatchResult | None,
    output_dir: str | None = None,
) -> None:
    """将因子 DataFrame 写入 parquet 文件。"""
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
        _write_factor_result(df, file_path)
        if result:
            result.rows_written += len(df)


def _write_factors_merge(
    df: pd.DataFrame,
    date: str,
    category: str,
    result: BatchResult | None,
    output_dir: str | None = None,
) -> None:
    """将因子 DataFrame 写入 parquet 文件，与已有数据合并。

    与 _write_factors 的区别：如果目标文件已存在且有不在 df 中的列，
    先读取已有数据 merge 进去再写入，避免增量模式下覆写丢列。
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
        write_df = df
        if os.path.exists(file_path):
            try:
                import pyarrow.parquet as pq

                existing_cols = set(pq.ParquetFile(file_path).schema.names)
                new_cols = set(df.columns) - {"date", "symbol"}
                other_cols = existing_cols - new_cols - {"date", "symbol"}

                if other_cols:
                    existing = pd.read_parquet(file_path)
                    if "date" in existing.columns:
                        existing["date"] = existing["date"].astype(str)
                    # Normalize symbol case to avoid duplicate rows from case mismatch
                    if "symbol" in existing.columns:
                        existing["symbol"] = existing["symbol"].astype(str).str.lower()
                    if "symbol" in df.columns:
                        df["symbol"] = df["symbol"].astype(str).str.lower()
                    merged = existing.merge(
                        df,
                        on=["date", "symbol"],
                        how="outer",
                        suffixes=("", "_new"),
                    )
                    if not isinstance(merged, pd.DataFrame):
                        try:
                            merged = merged.to_frame().T
                        except (AttributeError, ValueError):
                            pass

                    if isinstance(merged, pd.DataFrame):
                        merged = merged.drop_duplicates(
                            subset=["date", "symbol"], keep="last"
                        ).reset_index(drop=True)
                        write_df = merged
                        for col in new_cols:
                            new_col = col + "_new"
                            if new_col in write_df.columns and col in write_df.columns:
                                mask = write_df[new_col].notna()
                                mask = mask.reindex(write_df.index, fill_value=False)
                                write_df.loc[mask, col] = write_df.loc[mask, new_col]
                                write_df = write_df.drop(columns=[new_col])
            except Exception as e:
                logger.error(
                    "[%s] Merge failed for %s: %s. Falling back to new data only.",
                    date, category, e,
                )

        _write_factor_result(write_df, file_path)
        if result:
            result.rows_written += len(df)


def _phase6_backfill(dates: list[str], output_dir: str) -> None:
    """Phase 6: 慢变因子自动回填 — 跨日期值传播。

    对 BACKFILL_CATEGORIES 中定义的季报/年报驱动型因子，
    按 symbol + date 排序后做 ffill + bfill，将新发布的报告值
    传播到历史空白日期。
    """
    from .backfill import backfill_slow_factors

    backfill_slow_factors(dates, output_dir)


# 实际数据是 Hive 分区格式：daily/stock_daily/date=YYYY-MM-DD/data.parquet
_cfg.DEFAULT_DATA_DIR = str(CACHE_DIR / "market_data" / "daily" / "stock_daily")
_cfg.DEFAULT_OUTPUT_DIR = str(FACTOR_CACHE_DIR)
