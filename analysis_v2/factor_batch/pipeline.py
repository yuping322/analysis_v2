"""因子批量计算主流水线

提供 run() 作为统一入口。按业务逻辑分三个阶段：

- Stage 1: 数据准备 (_prepare_data) — 校验、交易日解析、因子分类、损坏探测
- Stage 2: 因子计算 (_compute_all_factors) — Phase 0 (file_groups) →
   raw → cross → post
- Stage 3: 写入 (_write_output) — 归一化、去重、写盘、NaN 检测

从本模块拆分为 _audit.py / _phase_compute.py / _phase_write.py 三个子模块。
本模块保留调度逻辑 + 向后兼容的 re-export。
"""

from __future__ import annotations

import contextlib
import gc
import logging
import threading
import time

import pandas as pd

from . import config as _cfg
from ._audit import (
    _detect_nan_columns as _detect_nan_columns,
)
from ._audit import (
    _get_peak_memory_mb,
    _log_memory,
)
from ._audit import (
    _write_audit_log as _write_audit_log,
)
from ._phase_compute import (
    _check_memory_available as _check_memory_available,
)
from ._phase_compute import (
    _estimate_budget_mb as _estimate_budget_mb,
)
from ._phase_compute import (
    _extract_date_from_panels as _extract_date_from_panels,
)
from ._phase_compute import (
    _is_backfill_category as _is_backfill_category,
)
from ._phase_compute import (
    _merge_results as _merge_results,
)
from ._phase_compute import (
    _phase2_individual,
    _phase_cross_sectional,
    _phase_cross_sectional_barra,
    _phase_raw,
)
from ._phase_compute import (
    _phase2_multi_date as _phase2_multi_date,
)
from ._phase_compute import (
    _write_multi_date_slices as _write_multi_date_slices,
)
from ._phase_write import (
    _apply_postprocess,
    _get_existing_cols,
    _phase4_normalize_write,
    _phase6_backfill,
)
from ._phase_write import (
    _filter_existing_factors as _filter_existing_factors,
)
from ._phase_write import (
    _write_factor_result as _write_factor_result,
)
from ._phase_write import (
    _write_factors_merge as _write_factors_merge,
)
from ._pipeline_helpers import filter_valid_symbols
from .config import classify_factors
from .data import DEFAULT_DATA_DIR as _DEFAULT_DATA_DIR
from .data_normalize import resolve_trading_dates
from .types import BatchConfig, BatchResult

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════
# 流水线上下文
# ═══════════════════════════════════════════════════════════════


class _PipelineCtx:
    """流水线上下文：Stage 1 产出，Stage 2/3 消费。"""

    __slots__ = (
        "config",
        "dates",
        "file_groups",
        "output_dir",
        "processed_dates",
    )

    def __init__(
        self,
        config: BatchConfig,
        dates: list[str],
        output_dir: str,
        file_groups: dict[str, list[str]],
    ) -> None:
        self.config = config
        self.dates = dates
        self.output_dir = output_dir
        self.file_groups = file_groups
        self.processed_dates: set[str] = set()


# ═══════════════════════════════════════════════════════════════
# 缓存释放
# ═══════════════════════════════════════════════════════════════


def _try_release_session_caches() -> None:
    """Release SessionDataSource & fin_cache after heavy compute phases.

    Called after Phase post (before Stage 3 write) to free peak memory.
    Uses public API (release_daily_caches + close) instead of private attrs.
    """
    try:
        from ..data.context import DataSourceContext
        from ..data.session_cache import SessionDataSource

        ds = DataSourceContext.get_data_source()
        if isinstance(ds, SessionDataSource):
            ds.release_daily_caches()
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
    """Release daily/valuation caches from SessionDataSource."""
    try:
        from ..data.context import DataSourceContext
        from ..data.session_cache import SessionDataSource

        ds = DataSourceContext.get_data_source()
        if isinstance(ds, SessionDataSource):
            ds.release_daily_caches()
            logger.info("Released daily/valuation caches")
    except Exception as e:
        logger.debug("Daily cache release skipped: %s", e)


# ═══════════════════════════════════════════════════════════════
# 入口
# ═══════════════════════════════════════════════════════════════


def run(config: BatchConfig) -> BatchResult:
    """统一入口。自动识别单日/批量模式。"""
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

    data_dir = str(config.data_dir or _DEFAULT_DATA_DIR)
    output_dir = str(config.output_dir or _cfg.DEFAULT_OUTPUT_DIR)

    # 交易日
    t = time.time()
    dates = resolve_trading_dates(data_dir, config.start_date, config.end_date)
    if not dates:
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

    before_calendar = list(dates)
    unresolved_dates = _resolve_trading_days_batch(dates)
    dates = sorted(set(unresolved_dates))

    # 日历过滤之后必须再查一次空。
    #
    # 2026-08-14 修：上面 `resolve_trading_dates`（扫已落盘行情推日期）有空
    # 检查，但 `_resolve_trading_days_batch`（拿 trading_calendar 表再过滤一遍）
    # 之后没有——日历表落后于行情表时，这里会把全部日期滤成空，然后一路带到
    # `_phase_compute._phase2_multi_date` 的 `dates[0]` 抛 IndexError。
    # 实测：行情有 2026-08-10~12，而 trading_calendar 只到 2026-08-07，
    # 报出来的是 `IndexError: list index out of range`，完全看不出是数据缺口。
    if not dates:
        cal_hint = ""
        with contextlib.suppress(Exception):  # 只为补一句提示，取不到就算了
            from ..data.context import DataSourceContext

            ds = DataSourceContext.get_data_source()
            cal = ds.get_trading_calendar() if ds is not None else None
            if cal is not None and len(cal):
                cal_hint = f"，本地 trading_calendar 最新只到 {max(cal).date()}"
        logger.error(
            "行情里有 %d 个日期（%s ~ %s），但都不在交易日历里%s。"
            "请先同步 trading_calendar：analysis-v2 data sync --tables trading_calendar",
            len(before_calendar),
            before_calendar[0],
            before_calendar[-1],
            cal_hint,
        )
        result.status = "error"
        result.dates_total = 0
        return None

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

    # ── Release daily caches early (panel construction done, no longer needed) ──
    _release_daily_caches()
    gc.collect()
    _log_memory("after_daily_caches_released")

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

    try:
        from ._audit import _audit_coverage

        _audit_coverage(ctx.dates, ctx.file_groups, ctx.output_dir, result)
    except Exception:
        logger.exception("Coverage audit failed (non-fatal)")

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


# ═══════════════════════════════════════════════════════════════
# 配置校验
# ═══════════════════════════════════════════════════════════════


def _load_default_symbols() -> list[str]:
    """从 all_symbols.txt 加载默认股票池。"""
    try:
        from analysis_v2.core.config import ALL_SYMBOLS_FILE

        with open(ALL_SYMBOLS_FILE) as f:
            return [
                line.strip() for line in f if line.strip() and not line.startswith("#")
            ]
    except Exception:
        return ["000001.SZ", "002415.SZ", "002594.SZ"]


def _validate_config(config: BatchConfig) -> None:
    """验证配置参数。"""
    if config.symbols is None:
        config.symbols = _load_default_symbols()
    if not config.symbols:
        msg = "symbols must not be empty"
        raise ValueError(msg)
    if not config.start_date or not config.end_date:
        msg = "start_date and end_date are required"
        raise ValueError(msg)
    if config.start_date > config.end_date:
        raise ValueError(f"start_date {config.start_date} > end_date {config.end_date}")

    data_dir = str(config.data_dir or _DEFAULT_DATA_DIR)
    valid = filter_valid_symbols(config.symbols, data_dir)
    total_requested = len(config.symbols)
    if not valid:
        msg = "No valid symbols found in market data cache"
        raise ValueError(msg)
    if len(valid) < total_requested:
        filter_ratio = 1.0 - len(valid) / total_requested
        if filter_ratio >= 0.90:
            logger.critical(
                "Filtered %d/%d invalid symbols (%.0f%%): %d remain "
                "- possible data format issue "
                "(e.g. stock_daily not in Hive-partitioned format)",
                total_requested - len(valid),
                total_requested,
                filter_ratio * 100,
                len(valid),
            )
        elif filter_ratio >= 0.50:
            logger.warning(
                "Filtered %d/%d invalid symbols (%.0f%%): %d remain",
                total_requested - len(valid),
                total_requested,
                filter_ratio * 100,
                len(valid),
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
        from ..data.context import DataSourceContext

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
    """Batch resolve: fetch calendar once, map all dates via O(1) lookup.

    始终对结果再过一遍 weekday filter，因为某些 calendar 源
    （如 SessionDataSource 缓存）会混入周六/周日。
    """
    try:
        from ..data.context import DataSourceContext

        ds = DataSourceContext.get_data_source()
        if ds is None:
            return _filter_weekends(dates)
        cal = ds.get_trading_calendar()
        if cal is None or len(cal) == 0:
            return _filter_weekends(dates)
        cal_strs = set(str(d.date()) for d in cal)
        # Defensive: 再过一遍 weekday filter 以兜底坏 calendar
        return _filter_weekends([d for d in dates if d in cal_strs])
    except Exception as e:
        logger.warning(
            "resolve_trading_days_batch failed: %s, falling back to weekday filter",
            e,
        )
        return _filter_weekends(dates)


def _filter_weekends(dates: list[str]) -> list[str]:
    """Drop Saturday/Sunday dates as minimum safety (calendar unavailable)."""
    return [d for d in dates if pd.Timestamp(d).weekday() < 5]


def _resolve_factors(config: BatchConfig) -> list[str]:
    """解析最终因子列表。

    如果 config.factors 未指定，则从 FactorRegistry 获取全量因子。
    如果 config.categories 指定，只保留匹配的因子。
    """
    from ..factors import FactorRegistry

    factors = (
        list(config.factors)
        if config.factors
        else FactorRegistry.list_factors(status="active")
    )
    exclude = set(config.exclude_categories or ())
    if config.categories:
        exclude -= set(config.categories)
    factors = [f for f in factors if _get_category(f) not in exclude]

    if config.categories:
        cat_set = set(config.categories)
        factors = [f for f in factors if _get_category(f) in cat_set]

    # 跳过指定因子（skip_factors）
    if config.skip_factors:
        filtered = [f for f in factors if f not in config.skip_factors]
        skipped = len(factors) - len(filtered)
        if skipped:
            logger.info("skip_factors excluded %d factors", skipped)
        factors = filtered

    if config.exclude_factors:
        excluded = set(config.exclude_factors)
        filtered = [f for f in factors if f not in excluded]
        skipped = len(factors) - len(filtered)
        if skipped:
            logger.info("exclude_factors excluded %d factors", skipped)
        factors = filtered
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
