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
from concurrent.futures import (
    FIRST_COMPLETED,
    ThreadPoolExecutor,
)
from concurrent.futures import (
    wait as fut_wait,
)
from dataclasses import dataclass, field

import pandas as pd

from . import config as _cfg
from .config import classify_factors
from .data_normalize import (
    normalize_factors_cross_sectional,
    normalize_output,
    resolve_trading_dates,
)
from .types import BatchConfig, BatchResult


# ═══════════════════════════════════════════════════════════════
# 内存结果缓存：消除中间阶段的磁盘读写
# ═══════════════════════════════════════════════════════════════


class _PhaseResultCache:
    """线程安全的中间结果内存缓存。

    Key = (date: str, category: str), Value = pd.DataFrame。
    Phase 0/raw/cross/post 间通过此缓存传递数据，仅在 Stage 3 最后一次写盘。
    """

    def __init__(self, output_dir: str):
        self._cache: dict[tuple[str, str], pd.DataFrame] = {}
        self._lock = threading.Lock()
        self._output_dir = output_dir

    def put(self, date: str, category: str, df: pd.DataFrame) -> None:
        with self._lock:
            self._cache[(date, category)] = df

    def get(self, date: str, category: str) -> pd.DataFrame | None:
        with self._lock:
            return self._cache.get((date, category))

    def get_all_for_date(self, date: str) -> list[tuple[str, pd.DataFrame]]:
        with self._lock:
            return [
                (k[1], v)
                for k, v in self._cache.items()
                if k[0] == date and v is not None and not v.empty
            ]

    def has(self, date: str, category: str) -> bool:
        with self._lock:
            return (date, category) in self._cache

    def pop(self, date: str, category: str) -> pd.DataFrame | None:
        with self._lock:
            return self._cache.pop((date, category), None)

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()


def _preload_cache(cache: _PhaseResultCache, dates: list[str], output_dir: str) -> None:
    """启动时预加载已有 parquet 数据到内存缓存，支持增量续跑。"""
    import glob as _glob

    for date in dates:
        date_dir = os.path.join(output_dir, date[:4], date)
        if not os.path.isdir(date_dir):
            continue
        for parquet_file in sorted(_glob.glob(os.path.join(date_dir, "*.parquet"))):
            try:
                fname = os.path.basename(parquet_file)
                if fname == "factors.parquet":
                    category = "factors"
                elif fname.startswith("factors_") and fname.endswith(".parquet"):
                    category = fname[len("factors_") : -len(".parquet")]
                else:
                    continue
                df = pd.read_parquet(parquet_file)
                if not df.empty:
                    cache.put(date, category, df)
            except Exception:
                continue
    count = len(cache._cache) if hasattr(cache, "_cache") else 0
    logger.info("Preloaded %d date-category entries from disk", count)


def _has_existing_data(
    date: str, category: str, file_path: str, cache: _PhaseResultCache | None
) -> bool:
    if cache is not None and cache.has(date, category):
        return True
    return os.path.exists(file_path)


def _read_existing_df(
    date: str, category: str, file_path: str, cache: _PhaseResultCache | None
) -> pd.DataFrame | None:
    if cache is not None:
        df = cache.get(date, category)
        if df is not None:
            return df
    if os.path.exists(file_path):
        return pd.read_parquet(file_path)
    return None


def _write_factor_result(
    df: pd.DataFrame,
    file_path: str,
    cache: _PhaseResultCache | None,
    date: str,
    category: str,
) -> None:
    if cache is not None:
        cache.put(date, category, df)
        return
    df.to_parquet(file_path, index=False)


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
    cache: _PhaseResultCache | None = None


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
    cache = ctx.cache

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
        cache=cache,
    )
    phase2_elapsed = time.time() - t2
    result.phase_timings["stage2_file_groups"] = phase2_elapsed
    logger.info("Phase 0 file groups done: %.1fs", phase2_elapsed)
    gc.collect()

    # ── Phase raw: raw_ 数据展开 ──
    t3 = time.time()
    _phase_raw(ctx.config, ctx.dates, result, ctx.output_dir, cache=cache)
    phase3_elapsed = time.time() - t3
    result.phase_timings["stage2_raw"] = phase3_elapsed
    logger.info("Phase raw done: %.1fs", phase3_elapsed)
    gc.collect()

    # ── Phase cross: 横截面变换（通过 CrossSectionalFactor 注册表发现）──
    t_cs = time.time()
    _phase_cross_sectional(ctx.config, ctx.dates, result, ctx.output_dir, cache=cache)
    cs_elapsed = time.time() - t_cs
    result.phase_timings["stage2_cross_sectional"] = cs_elapsed
    logger.info("Phase cross done: %.1fs", cs_elapsed)

    # ── Phase post: 后处理（winsorize/demean）— 归一化之前 ──
    t5 = time.time()
    if ctx.config.postprocess:
        _apply_postprocess(ctx.config, ctx.dates, ctx.output_dir, result, cache=cache)
    phase5_elapsed = time.time() - t5
    result.phase_timings["stage2_postprocess"] = phase5_elapsed
    logger.info("Phase post done: %.1fs", phase5_elapsed)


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
        cache=ctx.cache,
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

    # 创建内存缓存，预加载已有数据（支持增量续跑）
    cache = _PhaseResultCache(ctx.output_dir)
    _preload_cache(cache, ctx.dates, ctx.output_dir)
    ctx.cache = cache

    try:
        _compute_all_factors(ctx, result)
        _write_output(ctx, result)
    finally:
        cache.clear()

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
    valid = _filter_valid_symbols(config.symbols, data_dir)
    if not valid:
        raise ValueError("No valid symbols found in market data cache")
    if len(valid) < len(config.symbols):
        logger.info(
            "Filtered %d invalid symbols: %d remain",
            len(config.symbols) - len(valid),
            len(valid),
        )
        config.symbols = list(valid)


def _filter_valid_symbols(symbols: list[str], data_dir: str) -> list[str]:
    """检查哪些 symbol 在 market_data 缓存中存在，过滤无效 symbol。"""
    import glob

    parquet_files = glob.glob(os.path.join(data_dir, "**/data.parquet"), recursive=True)
    if not parquet_files:
        return symbols  # 无法验证时放行

    import duckdb

    con = duckdb.connect(":memory:")
    try:
        result = con.execute(
            f"""
            SELECT DISTINCT symbol
            FROM read_parquet({data_dir + "/**/data.parquet"!r}, union_by_name=true, hive_partitioning=true)
            WHERE symbol IN ({", ".join(repr(s) for s in symbols)})
            """
        ).fetchall()
        valid = {str(row[0]) for row in result}
        return [s for s in symbols if s in valid]
    except Exception:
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
    except Exception:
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
    cache: _PhaseResultCache | None = None,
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

    # 按 慢组优先 排序（慢组无依赖关系，仅为保持行为稳定）
    ordered_fg: dict[str, list[str]] = {}
    for fg_name in sorted(slow_groups):
        if fg_name in file_groups:
            ordered_fg[fg_name] = file_groups[fg_name]
    for fg_name, fg_factors in file_groups.items():
        if fg_name not in slow_groups:
            ordered_fg[fg_name] = fg_factors

    total_groups = len(ordered_fg)
    for fg_idx, (fg_name, fg_factors) in enumerate(ordered_fg.items(), 1):
        logger.info(
            "[%d/%d] computing file group '%s' (%d factors, %d dates, %d workers)%s",
            fg_idx,
            total_groups,
            fg_name,
            len(fg_factors),
            len(dates),
            config.workers,
            " [backfill]" if fg_name in slow_groups else "",
        )
        fg_start = time.time()

        is_slow = fg_name in slow_groups

        fg_ok, fg_fail = _phase2_multi_date(
            config,
            fg_factors,
            fg_name,
            dates,
            result,
            output_dir,
            processed_dates,
            backfill=is_slow,
            cache=cache,
        )

        elapsed = time.time() - fg_start
        logger.info(
            "[%d/%d] file group '%s' done: %d ok, %d fail, %.1fs",
            fg_idx,
            total_groups,
            fg_name,
            fg_ok,
            fg_fail,
            elapsed,
        )
        result.category_results.append(
            {
                "category": fg_name,
                "dates": len(dates),
                "ok": fg_ok,
                "fail": fg_fail,
                "elapsed": round(elapsed, 1),
            }
        )
        gc.collect()


def _phase2_multi_date(
    config: BatchConfig,
    fg_factors: list[str],
    fg_name: str,
    dates: list[str],
    result: BatchResult,
    output_dir: str,
    processed_dates: set[str],
    backfill: bool = False,
    cache: _PhaseResultCache | None = None,
) -> tuple[int, int]:
    """正常模式：按 chunk_days 分块计算，每块独立 compute → ffill → write → free。

    避免一次性 compute 全日期区间导致 results dict 内存峰值过高。
    """
    from ..factors import FactorRegistry

    chunk_size = max(config.chunk_days or 20, 1)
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
                )
            else:
                res = FactorRegistry.compute_factors_batch(
                    sub_factors,
                    config.symbols,
                    start_date=chunk_start,
                    end_date=chunk_end,
                )
            compute_elapsed = time.time() - t
            s2_compute += compute_elapsed
            non_empty = sum(1 for v in res.values() if v is not None and not v.empty)
            logger.info(
                "  [%s] chunk %d/%d batch %d/%d: %d/%d results, %.1fs (%s – %s)",
                fg_name,
                chunk_idx // chunk_size + 1,
                (len(dates) + chunk_size - 1) // chunk_size,
                batch_idx,
                num_batches,
                non_empty,
                len(sub_factors),
                compute_elapsed,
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

            t = time.time()
            sub_ok, sub_fail = _write_multi_date_slices(
                res,
                sub_factors,
                fg_name,
                chunk_dates,
                config,
                result,
                output_dir,
                processed_dates,
                cache=cache,
            )
            s2_write += time.time() - t
            ok += sub_ok
            fail += sub_fail

            # Free sub-batch results immediately to keep memory low
            del res
            gc.collect()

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
    factors: list[str],
    fg_name: str,
    dates: list[str],
    config: BatchConfig,
    result: BatchResult,
    output_dir: str,
    processed_dates: set[str],
    cache: _PhaseResultCache | None = None,
) -> tuple[int, int]:
    """从多日面板按日期切片，并发写入 parquet 或内存缓存。"""
    ok, fail = 0, 0
    total = len(dates)
    workers = min(config.workers or 4, 8)
    _log_interval = max(total // 5, 1)

    def _slice_one_date(date: str):
        factors_to_compute = _filter_existing_factors(
            factors, date, fg_name, output_dir, cache=cache
        )
        if not factors_to_compute:
            logger.info("  [%s] %s skipped (all exist)", fg_name, date)
            return date, "ok", None

        filtered_res = {
            n: p
            for n, p in all_res.items()
            if n in factors_to_compute and p is not None and not p.empty
        }
        if not filtered_res:
            return date, "ok", None

        merged = _extract_date_from_panels(filtered_res, str(date), config.symbols)
        if merged.empty:
            return date, "ok", None

        _write_factors(
            merged,
            date,
            fg_name,
            config.force,
            result,
            output_dir,
            cache=cache,
        )
        return date, "ok", None

    _write_timeout = 120

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures_map = {ex.submit(_slice_one_date, d): d for d in dates}
        pending = set(futures_map)
        processed = 0
        while pending:
            done, pending = fut_wait(
                pending, timeout=_write_timeout, return_when=FIRST_COMPLETED
            )
            if not done:
                stuck_dates = [futures_map[f] for f in pending]
                logger.error(
                    "  [%s] %d/%d dates TIMEOUT after %ds: %s",
                    fg_name,
                    len(pending),
                    total,
                    _write_timeout,
                    stuck_dates[:10] if len(stuck_dates) > 10 else stuck_dates,
                )
                for f in pending:
                    f.cancel()
                fail += len(pending)
                result.errors.append(
                    f"[Phase 2] {fg_name} TIMEOUT: {len(pending)} dates lost"
                )
                result.dates_failed += len(pending)
                break
            for future in done:
                date, status, err = future.result()
                processed += 1
                if status == "ok":
                    ok += 1
                    processed_dates.add(date)
                else:
                    fail += 1
                    result.errors.append(f"[Phase 2] {fg_name} {date}: {err}")
                    result.dates_failed += 1
                if processed % _log_interval == 0 or processed == total:
                    logger.info(
                        "  [%s] write progress: %d/%d dates (ok=%d fail=%d)",
                        fg_name,
                        processed,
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
        long_df = panel.stack(dropna=False).reset_index()
        long_df.columns = ["date", "symbol", factor_name]
        # 统一 date 列为字符串类型，避免 merge 时 datetime64 vs object 冲突
        long_df["date"] = (
            pd.to_datetime(long_df["date"], errors="coerce")
            .dt.strftime("%Y-%m-%d")
            .fillna(date_str)
        )
        # 只保留请求的 symbol
        long_df = long_df[long_df["symbol"].isin(symbols)]
        # 去重：某些因子（如 regime）在 index.astype(str) 匹配时可能产生
        # 重复的 (date, symbol) 对，outer merge 会指数级膨胀行数
        long_df = long_df.drop_duplicates(subset=["date", "symbol"])
        if long_df.empty:
            continue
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


def _extract_date_from_panels(
    results: dict[str, pd.DataFrame],
    date_str: str,
    symbols: list[str],
) -> pd.DataFrame:
    """从已 ffill/bfill 的多日面板提取单日期，merge 为长格式 DataFrame。

    输入: {factor_name: DataFrame(index=Date, columns=Symbols)} (已 ffill/bfill)
    输出: DataFrame(date, symbol, factor1, factor2, ...)
    """
    frames: list[pd.DataFrame] = []
    for factor_name, panel in results.items():
        if panel is None or panel.empty:
            continue
        idx_str = panel.index.astype(str)
        if date_str in idx_str.values:
            row = panel.loc[idx_str == date_str]
        else:
            row = panel.iloc[-1:]
        long_df = row.stack(dropna=False).reset_index()
        long_df.columns = ["date", "symbol", factor_name]
        long_df["date"] = date_str
        long_df = long_df[long_df["symbol"].isin(symbols)]
        # 去重：多行匹配同一日期时产生重复 (date, symbol) 对
        long_df = long_df.drop_duplicates(subset=["date", "symbol"])
        if long_df.empty:
            continue
        frames.append(long_df)

    if not frames:
        if symbols:
            return pd.DataFrame({"date": [date_str] * len(symbols), "symbol": symbols})
        return pd.DataFrame()

    if len(frames) == 1:
        return frames[0]
    result_df = frames[0]
    for f in frames[1:]:
        result_df = result_df.merge(f, on=["date", "symbol"], how="outer")
    return result_df


# ═══════════════════════════════════════════════════════════════
# Phase 3: raw_ 展开 + 表达式因子
# ═══════════════════════════════════════════════════════════════


def _phase_raw(
    config: BatchConfig,
    dates: list[str],
    result: BatchResult,
    output_dir: str,
    cache: _PhaseResultCache | None = None,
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
            _write_factors(
                raw_df,
                date,
                "raw",
                force=False,
                result=None,
                output_dir=output_dir,
                cache=cache,
            )
            s2raw_write += time.time() - t
    finally:
        if restore:
            DataSourceContext.set_data_source(current_ds)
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
    cache: _PhaseResultCache | None = None,
) -> None:
    """Phase 4: 从缓存读取 → 归一化 → 写盘（唯一写盘点）。"""
    s3_read = 0.0
    s3_normalize = 0.0
    s3_write = 0.0
    s3_nan_detect = 0.0

    for i, date in enumerate(dates):
        t_date = time.time()
        date_dir = os.path.join(output_dir, date[:4], date)
        file_count = 0

        if cache is not None:
            entries: list = list(cache.get_all_for_date(date))
        else:
            import glob

            if not os.path.isdir(date_dir):
                logger.info(
                    "Phase 4: %s skipped (no dir) [%d/%d]", date, i + 1, len(dates)
                )
                continue
            entries = [
                (p, pd.read_parquet(p))
                for p in glob.glob(os.path.join(date_dir, "*.parquet"))
            ]

        for path_or_category, df in entries:
            try:
                t = time.time()
                s3_read += time.time() - t
                if "date" not in df.columns or "symbol" not in df.columns:
                    continue

                # 构造写入路径
                if cache is not None:
                    file_name = (
                        f"factors_{path_or_category}.parquet"
                        if path_or_category != "factors"
                        else "factors.parquet"
                    )
                    parquet_file = os.path.join(date_dir, file_name)
                else:
                    parquet_file = str(path_or_category)

                t = time.time()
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
                    removed = len(normalized.columns) - len(dedup_cols)
                    normalized = normalized.loc[:, dedup_cols]
                    logger.debug(
                        "[%s] Deduplicated %d alias columns",
                        date,
                        removed,
                    )

                # 横截面归一化（跳过 raw_* 列、常数列、哑变量）
                if config.normalize_method != "none":
                    normalized = normalize_factors_cross_sectional(
                        normalized,
                        method=config.normalize_method,
                    )
                s3_normalize += time.time() - t

                try:
                    t = time.time()
                    os.makedirs(date_dir, exist_ok=True)
                    normalized.to_parquet(parquet_file, index=False)
                    s3_write += time.time() - t

                    t = time.time()
                    nan_cols = _detect_nan_columns(
                        date,
                        parquet_file,
                        {c for c in normalized.columns if c not in ("date", "symbol")},
                    )
                    s3_nan_detect += time.time() - t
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
        logger.info(
            "Phase 4: %s done (%d files, %.1fs) [%d/%d]",
            date,
            file_count,
            time.time() - t_date,
            i + 1,
            len(dates),
        )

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
    cache: _PhaseResultCache | None = None,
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

    import os as _os

    from ..data.abstract_data_source import DataSourceContext

    data_source = DataSourceContext.get_data_source()
    min_stocks = 30
    transformed_count = 0

    s2cross_read = 0.0
    s2cross_merge = 0.0
    s2cross_transform = 0.0
    s2cross_write = 0.0

    for date in dates:
        year = date[:4]
        date_dir = _os.path.join(output_dir, year, date)

        t = time.time()
        df_parts = []
        if cache is not None:
            for _category, df in cache.get_all_for_date(date):
                if not df.empty:
                    df_parts.append(df)
        else:
            import glob as _glob

            if not _os.path.isdir(date_dir):
                continue
            for parquet_file in sorted(
                _glob.glob(_os.path.join(date_dir, "*.parquet"))
            ):
                try:
                    part = pd.read_parquet(parquet_file)
                    if not part.empty:
                        df_parts.append(part)
                except Exception:
                    continue
        s2cross_read += time.time() - t

        if not df_parts:
            continue

        t = time.time()
        daily = df_parts[0]
        daily["date"] = pd.to_datetime(daily["date"])
        for part in df_parts[1:]:
            part_cols = [c for c in part.columns if c not in daily.columns]
            if "date" in part.columns and "symbol" in part.columns:
                part["date"] = pd.to_datetime(part["date"])
                daily = daily.merge(
                    part[["date", "symbol"] + part_cols],
                    on=["date", "symbol"],
                    how="outer",
                )

        df_columns = {
            c: daily[c].values for c in daily.columns if c not in ("date", "symbol")
        }
        date_symbols = list(daily["symbol"].values)
        s2cross_merge += time.time() - t

        if len(date_symbols) < min_stocks:
            continue

        t = time.time()
        new_columns: dict[str, pd.Series] = {}
        for factor in cross_factors:
            deps = factor.depends_on or []
            if deps and not all(d in df_columns for d in deps):
                continue
            try:
                transform_fn = factor.cs_transform
                if hasattr(transform_fn, "__func__"):
                    transform_fn = transform_fn.__func__
                result_cols = transform_fn(
                    date, date_symbols, df_columns, data_source=data_source
                )
                if result_cols:
                    new_columns.update(result_cols)
            except Exception:
                logger.exception(
                    "[%s] CrossSectionalFactor %s failed", date, factor.name
                )
        s2cross_transform += time.time() - t

        if not new_columns:
            continue

        t = time.time()
        df_new = pd.DataFrame({"date": date, "symbol": date_symbols})
        for col_name, series in new_columns.items():
            df_new[col_name] = series.values

        if cache is not None:
            existing = cache.get(date, "cross_sectional")
            if existing is not None:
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
                cache.put(date, "cross_sectional", merged)
            else:
                cache.put(date, "cross_sectional", df_new)
        else:
            file_path = _os.path.join(date_dir, "factors_cross_sectional.parquet")
            _os.makedirs(date_dir, exist_ok=True)
            if _os.path.exists(file_path):
                try:
                    existing = pd.read_parquet(file_path)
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
                    merged.to_parquet(file_path, index=False)
                except Exception:
                    df_new.to_parquet(file_path, index=False)
            else:
                df_new.to_parquet(file_path, index=False)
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


# ═══════════════════════════════════════════════════════════════
# Phase 5: 后处理
# ═══════════════════════════════════════════════════════════════


def _apply_postprocess(
    config: BatchConfig,
    dates: list[str],
    output_dir: str,
    result: BatchResult,
    cache: _PhaseResultCache | None = None,
) -> None:
    """后处理：winsorize / demean"""
    pp = config.postprocess
    if not pp:
        return

    factor_cols = lambda df: [c for c in df.columns if c not in ("date", "symbol")]

    s2post_read = 0.0
    s2post_compute = 0.0
    s2post_write = 0.0

    for i, date in enumerate(dates):
        t_date = time.time()
        file_count = 0

        if cache is not None:
            for category, df in cache.get_all_for_date(date):
                try:
                    if df.empty:
                        continue
                    t = time.time()
                    s2post_read += time.time() - t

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
                    cache.put(date, category, df)
                    s2post_write += time.time() - t
                    file_count += 1
                except Exception as e:
                    logger.warning(
                        "Phase 5: %s postprocess failed for %s: %s", date, category, e
                    )
        else:
            import glob as _glob

            date_dir = os.path.join(output_dir, date[:4], date)
            if not os.path.isdir(date_dir):
                logger.info(
                    "Phase 5: %s skipped (no dir) [%d/%d]", date, i + 1, len(dates)
                )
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
            except Exception:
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
    cache: _PhaseResultCache | None = None,
) -> list[str]:
    """按列级别检查已有数据，只返回尚未计算的因子。

    cache 优先于磁盘检查。文件不存在或读取失败时返回全量因子。
    """
    year = date[:4]
    file_name = (
        f"factors_{fg_name}.parquet" if fg_name != "factors" else "factors.parquet"
    )
    file_path = os.path.join(output_dir, year, date, file_name)

    # Cache mode: check columns from cached DataFrame
    if cache is not None:
        cached_df = cache.get(date, fg_name)
        if cached_df is not None:
            existing_cols = set(cached_df.columns) - {"date", "symbol"}
            return [f for f in factors if f not in existing_cols]

    try:
        import pyarrow.parquet as pq

        existing_cols = set(pq.ParquetFile(file_path).schema.names)
    except Exception:
        return factors  # 文件不存在或读取失败 → 全量计算

    existing_cols.discard("date")
    existing_cols.discard("symbol")
    needed = [f for f in factors if f not in existing_cols]
    return needed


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
        except Exception:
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

        # 安全校验: 拒绝 symbol 大幅减少的写入
        new_symbols = set(df_new["symbol"].dropna().unique())
        existing_symbols = set(existing_df["symbol"].dropna().unique())
        if new_symbols and len(new_symbols) < len(existing_symbols) * 0.8:
            logger.warning(
                "REJECTED %s: new data has %d symbols vs existing %d. "
                "Use --force to override.",
                file_path,
                len(new_symbols),
                len(existing_symbols),
            )
            if result:
                result.dates_skipped += 1
            return
        if len(df_new) < len(existing_df) * 0.8:
            logger.warning(
                "REJECTED %s: new data has %d rows vs existing %d. "
                "Use --force to override.",
                file_path,
                len(df_new),
                len(existing_df),
            )
            if result:
                result.dates_skipped += 1
            return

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
    cache: _PhaseResultCache | None = None,
) -> None:
    """将因子 DataFrame 写入 parquet 文件或内存缓存。

    有 cache 时写入内存（最终由 Stage 3 统一写盘），
    无 cache 时保持原有写入磁盘行为（兼容旧调用）。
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
        has_existing = _has_existing_data(date, category, file_path, cache)

        if force or not has_existing:
            normalized = normalize_output(df)
            _write_factor_result(normalized, file_path, cache, date, category)
            if result:
                result.rows_written += len(normalized)
            return

        # ── Incremental: read existing columns ──
        if cache is not None:
            cached_df = cache.get(date, category)
            if cached_df is not None:
                existing_cols = set(cached_df.columns)
            else:
                existing_cols = set()
        else:
            import pyarrow.parquet as pq

            try:
                existing_cols = set(pq.ParquetFile(file_path).schema.names)
            except Exception:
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
        existing_df = _read_existing_df(date, category, file_path, cache)

        if existing_df is None:
            normalized = normalize_output(df)
            _write_factor_result(normalized, file_path, cache, date, category)
            if result:
                result.rows_written += len(normalized)
            return

        # 安全校验: 拒绝 symbol 大幅减少的写入，防止数据截断
        new_symbols = set(df_new["symbol"].dropna().unique())
        existing_symbols = set(existing_df["symbol"].dropna().unique())
        if new_symbols and len(new_symbols) < len(existing_symbols) * 0.8:
            logger.warning(
                "REJECTED %s: new data has %d symbols vs existing %d. "
                "Use --force to override.",
                file_path,
                len(new_symbols),
                len(existing_symbols),
            )
            if result:
                result.dates_skipped += 1
            return

        # 安全校验: 拒绝行数大幅减少的写入
        if len(df_new) < len(existing_df) * 0.8:
            logger.warning(
                "REJECTED %s: new data has %d rows vs existing %d. "
                "Use --force to override.",
                file_path,
                len(df_new),
                len(existing_df),
            )
            if result:
                result.dates_skipped += 1
            return

        existing_df["date"] = existing_df["date"].astype(str)
        df_new["date"] = df_new["date"].astype(str)

        merged = existing_df.merge(df_new, on=["date", "symbol"], how="outer")
        new_cols_in_merged = [c for c in merged.columns if c not in existing_df.columns]
        for col in new_cols_in_merged:
            merged[col] = merged[col].fillna(merged[col].median())
        merged = normalize_output(merged)
        _write_factor_result(merged, file_path, cache, date, category)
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

# 实际数据是 Hive 分区格式：daily/stock_daily/date=YYYY-MM-DD/data.parquet
_cfg.DEFAULT_DATA_DIR = str(CACHE_DIR / "market_data" / "daily" / "stock_daily")
_cfg.DEFAULT_OUTPUT_DIR = str(FACTOR_CACHE_DIR)
