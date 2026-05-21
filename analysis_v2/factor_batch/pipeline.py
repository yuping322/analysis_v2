"""因子批量计算主流水线

提供 run() 作为统一入口。按业务逻辑分三个阶段：

- Stage 1: 数据准备 (_prepare_data) — 校验、交易日解析、因子分类、损坏探测
- Stage 2: 因子计算 (_compute_all_factors) — 慢因子先行 → 回填 → 快因子 → raw →
  表达式 → size → 后处理
- Stage 3: 写入 (_write_output) — 归一化、去重、写盘、NaN 检测
"""

from __future__ import annotations

import gc
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from . import config as _cfg
from .config import classify_factors
from .data_normalize import normalize_output, resolve_trading_dates
from .types import BatchConfig, BatchResult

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
        return None

    # 非交易日退避到最近交易日（保险兜底）
    unresolved_dates = [_resolve_trading_day(d) for d in dates]
    dates = sorted(set(unresolved_dates))
    result.dates_total = len(dates)

    # 因子分类
    all_factors = _resolve_factors(config)
    result.factors_total = len(all_factors)
    file_groups = classify_factors(all_factors)
    result.factors_individual = sum(len(v) for v in file_groups.values())

    # 未知 category 校验
    _check_unknown_categories(file_groups)

    # 自动探测 — 损坏 parquet / 全 NaN 列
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
    """Stage 2: 慢因子先行 → 回填 → 快因子 → raw → 表达式 → size → 后处理。

    关键顺序：
    - 慢变因子（financial/quality/growth 等）先算并立即跨日期回填，
      使表达式因子计算时已有完整的季报值。
    - 后处理（winsorize/demean）在归一化之前执行。
    """
    slow_groups = _get_slow_file_groups()

    # 分离慢/快文件组
    slow_fg = {k: v for k, v in ctx.file_groups.items() if k in slow_groups}
    fast_fg = {k: v for k, v in ctx.file_groups.items() if k not in slow_groups}

    # ── 2a-c: 文件组因子（慢先行 → 回填 → 快）──
    t2 = time.time()
    if slow_fg:
        logger.info(
            "Stage 2a: computing slow factors (%d groups: %s)",
            len(slow_fg),
            ", ".join(sorted(slow_fg)),
        )
        _phase2_individual(
            ctx.config, slow_fg, ctx.dates, result, ctx.output_dir, ctx.processed_dates
        )

    if slow_fg:
        logger.info("Stage 2b: backfilling slow factors across dates")
        _phase6_backfill(ctx.dates, ctx.output_dir)

    if fast_fg:
        logger.info(
            "Stage 2c: computing remaining factors (%d groups: %s)",
            len(fast_fg),
            ", ".join(sorted(fast_fg)),
        )
        _phase2_individual(
            ctx.config, fast_fg, ctx.dates, result, ctx.output_dir, ctx.processed_dates
        )

    phase2_elapsed = time.time() - t2
    result.phase_timings["stage2_file_groups"] = phase2_elapsed
    logger.info("Stage 2a-c done: %.1fs", phase2_elapsed)
    gc.collect()

    # ── 2d-e: raw 展开 + 表达式因子 ──
    t3 = time.time()
    _phase3_raw_and_expr(ctx.config, ctx.dates, result, ctx.output_dir)
    phase3_elapsed = time.time() - t3
    result.phase_timings["stage2_raw_expr"] = phase3_elapsed
    logger.info("Stage 2d-e done: %.1fs", phase3_elapsed)
    gc.collect()

    # ── 2f: size 衍生因子 ──
    t3b = time.time()
    _compute_size_derived_factors(ctx.config, ctx.dates, result, ctx.output_dir)
    phase3b_elapsed = time.time() - t3b
    result.phase_timings["stage2_size"] = phase3b_elapsed
    logger.info("Stage 2f done: %.1fs", phase3b_elapsed)
    gc.collect()

    # ── 2f.2: 横截面变换 ──
    t_cs = time.time()
    _phase_cross_sectional(ctx.config, ctx.dates, result, ctx.output_dir)
    cs_elapsed = time.time() - t_cs
    result.phase_timings["stage2_cross_sectional"] = cs_elapsed
    logger.info("Stage 2f.2 done: %.1fs", cs_elapsed)

    # ── 2g: 后处理（winsorize/demean）— 归一化之前 ──
    t5 = time.time()
    if ctx.config.postprocess:
        _apply_postprocess(ctx.config, ctx.dates, ctx.output_dir)
    phase5_elapsed = time.time() - t5
    result.phase_timings["stage2_postprocess"] = phase5_elapsed
    logger.info("Stage 2g done: %.1fs", phase5_elapsed)


# ═══════════════════════════════════════════════════════════════
# Stage 3: 写入
# ═══════════════════════════════════════════════════════════════


def _write_output(ctx: _PipelineCtx, result: BatchResult) -> None:
    """Stage 3: 归一化、去重别名、写盘、NaN 检测。"""
    t4 = time.time()
    _phase4_normalize_write(ctx.config, ctx.dates, result, ctx.output_dir)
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

    _compute_all_factors(ctx, result)
    _write_output(ctx, result)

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
) -> None:
    """路径 B：每个文件组一次性多日批量计算，然后按日期切片写入。

    compute_batch 内部已处理日期区间（start_date/end_date）和 count 估算。
    pipeline 层只需传日期区间，不再逐日期循环。
    """

    for fg_name, fg_factors in file_groups.items():
        logger.info(
            "Phase 2: computing file group '%s' (%d factors, %d dates, %d workers)",
            fg_name,
            len(fg_factors),
            len(dates),
            config.workers,
        )
        fg_start = time.time()

        if config.isolate:
            fg_ok, fg_fail = _phase2_isolated(
                config,
                fg_factors,
                fg_name,
                dates,
                result,
                output_dir,
                processed_dates,
            )
        else:
            fg_ok, fg_fail = _phase2_multi_date(
                config,
                fg_factors,
                fg_name,
                dates,
                result,
                output_dir,
                processed_dates,
            )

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


def _phase2_multi_date(
    config: BatchConfig,
    fg_factors: list[str],
    fg_name: str,
    dates: list[str],
    result: BatchResult,
    output_dir: str,
    processed_dates: set[str],
) -> tuple[int, int]:
    """正常模式：一次 compute_factors_batch 覆盖全日期区间，然后切片写入。"""
    from ..factors import FactorRegistry

    res = FactorRegistry.compute_factors_batch(
        fg_factors,
        config.symbols,
        start_date=dates[0],
        end_date=dates[-1],
    )

    # 多日面板统一 ffill
    for name, panel in res.items():
        if panel is not None and not panel.empty:
            res[name] = panel.ffill()

    ok, fail = _write_multi_date_slices(
        res,
        fg_factors,
        fg_name,
        dates,
        config,
        result,
        output_dir,
        processed_dates,
    )
    return ok, fail


def _phase2_isolated(
    config: BatchConfig,
    fg_factors: list[str],
    fg_name: str,
    dates: list[str],
    result: BatchResult,
    output_dir: str,
    processed_dates: set[str],
) -> tuple[int, int]:
    """隔离模式：逐日期子进程计算，确保内存隔离。"""
    ok, fail = 0, 0
    with ThreadPoolExecutor(max_workers=config.workers) as ex:
        futures = {}
        for d in dates:
            future = _submit_isolated(
                ex,
                config,
                fg_factors,
                fg_name,
                d,
                output_dir,
                result,
            )
            futures[future] = d

        for future in as_completed(futures):
            date, status, err = future.result()
            if status == "ok":
                ok += 1
                processed_dates.add(date)
            else:
                fail += 1
                result.errors.append(f"[Phase 2] {fg_name} {date}: {err}")
                result.dates_failed += 1

    return ok, fail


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
        except Exception as e:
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


def _write_multi_date_slices(
    all_res: dict[str, pd.DataFrame],
    factors: list[str],
    fg_name: str,
    dates: list[str],
    config: BatchConfig,
    result: BatchResult,
    output_dir: str,
    processed_dates: set[str],
) -> tuple[int, int]:
    """从多日面板按日期切片，并发写入 parquet。"""
    ok, fail = 0, 0
    workers = min(config.workers or 4, 8)

    def _slice_one_date(date: str):
        factors_to_compute = _filter_existing_factors(
            factors, date, fg_name, output_dir
        )
        if not factors_to_compute:
            logger.info("Phase 2: %s %s skipped (all exist)", fg_name, date)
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

        _write_factors(merged, date, fg_name, config.force, result, output_dir)
        return date, "ok", None

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(_slice_one_date, d): d for d in dates}
        for future in as_completed(futures):
            date, status, err = future.result()
            if status == "ok":
                ok += 1
                processed_dates.add(date)
            else:
                fail += 1
                result.errors.append(f"[Phase 2] {fg_name} {date}: {err}")
                result.dates_failed += 1

    return ok, fail


def _is_backfill_category(factor_name: str) -> bool:
    """判断因子是否属于慢变回填分类（季报/年报驱动型）。"""
    from ..factors import FactorRegistry
    from .config import BACKFILL_CATEGORIES

    try:
        cat = FactorRegistry.get(factor_name).category
        return cat in BACKFILL_CATEGORIES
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
        long_df = panel.stack().reset_index()
        long_df.columns = ["date", "symbol", factor_name]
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


def _extract_date_from_panels(
    results: dict[str, pd.DataFrame],
    date_str: str,
    symbols: list[str],
) -> pd.DataFrame:
    """从已 ffill 的多日面板提取单日期，merge 为长格式 DataFrame。

    输入: {factor_name: DataFrame(index=Date, columns=Symbols)} (已 ffill)
    输出: DataFrame(date, symbol, factor1, factor2, ...)
    """
    frames: list[pd.DataFrame] = []
    for factor_name, panel in results.items():
        if panel is None or panel.empty:
            continue
        idx_str = panel.index.astype(str)
        if date_str in idx_str.values:
            row = panel.loc[idx_str == date_str]
        elif _is_backfill_category(factor_name):
            row = pd.DataFrame(index=[date_str], columns=panel.columns)
        else:
            row = panel.iloc[-1:]
        long_df = row.stack().reset_index()
        long_df.columns = ["date", "symbol", factor_name]
        long_df = long_df[long_df["symbol"].isin(symbols)]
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
            except Exception as e:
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
        except Exception:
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
        except Exception as e:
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
                except Exception:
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
        except Exception as e:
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
                except Exception as e:
                    logger.warning("Write failed for %s: %s", parquet_file, e)

                file_count += 1
            except Exception as e:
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
# Phase 4.5: 横截面变换
# ═══════════════════════════════════════════════════════════════


def _phase_cross_sectional(
    config: BatchConfig,
    dates: list[str],
    result: BatchResult,
    output_dir: str,
) -> None:
    """横截面变换：对需要截面数据的因子做 rank/zscore/OLS/FF3 后处理。"""
    from .cross_sectional import run_cross_sectional_phase

    run_cross_sectional_phase(dates, config.symbols, output_dir, result)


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
                df.to_parquet(parquet_file, index=False)
                file_count += 1
            except Exception as e:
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
                if col_meta.statistics.null_count < col_meta.num_values:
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

# 实际数据是 Hive 分区格式：daily/stock_daily/date=YYYY-MM-DD/data.parquet
_cfg.DEFAULT_DATA_DIR = str(CACHE_DIR / "market_data" / "daily" / "stock_daily")
_cfg.DEFAULT_OUTPUT_DIR = str(FACTOR_CACHE_DIR)
