"""因子批量计算主流水线

提供 run() 作为统一入口。分 5 个阶段执行：

- Phase 0: 初始化 & 因子分类
- Phase 1: 路径 A 向量化因子
- Phase 2: 路径 B 逐文件组逐日期并发
- Phase 3: raw_ 展开 + 表达式因子
- Phase 4: 最终合并 & 归一化写入
- Phase 5: 后处理 (winsorize / demean)
- Phase 6: 慢变因子自动回填 (跨日期值传播)
"""

from __future__ import annotations

import gc
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import numpy as np
import pandas as pd

from . import config as _cfg
from .batch_engine import compute_batch_factors
from .config import classify_factors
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

    # ── Phase 2: 路径 B — 逐文件组逐日期 ──
    t2 = time.time()
    if file_groups:
        _phase2_individual(
            config, file_groups, dates, result, output_dir, processed_dates
        )
    phase2_elapsed = time.time() - t2
    result.phase_timings["phase2_individual"] = phase2_elapsed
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

    # ── Phase 4: 最终归一化 & 写入 ──
    t4 = time.time()
    _phase4_normalize_write(config, dates, result, output_dir)
    phase4_elapsed = time.time() - t4
    result.phase_timings["phase4_normalize"] = phase4_elapsed
    logger.info("Phase 4 done: %.1fs", phase4_elapsed)

    # ── Phase 5: 后处理 (winsorize / demean) ──
    t5 = time.time()
    if config.postprocess:
        _apply_postprocess(config, dates, output_dir)
    phase5_elapsed = time.time() - t5
    result.phase_timings["phase5_postprocess"] = phase5_elapsed
    logger.info("Phase 5 done: %.1fs", phase5_elapsed)

    # ── Phase 6: 慢变因子自动回填 ──
    t6 = time.time()
    _phase6_backfill(dates, output_dir)
    phase6_elapsed = time.time() - t6
    result.phase_timings["phase6_backfill"] = phase6_elapsed
    logger.info("Phase 6 done: %.1fs", phase6_elapsed)

    result.dates_processed = len(processed_dates)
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


def _estimate_factor_window(factor) -> int:
    """推断因子的最小数据窗口（交易日数）。

    返回 0 表示快照类（走 get_financial/valuation），不需要 OHLCV lookback。
    """
    cat = getattr(factor, "category", "")

    if cat in (
        "financial", "quality", "growth", "valuation",
        "industry", "macro", "events", "multi_factor",
    ):
        return 0

    if cat == "barra":
        name = getattr(factor, "name", "")
        if "momentum" in name or "relative_strength" in name:
            return 504 + 21
        if "raw_beta" in name:
            return 504
        return 252

    # 技术/情绪/资金流类：大多数 window <= 120，保守取 120
    return 120


def _check_unknown_categories(file_groups: dict[str, list[str]]) -> None:
    """检查是否有大量因子落入 'other' 文件组。"""
    other = file_groups.get("other", [])
    if len(other) > 5:
        logger.warning(
            "%d factors in 'other' file group — update CATEGORY_TO_FILE_GROUP",
            len(other),
        )


# ═══════════════════════════════════════════════════════════════
# Phase 1: 路径 A — 向量化因子
# ═══════════════════════════════════════════════════════════════


def _phase1_batch(
    config: BatchConfig,
    batch_factors: list[str],
    dates: list[str],
    result: BatchResult,
    data_dir: str,
    output_dir: str,
    processed_dates: set[str],
) -> None:
    """路径 A：一次性加载 OHLCV，向量化计算所有 batch 因子。

    加载 OHLCV 数据时，用 config.lookback_days 扩展起始日期来满足滚动窗口。

    Parameters
    ----------
    config : BatchConfig
        计算配置。
    batch_factors : list[str]
        路径 A 的因子列表。
    dates : list[str]
        需要计算的日期列表。
    result : BatchResult
        用于收集执行结果。
    data_dir : str
        OHLCV 数据目录。
    output_dir : str
        因子输出目录。
    """
    # 用回溯扩展起始日期
    import datetime

    lookback = config.lookback_days
    min_date = datetime.datetime.strptime(dates[0], "%Y-%m-%d") - datetime.timedelta(
        days=int(lookback * 1.5)
    )
    load_start = min_date.strftime("%Y-%m-%d")
    load_end = dates[-1]

    # 加载 OHLCV
    daily = _load_ohlcv(data_dir, config.symbols, load_start, load_end, config.adjust)
    if daily.empty:
        logger.warning("No OHLCV data loaded for range %s ~ %s", load_start, load_end)
        result.errors.append("No OHLCV data loaded for Phase 1")
        return

    daily = normalize_ohlcv(daily)

    # 加载 HFQ 数据用于 ATR_raw fallback（对齐 factor_compute）
    hfq_daily = pd.DataFrame()
    try:
        raw_hfq = _load_ohlcv(data_dir, config.symbols, load_start, load_end, "hfq")
        if not raw_hfq.empty:
            hfq_daily = normalize_ohlcv(raw_hfq)
    except Exception:
        logger.debug("HFQ data load failed, ATR_raw will use QFQ values")

    # Symbol 校验：检查哪些 symbol 在 OHLCV 数据中不存主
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

    # 计算 batch 因子
    batch_df, batch_errors = compute_batch_factors(
        daily, batch_factors, hfq_daily=hfq_daily
    )
    for group_name, err_msg in batch_errors:
        result.errors.append(f"[Phase 1] Group '{group_name}': {err_msg}")

    if batch_df.empty:
        logger.warning("Batch computation returned empty result")
        return

    # 逐日期切片写入（列级增量：已有列保留，只追加新列）
    batch_df["date_str"] = batch_df["date"].astype(str)
    # 提前计算 batch 因子列名集合（排除元数据列）
    batch_col_names: set[str] = {
        c for c in batch_df.columns
        if c not in ("date", "symbol", "date_str")
    }
    for i, date in enumerate(dates):
        # 前置跳过：如果该日期所有 batch 因子列都已存在（非 force 模式）
        if not config.force:
            existing_cols, _, _ = _get_existing_cols(date, output_dir)
            if batch_col_names.issubset(existing_cols):
                result.dates_skipped += 1
                logger.debug(
                    "Phase 1: %s skipped (all %d batch factors exist) [%d/%d]",
                    date, len(batch_col_names), i + 1, len(dates),
                )
                continue

        t_date = time.time()
        day_df = batch_df[batch_df["date_str"] == date].copy()
        if day_df.empty:
            logger.info("Phase 1: %s skipped (no data)", date)
            continue

        day_df = day_df.drop(columns=["date_str"], errors="ignore")
        day_df = normalize_output(day_df)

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
            "Phase 1: %s written %d rows (%.1fs) [%d/%d]",
            date,
            len(day_df),
            time.time() - t_date,
            i + 1,
            len(dates),
        )

    logger.info(
        "Phase 1 done: %d dates x %d batch factors", len(dates), len(batch_factors)
    )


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
        symbol_list = ", ".join(repr(s) for s in symbols)
        query = f"""
            SELECT date, symbol, open, high, low, close, amount, COALESCE(volume, vol) as volume
            FROM read_parquet({data_dir + "/*/data.parquet"!r}, union_by_name=true, hive_partitioning=true)
            WHERE symbol IN ({symbol_list})
              AND date BETWEEN '{start}' AND '{end}'
            ORDER BY symbol, date
        """
        df = con.execute(query).fetchdf()
        return df
    finally:
        con.close()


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
    """路径 B：按文件组顺序，组内按 lookback 分组后日期分块批量计算。

    文件组之间顺序执行（组间无依赖，但避免同时加载过多数据源）。
    每个文件组内：
      1. 因子按 lookback window 分组（快照 / 小窗口 / 大窗口）
      2. 每组一次 chunked compute 出多日面板
      3. 统一 ffill 后按日期并发切片写入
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
            fg_ok, fg_fail = _phase2_isolated_chunks(
                config, fg_factors, fg_name, dates, result, output_dir, processed_dates
            )
        else:
            fg_ok, fg_fail = _phase2_normal_chunks(
                config, fg_factors, fg_name, dates, result, output_dir, processed_dates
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


def _phase2_normal_chunks(
    config: BatchConfig,
    fg_factors: list[str],
    fg_name: str,
    dates: list[str],
    result: BatchResult,
    output_dir: str,
    processed_dates: set[str],
) -> tuple[int, int]:
    """正常模式：按 lookback 分组 → chunked compute → ffill → 切片写入。"""
    sub_groups = _split_by_lookback(fg_factors)

    all_res: dict[str, pd.DataFrame] = {}
    for sub_key, sub_factors, max_window in sub_groups:
        logger.info(
            "Phase 2: %s/%s (%d factors, window=%d) computing ...",
            fg_name, sub_key, len(sub_factors), max_window,
        )
        t0 = time.time()
        sub_res = _chunked_compute(
            sub_factors, config.symbols, dates, max_window, config,
        )
        all_res.update(sub_res)
        logger.info(
            "Phase 2: %s/%s done (%.1fs), %d factor panels",
            fg_name, sub_key, time.time() - t0, len(sub_res),
        )

    # 多日面板统一 ffill
    for name, panel in all_res.items():
        if panel is not None and not panel.empty:
            all_res[name] = panel.ffill()

    # 按日期并发切片写入
    ok, fail = _write_multi_date_slices(
        all_res, fg_factors, fg_name, dates, config, result, output_dir,
        processed_dates,
    )
    logger.info(
        "File group '%s' done: %d/%d ok, %d fail",
        fg_name, ok, ok + fail, fail,
    )
    return ok, fail


def _phase2_isolated_chunks(
    config: BatchConfig,
    fg_factors: list[str],
    fg_name: str,
    dates: list[str],
    result: BatchResult,
    output_dir: str,
    processed_dates: set[str],
) -> tuple[int, int]:
    """隔离模式：子进程隔离，沿用逐日期方式确保内存隔离。"""
    import multiprocessing as _mp

    ok, fail = 0, 0
    with ThreadPoolExecutor(max_workers=config.workers) as ex:
        futures = {}
        for d in dates:
            future = _submit_isolated(
                ex, config, fg_factors, fg_name, d, output_dir, result,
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
            except Exception as e:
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


def _split_by_lookback(factors: list[str]) -> list[tuple[str, list[str], int]]:
    """按因子 lookback window 分组，相同 window 级别的因子可共用一个 chunk 策略。

    返回 [(group_key, factor_list, max_window), ...]
    """
    from ..factors import FactorRegistry

    buckets: dict[str, tuple[list[str], int]] = {
        "snapshot": ([], 0),
        "window_120": ([], 120),
        "window_504": ([], 504 + 21),
    }

    for fname in factors:
        factor = FactorRegistry.get(fname)
        if factor is None:
            buckets["snapshot"][0].append(fname)
            continue

        window = _estimate_factor_window(factor)
        if window == 0:
            buckets["snapshot"][0].append(fname)
        elif window <= 120:
            buckets["window_120"][0].append(fname)
        else:
            buckets["window_504"][0].append(fname)

    return [
        (k, flist, w)
        for k, (flist, w) in buckets.items()
        if flist
    ]


def _chunked_compute(
    factors: list[str],
    symbols: list[str],
    dates: list[str],
    max_lookback: int,
    config: BatchConfig,
) -> dict[str, pd.DataFrame]:
    """按日期 chunk 批量计算因子，返回多日面板。

    max_lookback=0 时一次性全区间计算（快照类因子）。
    """
    from ..factors import FactorRegistry

    if max_lookback == 0:
        return FactorRegistry.compute_factors_batch(
            factors, symbols,
            end_date=dates[-1], start_date=dates[0],
        )

    chunk_size = max(60, max_lookback // 2)
    results: dict[str, pd.DataFrame] = {}
    chunk_start_idx = 0

    while chunk_start_idx < len(dates):
        chunk_end_idx = min(chunk_start_idx + chunk_size, len(dates))
        chunk_dates = dates[chunk_start_idx:chunk_end_idx]

        need_count = len(chunk_dates) + max_lookback + 60

        chunk_res = FactorRegistry.compute_factors_batch(
            factors, symbols,
            end_date=chunk_dates[-1],
            start_date=chunk_dates[0],
            count=need_count,
        )

        # 验证覆盖：起始日期缺数据则扩展 count 重试
        first_date = pd.Timestamp(chunk_dates[0])
        for name, panel in chunk_res.items():
            if panel is None or panel.empty:
                continue
            panel_first = panel.first_valid_index()
            if panel_first is None:
                continue
            if pd.Timestamp(panel_first) > first_date:
                gap_days = (pd.Timestamp(panel_first) - first_date).days
                extra_count = need_count + int(gap_days * 1.5)
                retry = FactorRegistry.compute_factors_batch(
                    [name], symbols,
                    end_date=chunk_dates[-1],
                    start_date=chunk_dates[0],
                    count=extra_count,
                )
                chunk_res[name] = retry.get(name, panel)

        # 合并到总结果（只保留 chunk 区间内的日期）
        chunk_start_str = chunk_dates[0]
        for name, panel in chunk_res.items():
            if panel is None or panel.empty:
                continue
            panel = panel.loc[panel.index >= chunk_start_str]
            if name not in results:
                results[name] = panel
            else:
                results[name] = pd.concat([results[name], panel])

        chunk_start_idx = chunk_end_idx

    return results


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
            n: p for n, p in all_res.items()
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
        import platform, resource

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
