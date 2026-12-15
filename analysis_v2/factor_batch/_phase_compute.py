"""因子计算阶段

从 pipeline.py 拆分 — 纯移动，不改行为。

包含:
- Phase 2: 文件组因子计算 (_phase2_individual, _phase2_multi_date, _write_multi_date_slices)
- Phase raw: raw_ 数据展开 (_phase_raw)
- Phase cross: 横截面变换 (_phase_cross_sectional, _phase_cross_sectional_barra)
- 工具函数: _is_backfill_category, _merge_results, _extract_date_from_panels
- 内存准入: _check_memory_available, _estimate_budget_mb
"""

from __future__ import annotations

import gc
import logging
import os
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor
from concurrent.futures import wait as fut_wait

import numpy as np
import pandas as pd
import psutil

from analysis_v2.schemas.factor_schemas import FACTOR_BASE_SCHEMA

from ..core.store.normalize import normalize_for_storage
from ..core.store.parquet import write_atomic_parquet
from ._audit import _log_memory
from ._phase_write import (
    _filter_existing_factors,
    _write_factor_result,
    _write_factors_merge,
)
from .types import BatchConfig, BatchResult

logger = logging.getLogger(__name__)


def _should_skip_panel_ctx(fg_factors: list[str], fg_name: str) -> bool:
    """判定本批次是否应跳过 PanelContext 构建。

    两种情况：
    1. financial 组中所有因子都属于 valuation 类（其 compute_batch 有 fast path，
       通过 _valuation_fast_path 直接读 stock_valuation，无需 PanelContext）。
    2. financial 组中无 factor 声明 _ctx 参数（无横截面依赖）。
    """
    import inspect

    if fg_name != "financial":
        return False
    from ..factors import FactorRegistry

    n_ctx = 0
    n_val = 0
    total = 0
    for name in fg_factors:
        total += 1
        try:
            f = FactorRegistry.get(name)
            if "_ctx" in inspect.signature(f.compute_batch).parameters:
                n_ctx += 1
            if f.category == "valuation":
                n_val += 1
        except ValueError:
            continue
    # 1) 全valuation类 → 跳过（fast path 已接管）
    if n_val == total > 0:
        return True
    # 2) 无 _ctx 依赖 → 跳过
    if n_ctx == 0:
        return True
    return False


# ── 内存准入护栏 ──
_MEMORY_RESERVE_MB = int(os.environ.get("ANALYSIS_MEMORY_RESERVE_MB", "512"))  # 保留给系统的内存（MB）
_MEMORY_MIN_AVAILABLE_MB = int(os.environ.get("ANALYSIS_MEMORY_MIN_AVAILABLE_MB", "1024"))  # 最低可用内存（MB），低于此不派发新组


def _check_memory_available() -> tuple[bool, float, str]:
    """检查可用内存，返回 (can_dispatch, available_mb, msg)"""
    try:
        mem = psutil.virtual_memory()
        available_mb = mem.available / (1024 * 1024)
        reserved_mb = _MEMORY_RESERVE_MB
        effective_mb = available_mb - reserved_mb

        if effective_mb < _MEMORY_MIN_AVAILABLE_MB:
            return (
                False,
                available_mb,
                f"Available memory {available_mb:.0f}MB < MIN {_MEMORY_MIN_AVAILABLE_MB}MB "
                f"(after {reserved_mb}MB reserve), cannot dispatch new group",
            )
        return (
            True,
            available_mb,
            f"Available memory {available_mb:.0f}MB, can dispatch",
        )
    except Exception as e:
        logger.warning("Memory check failed: %s", e)
        return (
            True,
            float("inf"),
            f"Memory check unavailable ({e}), allowing dispatch",
        )


def _estimate_budget_mb(
    symbols: int, lookback: int, chunk_len: int, per_factor_cols: float = 12
) -> float:
    """估算每个文件组的内存预算（MB）。"""
    rows = symbols * (lookback + chunk_len)
    bytes_per_factor = rows * 8  # float64
    return (bytes_per_factor * per_factor_cols) / (1024 * 1024)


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
        需要回填的文件组集合。慢因子写入时按 chunk 做 ffill（避免内存峰值）；
        跨 chunk/跨日期的完整传播由 Phase 6 _phase6_backfill 统一做 ffill-only 回填，
        不在此处做 bfill（bfill 会引入未来函数，见 backfill.py 模块文档）。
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
        # ── Per-group memory check ──
        try:
            can_dispatch, avail_mb, _mem_msg = _check_memory_available()
            _log_memory(f"pre_group_{fg_name}")
            if not can_dispatch:
                logger.warning(
                    "  [%s] memory too low (%dMB available), treating all %d factors as failed",
                    fg_name,
                    int(avail_mb),
                    len(fg_factors),
                )
                return (fg_name, 0, len(dates), 0.0, len(fg_factors))
        except Exception:
            pass  # memory check failure is non-fatal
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
        if len(fast_items) > 1:
            can_dispatch, avail_mb, mem_msg = _check_memory_available()
            logger.info("Memory guard: %s", mem_msg)
            if not can_dispatch:
                logger.warning(
                    "Memory pressure (%.0fMB available), reducing fast groups to serial (1 worker)",
                    avail_mb,
                )
                max_workers = 1
            else:
                max_workers = min(len(fast_items), max(1, (config.workers or 4)))
        else:
            max_workers = 1
        _file_group_timeout = 7200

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
            # wait=False：跟下面 finally 块同理——KeyboardInterrupt 触发时
            # pending 里可能有真正卡死的任务，wait=True 会让 Ctrl-C 本身
            # 再也按不出来。测试自己的 docstring
            # （test_phase2_keyboard_interrupt_code_path："验证
            # KeyboardInterrupt 时 cancel futures + shutdown(wait=False)"）
            # 和同文件 test_keyboard_interrupt_handler_logic 里的参照实现
            # 都是 wait=False，此前这里的 wait=True 与两者都矛盾，是真 bug。
            logger.warning("KeyboardInterrupt: cancelling file group tasks...")
            for f in list(pending):
                f.cancel()
            ex.shutdown(wait=False, cancel_futures=True)
            raise
        finally:
            # wait=False：不能等还在跑的 worker 线程自然退出——超时/被取消
            # 的那些任务如果是真的卡死（如无限循环），wait=True 会让本函数
            # 连带调用方永远挂住。跟 base.py::compute_factors_batch 的
            # 同类 shutdown 保持一致（tests/test_tpe_shutdown.py 锁定的
            # "3 层 ThreadPoolExecutor 超时/关闭修复" 第 3 层，这里此前一直
            # 是 wait=True，与模块自己的 docstring 承诺不符，是真 bug）。
            ex.shutdown(wait=False, cancel_futures=True)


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

    优化：
    - 首次计算前过滤已存在因子（_filter_existing_factors）
    - 首次失败后加入 bad_factors，跳过后续所有块的相同因子
    """
    from ..factors import FactorRegistry

    chunk_size = max(config.chunk_days or 20, 1)
    factor_batch_size = max(config.factor_batch_size or 10, 1)

    # ── 修复 1: 算前过滤已存在因子 ──
    filtered = _filter_existing_factors(fg_factors, dates[0], fg_name, output_dir)
    if len(filtered) < len(fg_factors):
        logger.info(
            "  [%s] filtered %d/%d already-computed factors (sample: %s)",
            fg_name,
            len(fg_factors) - len(filtered),
            len(fg_factors),
            sorted(set(fg_factors) - set(filtered))[:5],
        )
        fg_factors = filtered
    if not fg_factors:
        logger.info("  [%s] all factors already computed, skipping", fg_name)
        return (0, 0)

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
    # ── 修复 3: 坏因子跳过 ──
    bad_factors: set[str] = set()

    for chunk_idx in range(0, len(dates), chunk_size):
        chunk_dates = dates[chunk_idx : chunk_idx + chunk_size]
        chunk_start, chunk_end = chunk_dates[0], chunk_dates[-1]

        # ── 每块重新过滤已存在因子（前块可能已写入部分因子）──
        chunk_filtered = _filter_existing_factors(
            fg_factors, chunk_end, fg_name, output_dir
        )
        skipped = len(fg_factors) - len(chunk_filtered)
        if skipped:
            logger.info(
                "  [%s] chunk %d: filtered %d already-computed factors",
                fg_name,
                chunk_idx // chunk_size + 1,
                skipped,
            )
            fg_factors = chunk_filtered
        if not fg_factors:
            continue

        num_batches = (len(fg_factors) + factor_batch_size - 1) // factor_batch_size
        for sub_start in range(0, len(fg_factors), factor_batch_size):
            sub_factor_list = fg_factors[sub_start : sub_start + factor_batch_size]
            # 跳过已知坏因子
            sub_factors = [f for f in sub_factor_list if f not in bad_factors]
            if not sub_factors:
                continue
            batch_idx = sub_start // factor_batch_size + 1

            t = time.time()
            skip_pc = config.skip_batch or _should_skip_panel_ctx(sub_factors, fg_name)
            if backfill:
                res = FactorRegistry.compute_factors_batch(
                    sub_factors,
                    config.symbols,
                    start_date=(
                        pd.Timestamp(chunk_end)
                        - pd.DateOffset(days=config.lookback_days)
                    ).strftime("%Y-%m-%d"),
                    end_date=chunk_end,
                    factor_workers=config.factor_workers,
                    skip_panel_ctx=skip_pc,
                )
            else:
                res = FactorRegistry.compute_factors_batch(
                    sub_factors,
                    config.symbols,
                    start_date=chunk_start,
                    end_date=chunk_end,
                    factor_workers=config.factor_workers,
                    skip_panel_ctx=skip_pc,
                )
            compute_elapsed = time.time() - t
            s2_compute += compute_elapsed

            # ── 检测 compute 中的失败因子并标记为 bad ──
            for name, panel in res.items():
                if panel is None or panel.empty:
                    if name not in bad_factors:
                        bad_factors.add(name)
                        logger.warning(
                            "  [%s] factor '%s' returned empty result, "
                            "added to bad_factors (%d total bad)",
                            fg_name,
                            name,
                            len(bad_factors),
                        )

            non_empty = sum(1 for v in res.values() if v is not None and not v.empty)
            factors_done = sub_start + len(sub_factor_list)
            logger.info(
                "  [%s] chunk %d/%d batch %d/%d: %d/%d results, %.1fs"
                " (factors %d/%d, bad=%d) (%s – %s)",
                fg_name,
                chunk_idx // chunk_size + 1,
                (len(dates) + chunk_size - 1) // chunk_size,
                batch_idx,
                num_batches,
                non_empty,
                len(sub_factor_list),
                compute_elapsed,
                factors_done,
                len(fg_factors),
                len(bad_factors),
                chunk_start,
                chunk_end,
            )

            # 复制 keys 再迭代，避免 res[name] = ... 触发
            # "dictionary changed size during iteration" RuntimeError
            t = time.time()
            for name in list(res.keys()):
                panel = res[name]
                if panel is not None and not panel.empty:
                    # 仅 ffill：bfill 会用尚未公布的未来财报值回填历史空白，
                    # 属于前视偏差（见 backfill.py 模块文档）。跨 chunk 的连续性
                    # 由 Phase 6 _phase6_backfill / backfill_slow_factors 统一处理。
                    res[name] = panel.ffill()
            s2_fillna += time.time() - t

            # Streaming write: write each sub-batch immediately, free memory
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
            )
            s2_write += time.time() - t
            ok += sub_ok
            fail += sub_fail
            del res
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

    if bad_factors:
        logger.warning(
            "  [%s] bad_factors: %s — skipped in later chunks",
            fg_name,
            sorted(bad_factors),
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

                    # Wide format 兼容: IndicatorFactor 走向量化路径后 panel 列名形如
                    # "<output>_<symbol>"（如 "value_000001.SZ" 或 "dif_600000.SH"）。
                    # 这种列不在 symbol_set 里，旧的 c-in-symbol_set 校验会把整列
                    # 当作非法值丢弃，最终写入 0 行（参见 2026-07-21 factors_talib 0 行）。
                    # 此处按 "_" 拆分：suffix 命中 symbol_set 时拆为 (output, symbol)，
                    # 按 output 分组写入 row_data，key 形如 "<factor>_<output>"。
                    if cols.size and not all(c in symbol_set for c in cols):
                        wide_split = _split_wide_panel_cols(cols, vals, symbol_set)
                        if wide_split is not None:
                            for output_name, (v_arr, s_arr) in wide_split.items():
                                # 单输出因子默认 output="value" 视为占位符，
                                # 直接用 factor_name 作为最终列名。
                                if output_name and output_name not in {"value", "_"}:
                                    new_key = f"{factor_name}_{output_name}"
                                else:
                                    new_key = factor_name
                                row_data[new_key] = (v_arr, s_arr)
                            continue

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
                sym_to_val = dict(zip(syms, vals, strict=False))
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


def _split_wide_panel_cols(
    cols: np.ndarray,
    vals: np.ndarray,
    symbol_set: set[str],
) -> dict[str, tuple[np.ndarray, np.ndarray]] | None:
    """识别并拆分 wide-format panel 列名。

    列名形如 ``"<output>_<symbol>"`` 时按 ``_`` 拆分；output 维度支持多层
    命名（如 ``talib_BBANDS_20_upper_000001.SZ``）。仅当**所有列**都能拆出
    一个在 ``symbol_set`` 内的后缀时返回拆分结果；否则返回 ``None``，
    调用方继续走 long-format 处理路径。

    Returns:
        ``{output_name: (vals_arr, syms_arr)}``；output_name 为 ``factor_name``
        之外的维度后缀（如 ``upper`` / ``value``）。每个 arr 长度等于该 output
        出现的 symbol 数。
    """
    if cols.size == 0:
        return None
    parsed: dict[str, tuple[list, list]] = {}
    matched = 0
    for c, v in zip(cols, vals, strict=False):
        c_str = str(c)
        parts = c_str.split("_")
        found = False
        # 从最长 suffix 开始尝试（处理多层 _ 前缀）
        for i in range(len(parts) - 1, 0, -1):
            suffix = "_".join(parts[i:])
            if suffix in symbol_set:
                prefix = "_".join(parts[:i])
                bucket = parsed.setdefault(prefix, ([], []))
                bucket[0].append(v)
                bucket[1].append(suffix)
                matched += 1
                found = True
                break
        if not found:
            return None
    if matched != cols.size:
        return None
    return {
        prefix: (np.array(vs, dtype=float), np.array(ss, dtype=object))
        for prefix, (vs, ss) in parsed.items()
    }


# ═══════════════════════════════════════════════════════════════
# Phase 2 工具函数
# ═══════════════════════════════════════════════════════════════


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
        sym_to_val = dict(zip(syms, vals, strict=False))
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
        sym_to_val = dict(zip(syms, vals, strict=False))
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
        from analysis_v2.factors.batch_compute.raw_formatter import format_raw_data
    except ImportError:
        logger.debug("raw_formatter not available, skipping Phase raw")
        return

    # ── 初始化 SessionDataSource 加速 raw_ 数据读取 ──
    from ..data import build_production_view
    from ..data.context import DataSourceContext
    from ..data.session_cache import SessionDataSource

    current_ds = DataSourceContext.get_data_source()
    restore = False
    t = time.time()
    if not isinstance(current_ds, SessionDataSource):
        session_ds = SessionDataSource(
            build_production_view(),
            config.symbols,
            end_date=dates[-1],
        )
        DataSourceContext.set_data_source(session_ds)
        restore = True
    result.phase_timings["stage2_raw/init_session"] = time.time() - t

    s2raw_format = 0.0
    s2raw_write = 0.0
    try:
        for _i, date in enumerate(dates, 1):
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
    for name in FactorRegistry.list_factors(status="active"):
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

    from ..data.context import DataSourceContext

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
                right = part[["date", "symbol", *part_cols]].copy()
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
        write_atomic_parquet(df_new, cross_path, schema=FACTOR_BASE_SCHEMA)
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
    for name in FactorRegistry.list_factors(status="active"):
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
