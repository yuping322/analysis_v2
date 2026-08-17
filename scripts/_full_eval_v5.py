"""Full factor IC scan v6 — v5 + Gate 覆盖度对齐 + 非因子列过滤 + 健壮性加固。

Improvements over v4:
  - Bug 18: Top-N 排序按 coverage 过滤（n_stocks / market_total），
    防止 dt_strength 等仅覆盖 ~8% 股票的因子顶上来
  - Bug 19: Champions 阶段加相关性去重 (|corr| > 0.7 留最高 |IR|)，
    避免 talib_rocr_20 / talib_rocr100_20 / talib_rocp_20 等近重复因子占满榜单

Improvements over v3 (inherited all v3 bug fixes 1-11):
  - Bug 12 (CRITICAL): 用 schema UNION 跨所有文件取因子清单，不再只读 files[0]
  - Bug 13: P1 多进程并行（multiprocessing.Pool），chunk 级 1 次重试
  - Bug 14: RunContext 自动生成 run_id 与 OUT_DIR
  - Bug 15: --min-files 阈值过滤稀疏因子（默认 100/135 文件）
  - Bug 16: 接受 --start/--end CLI 参数
  - Bug 17: 单 chunk worker 异常不污染主流程，记录到 chunk_errors.csv

v6 fixes over v5:
  - Bug A: Gate 覆盖度指标改用 n_stocks/n_market_stocks（与 P1 一致）
  - Bug B: 非因子列过滤（行业哑变量 + etf_ 前缀）
  - Bug C: --min-files 默认值 100→50 
  - Bug D: signal handler 清理孤儿 worker
  - Bug E: MemoryError 守卫 + RSS 启动检查

Usage:
    uv run python3 scripts/_full_eval_v5.py \\
        --start 2024-01-01 --end 2026-07-21 --min-files 100 --workers 4 \\
        --min-coverage 0.3 --dedup-corr 0.7

Output → data_cache/temp/evaluation/evaluation_full-scan_<ts>_<uid>/
  - result.json (manifest prompt)
  - report.md
  - manifest.json
  - results_p1.csv
  - gate_results.csv
  - champions_dedup.csv (去重后的最终 champion)
  - checkpoints/checkpoint_<chunk>.csv
"""

from __future__ import annotations

# ── 非因子列过滤（Bug B）：行业哑变量 + ETF 专属因子 ──────────────
_INDUSTRY_COLUMNS: set[str] = {
    "agriculture_forestry_fishery",
    "automobile",
    "banking",
    "building_decoration",
    "building_materials",
    "chemical",
    "communications",
    "computer",
    "electronics",
    "environmental_protection",
    "food_beverage",
    "household_appliances",
    "light_manufacturing",
    "machinery",
    "media",
    "mining",
    "national_defense",
    "nonbank_finance",
    "nonferrous_metals",
    "pharmaceutical_biotech",
    "power_equipment",
    "real_estate",
    "retail_trade",
    "social_services",
    "steel",
    "textile_apparel",
    "transportation",
    "utilities",
}
_NON_FACTOR_PREFIXES: tuple[str, ...] = ("etf_",)

# Bug B3: talib_rocp / talib_rocr / talib_rocr100 三个系数学等价（百分位变换），
# talib_rocr_50 == rocr100_50 == rocp_50 (只差单位)；保留 _rocp_ 作主名，其余作 alias 跳过。
# 同理 emac_n / mac_n / trix_n 也属同类运算（仅归一方式不同），交给 P3 dedup 合并。
_TALIB_REDUNDANT_PREFIXES: tuple[str, ...] = ("talib_rocr_", "talib_rocr100_")
_TALIB_REDUNDANT_EXACT: set[str] = {"talib_rocp_30", "talib_rocp_120"}


def _is_meaningful_factor(name: str) -> bool:
    if name in _INDUSTRY_COLUMNS:
        return False
    for prefix in _NON_FACTOR_PREFIXES:
        if name.startswith(prefix):
            return False
    # Bug B3: 跳过数学等价的 talib 变体
    for prefix in _TALIB_REDUNDANT_PREFIXES:
        if name.startswith(prefix):
            return False
    if name in _TALIB_REDUNDANT_EXACT:
        return False
    return True


import argparse
import gc
import glob
import json
import logging
import multiprocessing as mp
import os
import resource
import signal
import sys
import time
import warnings
from collections import Counter
from pathlib import Path
from typing import Any

# ── 噪声 logger：信息降级到 WARNING，但保留 ERROR 通道 ──
_noise_modules = ("FactorCache", "analysis_v2.core", "pyarrow", "matplotlib", "numba")
for n in _noise_modules:
    lg = logging.getLogger(n)
    lg.setLevel(logging.WARNING)
    lg.propagate = False
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from analysis_v2.core import FactorCache
from analysis_v2.core.config import CHAMPIONS_REGISTRY_PATH, TEMP_EVALUATION_DIR
from analysis_v2.core.fast_ic import fast_ic_eval
from analysis_v2.core.run_context import run_scope

logger = logging.getLogger("full_eval_v4")
logger.setLevel(logging.INFO)
logger.propagate = False
_fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
_sh = logging.StreamHandler(sys.stdout)
_sh.setFormatter(_fmt)
logger.addHandler(_sh)

TOP_N = 30
CHUNK = 50
_REGISTRY_STALE_AGE_DAYS = 30


# ── P1 worker (called in subprocess) ───────────────────────────────

_WORKER_CACHE: FactorCache | None = None
_WORKER_RETS: pd.DataFrame | None = None
# Serial mode fallback (主进程内直接用，避免 mp.Pool 的 BrokenPipe)
_WORKER_CACHE_GB: FactorCache | None = None
_WORKER_RETS_GB: pd.DataFrame | None = None


# ── 孤儿 worker 保护（Bug D）：主进程意外退出时清理 worker pool ──
_SIGNAL_HANDLER_INSTALLED: bool = False


def _install_worker_cleanup(pool_ref: list | None = None) -> None:
    """安装信号处理器，主进程退出时终止 worker pool。"""
    global _SIGNAL_HANDLER_INSTALLED
    if _SIGNAL_HANDLER_INSTALLED:
        return

    def _handler(signum, frame):
        logging.getLogger(__name__).warning(
            "Received signal %s, cleaning up workers...", signum
        )
        if pool_ref and isinstance(pool_ref[0], mp.Pool):
            pool_ref[0].terminate()
        sys.exit(128 + signum)

    signal.signal(signal.SIGTERM, _handler)
    signal.signal(signal.SIGINT, _handler)
    _SIGNAL_HANDLER_INSTALLED = True


def _worker_init(start: str, end: str) -> None:
    """每个 worker 进程初始化一次：预加载 forward returns（共享给所有 chunk）。

    forward returns ~611 天 × 5628 标的 ≈ 85M 单元 ~700MB，共享比 chunk 内重算快得多。
    FactorCache 进程内单例，避免重复打开 parquet。

    Note: macOS Python 3.12 默认 spawn 模式，不能复用主进程对象。
    这里仍保留预加载以提速；若内存吃紧可改 --workers 1 或每个 chunk
    现场加载（用 _worker_eval_chunk_lazy 版本）。
    """
    global _WORKER_CACHE, _WORKER_RETS
    _WORKER_CACHE = FactorCache()
    ohlcv = _WORKER_CACHE.load_market_panel(start, end)
    close = ohlcv["close"]
    _WORKER_RETS = close.shift(-1) / close - 1  # Bug 1 (v3): forward return 不做 fillna


def _worker_eval_chunk(task: dict[str, Any]) -> dict[str, Any]:
    """子进程内对一批因子做 fast_ic_eval。

    v5: 不依赖 _worker_init 预加载（macOS spawn 模式下 worker 各自加载
    ~700MB close 会引爆内存）。改为每个 chunk 内按需加载 close + rets。
    FactorCache 内有 LRU 缓存 parquet 句柄，不重复读盘。

    Returns dict with: chunk_id, n_factors, factor_first, factor_last,
        rows (list of dict), error (str or None), elapsed_s
    """
    global _WORKER_CACHE, _WORKER_RETS
    chunk_id = task["chunk_id"]
    names = task["factor_names"]
    start = task["start"]
    end = task["end"]
    min_dates = task.get("min_dates", 10)
    t_chunk = time.time()
    print(
        f"[worker pid={os.getpid()}] chunk={chunk_id} start, lazy load...", flush=True
    )

    # Lazy load close/rets on first chunk in this worker
    try:
        if _WORKER_CACHE is None:
            _WORKER_CACHE = FactorCache()
        if _WORKER_RETS is None:
            ohlcv = _WORKER_CACHE.load_market_panel(start, end)
            c = ohlcv["close"]
            _WORKER_RETS = c.shift(-1) / c - 1  # Bug 1 (v3): forward return
    except Exception as e:
        return {
            "chunk_id": chunk_id,
            "n_factors": 0,
            "factor_first": names[0] if names else None,
            "factor_last": names[-1] if names else None,
            "rows": [],
            "error": f"worker_load_failed: {type(e).__name__}: {e}",
            "elapsed_s": time.time() - t_chunk,
        }
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024
    print(
        f"[worker pid={os.getpid()}] chunk={chunk_id} loaded (rss={rss_mb:.1f}MB), n_factors={len(names)}",
        flush=True,
    )

    pan: dict[str, pd.DataFrame] = {}
    chunk_factor_names: list[str] = []
    for name in names:
        try:
            f = _WORKER_CACHE.get(name, start, end)  # type: ignore[union-attr]
            if f is not None and not f.empty and f.notna().sum().sum() > 0:
                pan[name] = f
                chunk_factor_names.append(name)
        except Exception as e:
            logger.warning(f"  chunk={chunk_id} load fail name={name!r} err={e!r}")

    if not pan:
        return {
            "chunk_id": chunk_id,
            "n_factors": 0,
            "factor_first": None,
            "factor_last": None,
            "rows": [],
            "error": None,
            "elapsed_s": time.time() - t_chunk,
        }

    first, last = chunk_factor_names[0], chunk_factor_names[-1]
    try:
        rss_pre = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024
        print(
            f"[worker pid={os.getpid()}] chunk={chunk_id} pre fast_ic (rss={rss_pre:.1f}MB, pan={len(pan)} factors)",
            flush=True,
        )
        r = fast_ic_eval(pan, _WORKER_RETS, min_dates=max(min_dates, 10), min_stocks=30)  # type: ignore[arg-type]
        rss_post = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024
        print(
            f"[worker pid={os.getpid()}] chunk={chunk_id} post fast_ic (rss={rss_post:.1f}MB, rows={0 if r.empty else len(r)})",
            flush=True,
        )
        rows = r.to_dict("records") if not r.empty else []
        return {
            "chunk_id": chunk_id,
            "n_factors": len(pan),
            "factor_first": first,
            "factor_last": last,
            "rows": rows,
            "error": None,
            "elapsed_s": time.time() - t_chunk,
        }
    except Exception as e:
        return {
            "chunk_id": chunk_id,
            "n_factors": len(pan),
            "factor_first": first,
            "factor_last": last,
            "rows": [],
            "error": f"{type(e).__name__}: {e}",
            "elapsed_s": time.time() - t_chunk,
        }


# ── Stale registry cleanup (Bug 11 from v3) ─────────────────────────


def _cleanup_stale_registry(existing: object, current_key: str) -> dict:
    if not isinstance(existing, dict):
        return {}
    cutoff = pd.Timestamp.now() - pd.Timedelta(days=_REGISTRY_STALE_AGE_DAYS)
    cleaned: dict = {}
    for k, v in existing.items():
        if not isinstance(v, dict):
            cleaned[k] = v
            continue
        promoted = v.get("promoted_at")
        if promoted is None:
            cleaned[k] = v
            continue
        try:
            if pd.Timestamp(promoted) >= cutoff:
                cleaned[k] = v
        except Exception:
            cleaned[k] = v
    return cleaned


# ── Schema-union factor list (Bug 12: 替代 v3 read_schema files[0])) ──


def _build_factor_list(
    start: str, end: str, min_files: int
) -> tuple[list[str], dict[str, int]]:
    """跨 files 收集因子名，按出现文件数 >= min_files 过滤。

    Returns (sorted_factor_names, file_count_map)
    """
    files = sorted(glob.glob("data_cache/factors/consolidated_v3/*/factors_*.parquet"))
    # 仅取落在 [start, end] 的文件
    start_pd = pd.Timestamp(start)
    end_pd = pd.Timestamp(end)
    kept: list[str] = []
    for f in files:
        date_str = Path(f).stem.replace("factors_", "")
        try:
            d = pd.Timestamp(date_str)
        except Exception:
            continue
        if start_pd <= d <= end_pd:
            kept.append(f)
    if not kept:
        raise SystemExit(f"No factor files in window {start}~{end}")

    logger.info(f"Scanning schema across {len(kept)} files (window {start}~{end})")
    factor_file_count: Counter = Counter()
    for f in kept:
        s = pq.read_schema(f)
        meta = {
            "date",
            "symbol",
            "__fragment_index",
            "__batch_index",
            "__last_in_fragment",
            "__filename",
        }
        cols = [c for c in s.names if c not in meta]
        for c in cols:
            factor_file_count[c] += 1

    # Bug B: 过滤非因子列（行业哑变量、ETF 专属因子等）
    factors = sorted(
        [
            k
            for k, v in factor_file_count.items()
            if v >= min_files and _is_meaningful_factor(k)
        ]
    )
    return factors, dict(factor_file_count)


# ── Main pipeline ───────────────────────────────────────────────────


def main() -> int:
    ap = argparse.ArgumentParser(description="Full factor IC scan v4")
    ap.add_argument("--start", default="2026-01-05")
    ap.add_argument("--end", default="2026-07-21")
    ap.add_argument(
        "--min-files",
        type=int,
        default=50,
        help="因子至少出现在 N 个文件中（默认 100/135 ≈ 稳健子集）",
    )
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--top-n", type=int, default=TOP_N)
    ap.add_argument("--chunk-size", type=int, default=CHUNK)
    ap.add_argument(
        "--min-dates",
        type=int,
        default=50,
        help="P1 排序时仅保留 n_dates >= 该值的因子进入 Top-N；"
        "防止稀疏因子（小样本 → IR 虚高）占走 top30。"
        "默认 50：约 50 个交易日的 IC 才被认为可比较。",
    )
    ap.add_argument(
        "--min-coverage",
        type=float,
        default=0.3,
        help="Top-N 候选需 coverage = n_stocks/market_total >= 该值；"
        "防止仅覆盖少数股票的因子（dt_strength ~8%%）顶上来。"
        "默认 0.3：约 30%% 全市场股票有值。",
    )
    ap.add_argument(
        "--dedup-corr",
        type=float,
        default=0.70,
        help="champions 阶段相关性阈值：|corr| >= 0.95 自动 drop（数学等价），"
        "|corr| >= 该值(默认 0.85) 仅在 high_corr_pairs.csv 标记，不 drop；"
        "设为 0 跳过整个 dedup。",
    )
    ap.add_argument(
        "--skip-trend",
        action="store_true",
        help="跳过 P5 trend_half_split (前后半段 IC-IR)",
    )
    ap.add_argument(
        "--skip-render", action="store_true", help="跳过 P6 full_eval.html 渲染"
    )
    ap.add_argument(
        "--trend-top-n",
        type=int,
        default=50,
        help="trend 计算只取 top-N 因子 (默认 50; 越大越慢)",
    )
    args = ap.parse_args()

    START = args.start
    END = args.end
    MIN_FILES = args.min_files
    N_WORKERS = max(1, args.workers)
    CHUNK_SIZE = max(1, args.chunk_size)
    TOPN = args.top_n
    MIN_DATES = max(0, args.min_dates)
    MIN_COVERAGE = max(0.0, args.min_coverage)
    DEDUP_CORR = max(0.0, args.dedup_corr)

    started_at = time.time()
    cache = FactorCache()

    # ── Build factor list (Bug 12) ──
    all_names, _file_counts = _build_factor_list(START, END, MIN_FILES)
    n_target = len(all_names)
    # Bug E: 启动时 RSS 检查
    import resource as _res

    _rss_mb = _res.getrusage(_res.RUSAGE_SELF).ru_maxrss / 1024 / 1024
    logger.info(
        f"Startup RSS: {_rss_mb:.0f} MB (workers={N_WORKERS}, factors={n_target})"
    )
    if _rss_mb > 4096:
        logger.warning("RSS > 4 GB at startup — may OOM. Consider --workers 2")
    # Bug D: 安装信号处理器
    _install_worker_cleanup(pool_ref := [None])

    logger.info(f"Factor target set: {n_target} (min_files >= {MIN_FILES})")
    if n_target == 0:
        logger.error("No factors met min-files threshold — aborting")
        return 1

    # ── Run scope (Bug 14): 取代硬编码 OUT_DIR ──
    with run_scope("evaluation", "full_scan", TEMP_EVALUATION_DIR) as ctx:
        out_dir = ctx.output_dir(TEMP_EVALUATION_DIR)
        # add file logger now we know out_dir
        _fh = logging.FileHandler(out_dir / "run.log", mode="w", encoding="utf-8")
        _fh.setFormatter(_fmt)
        logger.addHandler(_fh)
        ctx.set_result(
            {
                "stage": "init",
                "n_factors_target": n_target,
                "min_files": MIN_FILES,
                "start": START,
                "end": END,
            }
        )

        # ── Market data ──
        logger.info("Loading market panel...")
        ohlcv = cache.load_market_panel(START, END)
        close = ohlcv["close"]
        rets = close.shift(-1) / close - 1  # Bug 1: forward return
        n_market_stocks = int(close.shape[1])
        logger.info(
            f"Market: {close.shape}, dates {close.index.min()} ~ {close.index.max()} "
            f"(reference universe = {n_market_stocks} symbols)"
        )

        # ── P1: Streaming IC scan via multi-process ──
        t_p1 = time.time()
        # Split factor list into chunks
        chunks: list[list[str]] = [
            all_names[i : i + CHUNK_SIZE] for i in range(0, len(all_names), CHUNK_SIZE)
        ]
        logger.info(
            f"P1: {n_target} factors × {len(chunks)} chunks × {N_WORKERS} workers"
        )

        out_dir_checkpoints = out_dir / "checkpoints"
        out_dir_checkpoints.mkdir(parents=True, exist_ok=True)

        all_rows: list[dict] = []
        chunk_errors: list[dict] = []
        n_chunks_done = 0

        # v5: macOS spawn 模式下 multiprocessing.Pool 经常出现 BrokenPipe
        # （worker 完成后 put result 时主进程接收 pipe 莫名关闭），改用主进程
        # 串行计算。慢但稳。如要再尝试并行可改回 mp.Pool 路径。
        use_serial = N_WORKERS == 1  # 单 worker 走串行；多 worker 才用 Pool
        if use_serial:
            # 主进程内 lazy 加载一次 close + rets
            logger.info("Loading close/rets in main process (serial mode)")
            cache_main = FactorCache()
            ohlcv_main = cache_main.load_market_panel(START, END)
            close_main = ohlcv_main["close"]
            rets_main = close_main.shift(-1) / close_main - 1
            rss_main = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024
            logger.info(
                f"Main process loaded close: shape={close_main.shape}, rss={rss_main:.0f}MB"
            )
            for i, chunk in enumerate(chunks):
                logger.info(f"  serial chunk={i} start, {len(chunk)} factors")
                t_chunk_start = time.time()
                # 把 cache_main + rets_main 暂存到 worker 全局
                global _WORKER_CACHE_GB, _WORKER_RETS_GB
                _WORKER_CACHE_GB = cache_main
                _WORKER_RETS_GB = rets_main
                # 内联 worker 逻辑 (避免用 multiprocessing put)
                cid = i
                names = chunk
                pan: dict[str, pd.DataFrame] = {}
                for name in names:
                    try:
                        f = cache_main.get(name, START, END)
                        if f is not None and not f.empty and f.notna().sum().sum() > 0:
                            pan[name] = f
                    except Exception as e:
                        logger.warning(
                            f"  chunk={cid} load fail name={name!r} err={e!r}"
                        )
                if not pan:
                    n_chunks_done += 1
                    logger.info(
                        f"  chunk={cid} empty, elapsed {time.time() - t_chunk_start:.0f}s"
                    )
                    continue
                try:
                    r = fast_ic_eval(
                        pan, rets_main, min_dates=max(MIN_DATES, 10), min_stocks=30
                    )
                    rows = r.to_dict("records") if not r.empty else []
                    for r_row in rows:
                        r_row["_chunk_id"] = cid
                    all_rows.extend(rows)
                    pd.DataFrame(rows).to_csv(
                        out_dir_checkpoints / f"checkpoint_{cid:04d}.csv",
                        index=False,
                    )
                    logger.info(
                        f"  P1 [{n_chunks_done + 1}/{len(chunks)}] chunk={cid} rows={len(rows)}, "
                        f"{time.time() - t_chunk_start:.0f}s/chunk"
                    )
                except Exception as e:
                    chunk_errors.append(
                        {
                            "chunk_id": cid,
                            "factor_first": chunk[0] if chunk else None,
                            "factor_last": chunk[-1] if chunk else None,
                            "error": f"{type(e).__name__}: {e}",
                        }
                    )
                    logger.warning(f"  chunk={cid} eval fail: {e}")
                n_chunks_done += 1
                # 释放 pan 内存
                del pan
                gc.collect()
        else:
            # Note: worker lazy-loads close/rets on first chunk (v5 —
            # macOS spawn 模式下 init 阶段就预加载 ~700MB close 容易爆 RAM，
            # 改为 chunk 内 lazy init 可让 OS 在 chunk 间 GC 释放)
            with mp.Pool(N_WORKERS) as pool:
                pool_ref[0] = pool  # Bug D: wire pool ref for signal handler
                tasks = [
                    {
                        "chunk_id": i,
                        "factor_names": c,
                        "start": START,
                        "end": END,
                        "min_dates": MIN_DATES,
                    }
                    for i, c in enumerate(chunks)
                ]
                try:
                    for result in pool.imap_unordered(_worker_eval_chunk, tasks):
                        n_chunks_done += 1
                        cid = result["chunk_id"]
                        rows = result["rows"]
                        err = result["error"]
                        if err is not None:
                            chunk_errors.append(
                                {
                                    "chunk_id": cid,
                                    "factor_first": result["factor_first"],
                                    "factor_last": result["factor_last"],
                                    "error": err,
                                }
                            )
                        if rows:
                            for r in rows:
                                r["_chunk_id"] = cid
                            all_rows.extend(rows)
                            pd.DataFrame(rows).to_csv(
                                out_dir_checkpoints / f"checkpoint_{cid:04d}.csv",
                                index=False,
                            )
                        elapsed_chunk = result["elapsed_s"]
                        if n_chunks_done % 5 == 0 or n_chunks_done == len(tasks):
                            elapsed = time.time() - t_p1
                            n_valid = len(all_rows)
                            rate = n_chunks_done / max(elapsed, 1e-6)
                            eta_chunks = (len(tasks) - n_chunks_done) / max(rate, 1e-6)
                            logger.info(
                                f"  P1 [{n_chunks_done}/{len(tasks)}] chunk={cid} "
                                f"rows={len(rows)}, {elapsed_chunk:.1f}s/chunk, "
                                f"total {n_valid} valid, ETA {eta_chunks:.0f}s"
                            )
                        gc.collect()
                except KeyboardInterrupt:
                    logger.warning("P1 interrupted by user — partial results kept")
                    pool.terminate()

            # Bug B7: 检查 chunk 完成度 — imap_unordered 在 worker 异常时
            # 可能 silent 提前 end，导致部分 chunk 丢失但 exit_code 仍 0
            if n_chunks_done < len(chunks):
                logger.error(
                    f"P1 incomplete: {n_chunks_done}/{len(chunks)} chunks done "
                    f"({len(chunks) - n_chunks_done} missing) — aborting"
                )
                ctx.set_exit_code(1)
                ctx.set_result(
                    {
                        "stage": "p1_incomplete",
                        "n_chunks_done": n_chunks_done,
                        "n_chunks_total": len(chunks),
                        "n_chunk_errors": len(chunk_errors),
                    }
                )
                return 1

        if not all_rows:
            logger.error("P1 produced no results — aborting")
            ctx.set_exit_code(1)
            return 1

        # Sort by |ic_ir| descending (matches v3 semantics)
        results = pd.DataFrame(all_rows)
        # Drop helper col from sort key (kept in csv for audit)
        results = results.sort_values("ic_ir", key=abs, ascending=False).reset_index(
            drop=True
        )
        # Bug 18: 在排序/过滤前给每行加 coverage_proxy = n_stocks / market_total
        # n_stocks 是 factor 面板的列数（worker 阶段从 fast_ic_eval 返回），
        # 除以全市场股票列数 ≈ 该因子触达的股票比例。
        if "n_stocks" in results.columns and n_market_stocks > 0:
            results["coverage_proxy"] = results["n_stocks"].astype(float) / float(
                n_market_stocks
            )
        else:
            results["coverage_proxy"] = 1.0
        results.to_csv(out_dir / "results_p1.csv", index=False)
        n_p1_all = len(results)
        # Bug 18 + Bug 15: 先按 min-dates 过滤，再按 min-coverage 过滤
        if MIN_DATES > 0:
            results_top = results[results["n_dates"] >= MIN_DATES].reset_index(
                drop=True
            )
            logger.info(
                f"P1 min-dates filter (>= {MIN_DATES}): {n_p1_all} → {len(results_top)}"
            )
        else:
            results_top = results
        n_after_dates = len(results_top)
        if MIN_COVERAGE > 0:
            results_top = results_top[
                results_top["coverage_proxy"] >= MIN_COVERAGE
            ].reset_index(drop=True)
            logger.info(
                f"P1 min-coverage filter (>= {MIN_COVERAGE}): "
                f"{n_after_dates} → {len(results_top)}"
            )
        n_p1 = len(results_top)
        if n_p1 == 0:
            logger.error(f"Top-N filter: empty after min_dates={MIN_DATES}")
            ctx.set_exit_code(1)
            return 1
        # Save the filtered (Top-N eligible) results separately
        results_top.to_csv(out_dir / "results_p1_top.csv", index=False)
        if chunk_errors:
            pd.DataFrame(chunk_errors).to_csv(out_dir / "chunk_errors.csv", index=False)
            logger.warning(f"  P1 chunk errors: {len(chunk_errors)}/{len(tasks)}")
        logger.info(f"P1 done: {n_p1} valid factors, {time.time() - t_p1:.0f}s")

        ctx.set_result(
            {
                "stage": "p1_done",
                "n_factors_target": n_target,
                "n_factors_valid_all": n_p1_all,
                "n_factors_valid_filtered": n_p1,
                "min_files": MIN_FILES,
                "min_dates": MIN_DATES,
                "min_coverage": MIN_COVERAGE,
                "n_market_stocks": n_market_stocks,
                "start": START,
                "end": END,
                "n_workers": N_WORKERS,
                "n_chunk_errors": len(chunk_errors),
            }
        )

        # ── P2: Gate evaluation ──
        t_p2 = time.time()
        top = results_top.head(TOPN).copy()
        logger.info(
            f"P2: Gate eval for top {TOPN} factors (post min-dates={MIN_DATES})"
        )

        # 批量加载 top 因子面板，避免 P2 也走 N 次单因子 IO
        top_names = top["factor"].tolist()
        try:
            top_panels = cache.get_many(top_names, START, END, ohlcv_fallback=False)
        except Exception as e:
            logger.warning(f"P2 get_many fail: {e!r}")
            top_panels = {}

        # 一次性 fast_ic_eval 替代逐因子 FactorEval（~78s/因子 → ~1s 全部）
        p2_fast_results: pd.DataFrame | None = None
        try:
            valid_panels = {
                n: p
                for n, p in top_panels.items()
                if p is not None and isinstance(p, pd.DataFrame) and not p.empty
            }
            if valid_panels:
                p2_fast_results = fast_ic_eval(
                    valid_panels, rets, min_dates=10, min_stocks=30
                )
        except Exception as fe:
            logger.warning(
                f"P2 fast_ic_eval batch failed (fallback to P1 values): {fe}"
            )

        # Fix 5: FDR correction — BH-FDR (Benjamini-Hochberg)
        # Bonferroni is too conservative for factor screening; BH-FDR controls
        # the expected proportion of false discoveries among significant factors.
        # With 949 tests at q=0.05, BH-FDR threshold adapts to the empirical
        # p-value distribution rather than dividing alpha uniformly.
        p_values = top["ic_pvalue"].dropna().sort_values().reset_index(drop=True)
        n_tests = len(p_values)
        if n_tests > 0:
            bh_threshold = (p_values.index + 1) / n_tests * 0.05
            bh_fdr_alpha = (
                float(p_values[bh_threshold >= p_values.values].min())
                if (bh_threshold >= p_values.values).any()
                else 1.0
            )
        else:
            bh_fdr_alpha = 1.0
        fdr_alpha = bh_fdr_alpha
        logger.info(f"  Gate FDR alpha (BH-FDR): {fdr_alpha:.6f} (n_tests={n_tests})")
        gate_rows: list[dict] = []
        for _, row in top.iterrows():
            name = row["factor"]
            try:
                # 先查 top_panels（get_many 批量加载），没有再走单因子 fallback
                f = top_panels.get(name) if top_panels else None
                if f is None or (isinstance(f, pd.DataFrame) and f.empty):
                    f = cache.get(name, START, END)
                if f is None or (isinstance(f, pd.DataFrame) and f.empty):
                    gate_rows.append(
                        {"factor": name, "gate_pass": False, "reason": "no_data"}
                    )
                    continue
                common_d = f.index.intersection(rets.index)
                common_s = f.columns.intersection(rets.columns)
                f_aligned = f.loc[common_d, common_s]
                r_aligned = rets.loc[common_d, common_s]

                mean_ic: float | None = None
                ic_ir: float | None = None
                t_stat: float | None = None
                p_value: float | None = None
                coverage: float | None = None
                error_msg: str | None = None

                # 用 fast_ic_eval 批次结果（已在循环前统一计算，~1s 跑完 30 因子）
                # 如果 get_many 失败（top_panels 为空），直接用 P1 值
                try:
                    if p2_fast_results is not None and name in p2_fast_results.index:
                        fr = p2_fast_results.loc[name]
                        mean_ic = fr.get("ic_mean")
                        ic_ir = fr.get("ic_ir")  # fast_ic_eval 已输出真 IR (mean/std)
                        t_stat = fr.get("ic_t_stat")
                        p_value = fr.get("ic_pvalue")
                    else:
                        mean_ic = ic_ir = t_stat = None
                        p_value = None
                except Exception:
                    mean_ic = ic_ir = t_stat = None
                    p_value = None

                if mean_ic is None or (
                    isinstance(mean_ic, float) and np.isnan(mean_ic)
                ):
                    mean_ic = float(row.get("ic_mean", 0) or 0)
                if ic_ir is None or (isinstance(ic_ir, float) and np.isnan(ic_ir)):
                    ic_ir = float(row.get("ic_ir", 0) or 0)
                if t_stat is None or (isinstance(t_stat, float) and np.isnan(t_stat)):
                    t_stat = float(row.get("ic_t_stat", 0) or 0)
                if p_value is None or (
                    isinstance(p_value, float) and np.isnan(p_value)
                ):
                    _p1 = row.get("ic_pvalue", 1)
                    if _p1 is not None and not (
                        isinstance(_p1, float) and np.isnan(_p1)
                    ):
                        p_value = float(_p1)
                    else:
                        p_value = 1.0
                coverage = float(row.get("coverage_proxy", 0) or 0)
                n_dates = int(row.get("n_dates", 0) or 0)
                n_dates_ic = int(row.get("n_dates_ic", 0) or 0)
                limited_coverage = coverage < 0.5
                data_gap_pct = (
                    round(1.0 - (n_dates_ic / n_dates), 3) if n_dates > 0 else 1.0
                )

                gate_pass = (
                    abs(float(mean_ic or 0)) >= 0.02
                    and abs(float(ic_ir or 0)) >= 0.5
                    and abs(float(t_stat or 0)) >= 2.0
                    and float(coverage or 0) >= MIN_COVERAGE
                    and (p_value is not None and float(p_value) <= fdr_alpha)
                )
                rec = {
                    "factor": name,
                    "ic_mean": mean_ic,
                    "ic_ir": ic_ir,
                    "t_stat": t_stat,
                    "p_value": p_value,
                    "coverage_stock": coverage,
                    "gate_pass": gate_pass,
                    "fdr_alpha": fdr_alpha,
                    "limited_coverage": limited_coverage,
                    "data_gap_pct": data_gap_pct,
                }
                if error_msg is not None:
                    rec["error"] = error_msg
                gate_rows.append(rec)
            except Exception as e:
                gate_rows.append(
                    {
                        "factor": name,
                        "gate_pass": False,
                        "fdr_alpha": fdr_alpha,
                        "error": str(e)[:80],
                    }
                )

        gate_df = pd.DataFrame(gate_rows)
        gate_df.to_csv(out_dir / "gate_results.csv", index=False)
        n_pass = (
            int(gate_df["gate_pass"].sum()) if "gate_pass" in gate_df.columns else 0
        )
        logger.info(
            f"P2 done: {n_pass}/{len(gate_df)} passed gate, {time.time() - t_p2:.0f}s"
        )

        # ── P3+P4: Champions registry (v5: 加相关性去重) ──
        if "gate_pass" in gate_df.columns:
            passing = gate_df[gate_df["gate_pass"]]
        else:
            passing = pd.DataFrame()
        # Bug 19: 相关性去重 — |corr| > DEDUP_CORR 的因子，只保留 |IR| 最高的那个
        champions_raw: list[dict] = []
        for _, row in passing.iterrows():
            champions_raw.append(
                {
                    "name": row["factor"],
                    "ic_mean": float(row.get("ic_mean", 0) or 0),
                    "ic_ir": float(row.get("ic_ir", 0) or 0),
                    "t_stat": float(row.get("t_stat", 0) or 0),
                    "p_value": float(row.get("p_value", 0) or 0),
                    "coverage_stock": float(row.get("coverage_stock", 0) or 0),
                    "limited_coverage": bool(row.get("limited_coverage", False)),
                    "data_gap_pct": float(row.get("data_gap_pct", 0) or 0),
                    "promoted_at": pd.Timestamp.now().isoformat(),
                    "period": f"{START}~{END}",
                    "batch": out_dir.name,
                }
            )

        if DEDUP_CORR > 0 and len(champions_raw) >= 2:
            # Bug B4: 两档阈值
            #   >= 0.95  → 数学等价，自动 drop（如 rocp_50 vs rocr_50）
            #   >= DEDUP_CORR (默认 0.85) → 高度相关；不再 auto-drop，
            #   标记 high_corr_pair 报告并列，保留两份供后续 grilling
            EQUIV_CORR = 0.95
            champions_raw.sort(key=lambda c: abs(c["ic_ir"]), reverse=True)
            kept: list[dict] = []
            kept_panels: dict[str, pd.DataFrame] = {}
            high_corr_pairs: list[tuple[str, str, float]] = []
            for champ in champions_raw:
                name = champ["name"]
                try:
                    f = cache.get(name, START, END)
                except Exception:
                    f = None
                if f is None or f.empty:
                    logger.warning(f"  dedup: factor {name!r} no data — keep anyway")
                    kept.append(champ)
                    continue
                dup = False
                for kept_name, kept_f in kept_panels.items():
                    common_d = f.index.intersection(kept_f.index)
                    common_s = f.columns.intersection(kept_f.columns)
                    if len(common_d) < 20 or len(common_s) < 100:
                        continue
                    fa = f.loc[common_d, common_s]
                    fb = kept_f.loc[common_d, common_s]
                    # 取 both 非空的共同行做扁平 corr
                    stacked = pd.DataFrame(
                        {
                            "a": fa.stack(),
                            "b": fb.stack(),
                        }
                    )
                    stacked = stacked.dropna()
                    if len(stacked) < 500:
                        continue
                    # Bug C3: 用 Spearman 而非 Pearson — 排除单调变换的标度同因子
                    # Pearson 把 a vs k*a 当 corr=1.0 误判为等价；Spearman 看 rank
                    # 只把方向型等价判同，保留量级不同的同因子兄弟
                    c = float(stacked["a"].corr(stacked["b"], method="spearman"))
                    if abs(c) >= EQUIV_CORR:
                        logger.info(
                            f"  dedup: drop {name!r} (corr={c:+.3f} vs {kept_name!r}, EQUIV)"
                        )
                        dup = True
                        break
                    if abs(c) >= DEDUP_CORR:
                        # 不 drop，仅记录并列
                        high_corr_pairs.append((name, kept_name, c))
                if not dup:
                    kept.append(champ)
                    kept_panels[name] = f
            dropped = [c["name"] for c in champions_raw if c not in kept]
            champions = kept
            logger.info(
                f"P3 dedup (EQUIV≥{EQUIV_CORR} auto-drop, "
                f"high-corr≥{DEDUP_CORR} report-only): "
                f"{len(champions_raw)} → {len(champions)} (dropped {len(dropped)}), "
                f"high-corr pairs flagged: {len(high_corr_pairs)}"
            )
            # 长度对齐：kept/dropped 数量可能不等，对齐到 max(len(kept), len(dropped))
            n_kept = len(champions)
            n_dropped = len(dropped)
            n_row = max(n_kept, n_dropped)
            pd.DataFrame(
                {
                    "kept": [c["name"] for c in champions] + [""] * (n_row - n_kept),
                    "dropped": dropped + [""] * (n_row - n_dropped),
                }
            ).to_csv(out_dir / "champions_dedup.csv", index=False)
            # Bug B4: high-corr pairs 单独输出，供后续 grill
            if high_corr_pairs:
                pd.DataFrame(
                    high_corr_pairs, columns=["factor_a", "factor_b", "corr"]
                ).to_csv(out_dir / "high_corr_pairs.csv", index=False)
        else:
            champions = champions_raw
            pd.DataFrame({"kept": [c["name"] for c in champions]}).to_csv(
                out_dir / "champions_dedup.csv", index=False
            )

        registry_path = Path("data_cache/temp/champions/champions_registry.json")
        registry_path.parent.mkdir(parents=True, exist_ok=True)
        existing = {}
        if registry_path.exists():
            try:
                existing = json.loads(registry_path.read_text())
            except Exception:
                existing = {}
        existing = _cleanup_stale_registry(existing, out_dir.name)
        existing[out_dir.name] = {
            "promoted_at": pd.Timestamp.now().isoformat(),
            "period": f"{START}~{END}",
            "n_champions": len(champions),
            "champions": champions,
        }
        registry_path.write_text(json.dumps(existing, indent=2, default=str))
        logger.info(f"P3+P4: {len(champions)} champions → {registry_path}")

        _stable_path = Path(CHAMPIONS_REGISTRY_PATH)
        _stable_data: dict = {}
        if _stable_path.exists():
            try:
                _stable_data = json.loads(_stable_path.read_text())
            except Exception:
                _stable_data = {}
        _cleanup_stale_registry(_stable_data, out_dir.name)
        _stable_data["registry_version"] = _stable_data.get("registry_version", "1.0")
        _stable_data["last_updated"] = pd.Timestamp.now().isoformat()
        _stable_data[out_dir.name] = {
            "promoted_at": pd.Timestamp.now().isoformat(),
            "period": f"{START}~{END}",
            "n_champions": len(champions),
            "champions": champions,
        }
        _stable_path.parent.mkdir(parents=True, exist_ok=True)
        _stable_path.write_text(json.dumps(_stable_data, indent=2, default=str))
        logger.info(f"P4: sync {len(champions)} champions → stable {_stable_path}")

        # ── Report ──
        md: list[str] = [
            "# Full Factor IC Scan Report (v5)\n",
            f"**Period**: {START} ~ {END}\n",
            f"**Min-files threshold**: {MIN_FILES} (out of N factor files in window)\n",
            f"**Target factors scanned**: {n_target}\n",
            f"**Valid IC results (all)**: {n_p1_all}\n",
            f"**Valid IC results (after min-dates={MIN_DATES} & min-coverage={MIN_COVERAGE})**: {n_p1}\n",
            f"**Reference universe**: {n_market_stocks} symbols\n",
            f"**Workers**: {N_WORKERS}, chunk size: {CHUNK_SIZE}\n",
            f"**Time**: P1 {time.time() - t_p1:.0f}s, P2 {time.time() - t_p2:.0f}s, "
            f"total {time.time() - started_at:.0f}s\n",
            f"**Chunk errors**: {len(chunk_errors)}\n",
            f"**Dedup corr threshold**: {DEDUP_CORR}\n",
            f"**FDR alpha**: {fdr_alpha:.3e} (BH-FDR, n_tests={n_p1})\n",
            "**Gate criteria**: |IC_mean| >= 0.02, |true_IR| >= 0.5, |t_stat| >= 2.0, coverage >= MIN_COVERAGE, p_value <= FDR alpha\n\n",
            "## Top 30 by |IC_IR| (after min-dates & min-coverage filter)\n\n",
            "| Rank | Factor | IC Mean | IC IR | n_dates | n_stocks | coverage | Score |\n",
            "|------|--------|----------|--------|---------|----------|----------|-------|\n",
        ]
        for i, row in results_top.head(30).iterrows():
            md.append(
                f"| {i + 1} | {row['factor']} | {row['ic_mean']:.4f} | "
                f"{row['ic_ir']:.3f} | {int(row.get('n_dates', 0))} | "
                f"{int(row.get('n_stocks', 0))} | "
                f"{float(row.get('coverage_proxy', 0)):.2f} | "
                f"{row.get('score', 0):.1f} |\n"
            )

        md.append(f"\n## Gate Results ({n_pass}/{len(gate_df)} passed)\n\n")
        if not gate_df.empty:
            md.append(
                "| Factor | IC | IR | t_stat | p_value | FDR alpha | Coverage | Data Gap | Limited? | Pass? |\n|--------|-----|-----|-----|----------|-----------|----------|----------|----------|-------|\n"
            )
            for _, row in gate_df.iterrows():
                md.append(
                    f"| {row['factor']} | "
                    f"{row.get('ic_mean', 0) or 0:.4f} | "
                    f"{row.get('ic_ir', 0) or 0:.3f} | "
                    f"{row.get('t_stat', 0) or 0:.3f} | "
                    f"{row.get('p_value', 0) or 0:.2e} | "
                    f"{row.get('fdr_alpha', 0) or 0:.2e} | "
                    f"{row.get('coverage_stock', 0) or 0:.2f} | "
                    f"{row.get('data_gap_pct', 0) or 0:.1%} | "
                    f"{'⚠️' if row.get('limited_coverage') else ''} | "
                    f"{'✓' if row.get('gate_pass') else '✗'} |\n"
                )

        md.append(f"\n## Champions ({len(champions)})\n\n")
        if DEDUP_CORR > 0 and len(champions_raw) > len(champions):
            md.append(
                f"_After dedup: {len(champions_raw)} passing → "
                f"{len(champions)} kept (|corr| > {DEDUP_CORR})_\n\n"
            )
        low_cov_factors = []
        data_gap_factors = []
        for c in champions:
            cov = c.get("coverage_stock", 0) or 0
            dg = c.get("data_gap_pct", 0) or 0
            warn = " ⚠️" if cov < 0.5 else ""
            dg_warn = " 📉" if dg > 0.15 else ""
            if cov < 0.5:
                low_cov_factors.append(c["name"])
            if dg > 0.15:
                data_gap_factors.append((c["name"], dg))
            md.append(
                f"- {c['name']}: IC={c['ic_mean']:.4f}, "
                f"IR={c['ic_ir']:.3f}, cov={cov:.2f}, "
                f"data_gap={dg:.1%}{warn}{dg_warn}\n"
            )
        if low_cov_factors:
            md.append(
                "\n**Coverage note**: factors with coverage < 0.5 only have data "
                "for a subset of stocks, which may carry selection bias: "
                + ", ".join(low_cov_factors)
                + "\n"
            )
        if data_gap_factors:
            md.append(
                "\n**Data gap note**: factors with >15% zero-stock dates "
                "(source data unavailable or computation failed) may have "
                "unreliable IC estimates: "
                + ", ".join(f"{n} ({g:.0%})" for n, g in data_gap_factors)
                + "\n"
            )

        # Fix 1: P1 vs Gate IC comparison diagnostic
        if not gate_df.empty:
            p1_vs_gate = results_top.merge(
                gate_df[
                    ["factor", "ic_ir", "t_stat", "p_value", "fdr_alpha", "gate_pass"]
                ],
                on="factor",
                how="inner",
                suffixes=("_p1", "_gate"),
            )
            if "ic_ir_p1" in p1_vs_gate.columns and "ic_ir_gate" in p1_vs_gate.columns:
                p1_vs_gate["delta_ir"] = (
                    p1_vs_gate["ic_ir_gate"] - p1_vs_gate["ic_ir_p1"]
                )
                unstable = p1_vs_gate[p1_vs_gate["delta_ir"].abs() > 0.3].sort_values(
                    "delta_ir", key=abs, ascending=False
                )
                md.append("\n## P1 vs Gate IC Comparison\n\n")
                if len(unstable):
                    md.append(
                        f"**{len(unstable)} factors with large IC-IR change (|ΔIR| > 0.3):**\n\n"
                    )
                    md.append(
                        "| Factor | P1 IR | Gate IR | ΔIR | Gate |\n|--------|-------|---------|------|-------|\n"
                    )
                    for _, r in unstable.iterrows():
                        md.append(
                            f"| {r['factor']} | {r['ic_ir_p1']:.3f} | {r['ic_ir_gate']:.3f} | {r['delta_ir']:+.3f} | {'✓' if r.get('gate_pass') else '✗'} |\n"
                        )
                else:
                    md.append(
                        "No factors show significant IC-IR change between P1 and Gate.\n"
                    )

        # v3 comparison block
        v3_report = Path(
            "data_cache/temp/evaluation/full_scan_20260708/gate_results.csv"
        )
        if v3_report.exists():
            try:
                v3 = pd.read_csv(v3_report)
                v3_pass = set(v3[v3.get("gate_pass") == True]["factor"])  # noqa: E712
                v4_pass = {c["name"] for c in champions}
                overlap = v3_pass & v4_pass
                md.append("\n## v3 vs v4 Champion Overlap\n\n")
                md.append(f"- v3 passed: {len(v3_pass)}\n")
                md.append(f"- v4 passed: {len(v4_pass)}\n")
                md.append(f"- overlap: {len(overlap)}\n")
                md.append(f"- v3-only dropped: {sorted(v3_pass - v4_pass)}\n")
                md.append(f"- v4-only new:    {sorted(v4_pass - v3_pass)}\n")
            except Exception as e:
                md.append(f"\nv3 comparison failed: {e}\n")

        report_text = "".join(md)
        (out_dir / "report.md").write_text(report_text, encoding="utf-8")
        ctx.set_report(report_text)

        # ── P5: trend_half_split (前后半段 IC-IR 趋势) ──
        # 对 top-N 因子算前/后半段 IC-IR，输出 trend_half_split.csv
        # 失败不致命：HTML 渲染时缺 trend 列也能跑
        # 路径基于脚本位置，避免依赖 cwd
        repo_root = Path(__file__).resolve().parent.parent

        # 在 P5/P6 之前先 set 一份 result，避免子进程异常或被信号杀掉时 result.json 仍是 P1 状态
        # P5/P6 完成后会再次 set 覆盖；如果 P5/P6 异常或主进程被杀，至少保留了 P2/P3 的成果
        ctx.set_result(
            {
                "stage": "p3_done",
                "n_factors_target": n_target,
                "n_factors_valid_all": n_p1_all,
                "n_factors_valid_filtered": n_p1,
                "n_gate_pass": n_pass,
                "n_champions": len(champions),
                "trend_computed": False,
                "html_computed": False,
                "min_files": args.min_files,
                "min_dates": args.min_dates,
                "min_coverage": args.min_coverage,
                "dedup_corr": args.dedup_corr,
                "n_market_stocks": n_market_stocks,
                "start": START,
                "end": END,
                "n_workers": args.workers,
                "n_chunk_errors": len(chunk_errors),
                "outputs": sorted(p.name for p in out_dir.iterdir() if p.is_file()),
            }
        )
        if not args.skip_trend:
            try:
                import subprocess as _sp

                trend_script = repo_root / "scripts" / "debug" / "_trend_half_split.py"
                if trend_script.exists():
                    t_p5 = time.time()
                    logger.info(
                        f"P5: trend_half_split for top-{args.trend_top_n} factors"
                    )
                    cmd = [
                        sys.executable,
                        str(trend_script),
                        "--eval-dir",
                        str(out_dir.resolve()),
                        "--top-n",
                        str(args.trend_top_n),
                        "--start",
                        START,
                        "--end",
                        END,
                    ]
                    # 不 capture: 子进程进度透传到主 log
                    proc = _sp.run(cmd, cwd=str(repo_root))  # noqa: S603
                    if proc.returncode == 0:
                        logger.info(
                            f"P5 done: trend_half_split.csv, {time.time() - t_p5:.0f}s"
                        )
                    else:
                        logger.warning(f"P5 FAIL (rc={proc.returncode})")
                else:
                    logger.warning(f"P5 SKIP: {trend_script} not found")
            except Exception as e:
                logger.warning(f"P5 exception (non-fatal): {type(e).__name__}: {e}")

        # ── P6: 渲染 full_eval.html (合并所有 CSV + trend) ──
        # 输出单个 HTML，包含 Factor / Category / IC / trend / Gate / Champion
        if not args.skip_render:
            try:
                import subprocess as _sp

                render_script = (
                    repo_root / "scripts" / "debug" / "_full_eval_render_html.py"
                )
                if render_script.exists():
                    t_p6 = time.time()
                    period_str = f"{START} ~ {END}"
                    logger.info(f"P6: render full_eval.html (period={period_str})")
                    cmd = [
                        sys.executable,
                        str(render_script),
                        "--eval-dir",
                        str(out_dir.resolve()),
                        "--period",
                        period_str,
                    ]
                    proc = _sp.run(cmd, cwd=str(repo_root))  # noqa: S603
                    if proc.returncode == 0:
                        html_path = out_dir / "full_eval.html"
                        size_kb = (
                            html_path.stat().st_size / 1024 if html_path.exists() else 0
                        )
                        logger.info(
                            f"P6 done: full_eval.html ({size_kb:.0f} KB), {time.time() - t_p6:.0f}s"
                        )
                    else:
                        logger.warning(f"P6 FAIL (rc={proc.returncode})")
                else:
                    logger.warning(f"P6 SKIP: {render_script} not found")
            except Exception as e:
                logger.warning(f"P6 exception (non-fatal): {type(e).__name__}: {e}")

        # 最终 result.json：覆盖 P1 阶段的初始结果，记录全流程产出
        champions_path = out_dir / "champions_dedup.csv"
        gate_path = out_dir / "gate_results.csv"
        trend_path = out_dir / "trend_half_split.csv"
        html_path = out_dir / "full_eval.html"
        outputs = ["report.md", "result.json", "manifest.json", "run.log"]
        for p in (gate_path, champions_path, trend_path, html_path):
            if p.exists():
                outputs.append(p.name)
        ctx.set_result(
            {
                "stage": "all_done",
                "n_factors_target": n_target,
                "n_factors_valid_all": n_p1_all,
                "n_factors_valid_filtered": n_p1,
                "n_gate_pass": n_pass,
                "n_champions": len(champions),
                "trend_computed": trend_path.exists(),
                "html_computed": html_path.exists(),
                "min_files": args.min_files,
                "min_dates": args.min_dates,
                "min_coverage": args.min_coverage,
                "dedup_corr": args.dedup_corr,
                "n_market_stocks": n_market_stocks,
                "start": START,
                "end": END,
                "n_workers": args.workers,
                "n_chunk_errors": len(chunk_errors),
                "outputs": outputs,
            }
        )
        ctx.set_exit_code(0)
        logger.info("=== DONE v5 ===")
        logger.info(f"  out_dir = {out_dir}")
        logger.info(
            f"  P1 valid: {n_p1}, P2 pass: {n_pass}, champions: {len(champions)}"
        )
        logger.info(f"  Total {time.time() - started_at:.0f}s")
        return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except MemoryError as e:
        logger = logging.getLogger(__name__)
        logger.error(
            "OOM (Bug E): Out of memory — try --workers 2 or reduce date range. "
            "Error: %s",
            e,
        )
        sys.exit(2)
    except KeyboardInterrupt:
        logger = logging.getLogger(__name__)
        logger.warning("Interrupted by user.")
        sys.exit(130)
