#!/usr/bin/env python3
"""Benchmark: vectorized vs multi-threaded compute_batch.

Usage:
    uv run python scripts/bench_vectorize_vs_thread.py            # quick matrix
    uv run python scripts/bench_vectorize_vs_thread.py --profile  # detailed breakdown (S=10)
    uv run python scripts/bench_vectorize_vs_thread.py --large    # large sample (S=100, D=60)
"""

from __future__ import annotations

import logging
import os
import statistics
import sys
import time
from contextlib import contextmanager

for _name in [
    "analysis_v2.factors",
    "analysis_v2.factors.base",
    "analysis_v2.data",
    "analysis_v2.factor_batch",
    "analysis_v2.core",
]:
    logging.getLogger(_name).setLevel(logging.WARNING)

import analysis_v2.factors.technical  # noqa: F401
from analysis_v2.factors.base import FactorBase, FactorRegistry

END_DATE = "2026-05-15"
N_TRIALS = 3

VEC = [
    "ma_5",
    "ma_10",
    "ma_20",
    "ma_60",
    "ma_120",
    "ema_12",
    "ema_20",
    "ema_26",
    "MAC5",
    "MAC10",
    "MAC20",
    "emac_5",
    "emac_12",
    "emac_20",
]

# Thread factors with comparable computational complexity to vec factors
# (single-pass rolling ops, NOT multi-output like macd/kdj/boll)
THREAD = [
    "rsi_6",
    "rsi_14",
    "roc_6",
    "roc_10",
    "roc_20",
    "bias_5",
    "bias_6",
    "bias_10",
    "bias_20",
    "momentum_10",
    "vol_ratio",
]

SYMBOLS = [
    "000001.SZ",
    "000002.SZ",
    "000333.SZ",
    "000651.SZ",
    "000725.SZ",
    "000858.SZ",
    "600000.SH",
    "600036.SH",
    "600519.SH",
    "601318.SH",
    "000063.SZ",
    "000338.SZ",
    "000568.SZ",
    "000625.SZ",
    "000876.SZ",
    "600009.SH",
    "600104.SH",
    "600585.SH",
    "600809.SH",
    "600887.SH",
    "600900.SH",
    "601012.SH",
    "601166.SH",
    "601288.SH",
    "601398.SH",
    "601628.SH",
    "601668.SH",
    "601857.SH",
    "601888.SH",
    "601899.SH",
    "601919.SH",
    "601939.SH",
    "603259.SH",
    "603288.SH",
    "603799.SH",
    "002007.SZ",
    "002008.SZ",
    "002142.SZ",
    "002230.SZ",
    "002241.SZ",
    "002271.SZ",
    "002304.SZ",
    "002352.SZ",
    "002415.SZ",
    "002460.SZ",
    "002475.SZ",
    "002594.SZ",
    "002714.SZ",
    "002916.SZ",
    "300750.SZ",
    "300059.SZ",
    "300124.SZ",
    "300274.SZ",
    "300502.SZ",
    "300763.SZ",
    "600030.SH",
    "600048.SH",
    "600196.SH",
    "600276.SH",
    "600309.SH",
    "600436.SH",
    "600438.SH",
    "600690.SH",
    "601088.SH",
    "601211.SH",
    "601328.SH",
    "601390.SH",
    "601601.SH",
    "601688.SH",
    "601766.SH",
    "601818.SH",
    "601985.SH",
    "601988.SH",
    "603986.SH",
    "603993.SH",
    "000100.SZ",
    "000157.SZ",
    "000425.SZ",
    "000538.SZ",
    "000596.SZ",
    "000661.SZ",
    "000776.SZ",
    "000800.SZ",
    "000895.SZ",
    "000938.SZ",
    "000963.SZ",
    "000977.SZ",
    "002027.SZ",
    "002049.SZ",
    "002074.SZ",
    "002120.SZ",
    "002129.SZ",
    "002311.SZ",
    "300015.SZ",
    "300122.SZ",
    "300347.SZ",
    "300433.SZ",
    "300498.SZ",
    "300529.SZ",
    "300601.SZ",
]


def _pick(names: list[str], n: int) -> list[str]:
    result: list[str] = []
    while len(result) < n:
        result.extend(names[: n - len(result)])
    return result


@contextmanager
def _timer(label: str, store: dict[str, float]):
    t0 = time.perf_counter()
    yield
    store[label] = time.perf_counter() - t0


# ==================================================================
# Quick benchmark
# ==================================================================


def _run_benchmark() -> None:
    registered = set(FactorRegistry.list_factors())
    vec_c = [n for n in VEC if n in registered]
    thread_c = [n for n in THREAD if n in registered]
    print(f"Vec ({len(vec_c)}): {vec_c}")
    print(f"Thread ({len(thread_c)}): {thread_c}")
    print(
        f"cpu_count={os.cpu_count()}, "
        f"factor_workers=min(n,4,{os.cpu_count() or 8}), "
        f"stock_workers=cpu_count//4={max(1, (os.cpu_count() or 8) // 4)}\n"
    )

    print("Warming up ...")
    FactorRegistry.compute_factors_batch(
        names=["ma_5"], symbols=SYMBOLS[:10], end_date=END_DATE, count=60
    )
    FactorRegistry.compute_factors_batch(
        names=["rsi_6"], symbols=SYMBOLS[:10], end_date=END_DATE, count=60
    )
    print("  done\n")

    stock_counts = [1, 5, 10, 50, 100]
    day_counts = [1, 5, 10]
    factor_counts = [1, 5, 10]
    total = len(stock_counts) * len(day_counts) * len(factor_counts)

    results = []
    idx = 0
    for serial in [True, False]:
        mode = "serial" if serial else "parallel"
        for n_stocks in stock_counts:
            for n_days in day_counts:
                for n_factors in factor_counts:
                    idx += 1
                    syms = SYMBOLS[:n_stocks]
                    row = {
                        "n_stocks": n_stocks,
                        "n_days": n_days,
                        "n_factors": n_factors,
                        "mode": mode,
                    }

                    for label, names in [("vec", vec_c), ("thread", thread_c)]:
                        picked = _pick(names, n_factors)
                        times = []
                        for _ in range(N_TRIALS):
                            t0 = time.perf_counter()
                            try:
                                results_ = FactorRegistry.compute_factors_batch(
                                    names=picked,
                                    symbols=syms,
                                    end_date=END_DATE,
                                    count=n_days,
                                    serial=serial,
                                )
                            except Exception:
                                times.append(None)
                                continue
                            elapsed = time.perf_counter() - t0
                            total_nan = sum(
                                df.isna().sum().sum() for df in results_.values()
                            )
                            total_cells = sum(df.size for df in results_.values())
                            nan_r = total_nan / max(total_cells, 1)
                            times.append(elapsed)
                            if nan_r > 0.2:
                                row.setdefault("nan_warn", []).append(label)
                        valid = [t for t in times if t is not None]
                        if valid:
                            row[f"{label}_median"] = statistics.median(valid)
                        else:
                            row[f"{label}_median"] = 0.0

                    results.append(row)
                    vm, tm = row["vec_median"], row["thread_median"]
                    sp = f"{tm / vm:.1f}x" if vm and tm and vm > 0 else "-"
                    warns = (
                        f" NaN:{','.join(row['nan_warn'])}"
                        if row.get("nan_warn")
                        else ""
                    )
                    print(
                        f"  [{idx}/{total * 2}] S={n_stocks:3d} D={n_days:2d} "
                        f"F={n_factors:2d} {mode:8s} | "
                        f"vec={vm:.3f}s thread={tm:.3f}s | {sp}{warns}"
                    )

    print("\n" + "=" * 72)
    print("## Results")
    print(f"end_date={END_DATE}  trials={N_TRIALS}\n")
    print("| Stocks | Days | Factors | Mode     | Vec (s) | Thread (s) | Speedup |")
    print("|--------|------|---------|----------|---------|------------|---------|")
    for r in results:
        vm, tm = r.get("vec_median"), r.get("thread_median")
        sp = f"{tm / vm:.1f}x" if vm and tm and vm > 0 else "-"
        print(
            f"| {r['n_stocks']:6d} | {r['n_days']:4d} | {r['n_factors']:7d} | "
            f"{r['mode']:8s} | {vm:.3f} | {tm:.3f} | {sp:>7s} |"
        )

    all_sp = []
    for r in results:
        vm, tm = r.get("vec_median"), r.get("thread_median")
        if vm and tm and vm > 0:
            all_sp.append((r["n_factors"], r["mode"], tm / vm))

    print("\n## Speedup by factor count")
    for nf in sorted(set(x[0] for x in all_sp)):
        vals = [v for f, m, v in all_sp if f == nf]
        print(
            f"  F={nf:2d}: avg {statistics.mean(vals):.1f}x "
            f"({min(vals):.1f}x-{max(vals):.1f}x)"
        )

    print("\n## Speedup by mode")
    for mode in sorted(set(x[1] for x in all_sp)):
        vals = [v for f, m, v in all_sp if m == mode]
        print(
            f"  {mode:8s}: avg {statistics.mean(vals):.1f}x "
            f"({min(vals):.1f}x-{max(vals):.1f}x)"
        )

    sp_vals = [v for _, _, v in all_sp]
    print("\n## Key takeaways")
    print(f"  Overall avg speedup: {statistics.mean(sp_vals):.1f}x")
    print(f"  Vec faster in {sum(1 for v in sp_vals if v > 1)}/{len(sp_vals)} combos")
    print(f"  Best: {max(sp_vals):.1f}x, worst: {min(sp_vals):.1f}x")


# ==================================================================
# Detailed profile (--profile)
# ==================================================================


def _detailed_profile() -> None:
    """Phased timing: measure I/O vs compute cleanly, no overlapping timers.

    Strategy: instead of monkey-patching internal methods (which causes timer
    overlap because compute_factors_batch uses ThreadPoolExecutor internally
    when n_factors > 4), we measure at the granularity of whole
    compute_factors_batch calls, and separately time the shared panel build.
    """
    from analysis_v2.factors._panel_ctx import clear_batch_ctx

    n_stocks, n_days, n_factors = 10, 10, 5
    syms = SYMBOLS[:n_stocks]

    registered = set(FactorRegistry.list_factors())
    vec_c = [n for n in VEC if n in registered]
    thread_c = [n for n in THREAD if n in registered]
    vec_picked = _pick(vec_c, n_factors)
    thread_picked = _pick(thread_c, n_factors)

    print(f"\nProfile: S={n_stocks} D={n_days} F={n_factors}")
    print(f"  vec:    {vec_picked}")
    print(f"  thread: {thread_picked}")
    print(f"  cpu_count={os.cpu_count()}")
    print(f"  stock_workers=cpu//4={max(1, (os.cpu_count() or 8) // 4)}")
    print(
        "  NOTE: n_factors=5 > 4, so compute_factors_batch uses "
        "ThreadPoolExecutor(min(5,4,cpu)=4) at factor level\n"
    )

    # ---- Measure build_panel separately ----
    t = {}
    with _timer("build_panel (standalone)", t):
        ctx = FactorRegistry._build_shared_panel_ctx(
            syms,
            None,
            END_DATE,
            0,
            count=n_days,
        )
    print(f"  build_panel (standalone, cold): {t['build_panel (standalone)']:.3f}s")

    # re-measure after warm
    clear_batch_ctx()
    with _timer("build_panel (warm cache)", t):
        ctx = FactorRegistry._build_shared_panel_ctx(
            syms,
            None,
            END_DATE,
            0,
            count=n_days,
        )
    print(f"  build_panel (standalone, warm):  {t['build_panel (warm cache)']:.3f}s")

    # ---- Scenarios ----
    # Enable INFO to see per-factor timing from the existing logging
    logging.getLogger("analysis_v2.factors.base").setLevel(logging.INFO)

    def _run(label, names, force_thread=False, serial=True):
        clear_batch_ctx()

        # Monkey-patch vec factors → FactorBase.compute_batch for "same factors" test
        saved = {}
        if force_thread:
            for vn in names:
                f = FactorRegistry.get(vn)
                if f and "compute_batch" in type(f).__dict__:
                    saved[vn] = type(f).compute_batch
                    type(f).compute_batch = FactorBase.compute_batch

        t0 = time.perf_counter()
        results = FactorRegistry.compute_factors_batch(
            names=names,
            symbols=syms,
            end_date=END_DATE,
            count=n_days,
            serial=serial,
        )
        total = time.perf_counter() - t0

        for vn, orig_cb in saved.items():
            type(FactorRegistry.get(vn)).compute_batch = orig_cb

        total_rows = sum(len(df) for df in results.values())
        print(f"    → {label}:  {total:.3f}s  (rows={total_rows})")

        return {"total": total, "label": label}

    print(f"\n{'=' * 60}")
    print("Scenarios (timing includes I/O + compute + assembly):")
    print(f"{'=' * 60}")

    r1 = _run("1) Vec serial     (numba, shared ctx, serial=True)", vec_picked)
    r2 = _run(
        "2) Vec→thread ser (SAME factors, forced per-stock, serial=True)",
        vec_picked,
        force_thread=True,
    )
    r3 = _run("3) Thread native  (rsi/roc/bias, serial=True)", thread_picked)
    r4 = _run(
        "4) Vec parallel   (numba, stock threads, serial=False)",
        vec_picked,
        serial=False,
    )
    r5 = _run(
        "5) Vec→thread par (SAME factors, per-stock ThreadPool, serial=False)",
        vec_picked,
        force_thread=True,
        serial=False,
    )

    # ---- Summary ----
    print(f"\n{'=' * 72}")
    print("## Profile Summary")
    print(f"{'=' * 72}")
    build_cold = t["build_panel (standalone)"]
    print(f"  build_panel (I/O, cold): {build_cold:.3f}s  ← one-time cost")
    print(f"  build_panel (I/O, warm): {t['build_panel (warm cache)']:.3f}s")
    print()
    for r in [r1, r2, r3, r4, r5]:
        compute = r["total"] - build_cold
        print(f"  {r['label']}")
        print(
            f"    total={r['total']:.3f}s  "
            f"(I/O≈{build_cold:.3f}s + compute≈{compute:.3f}s)"
        )

    # ---- Key insights ----
    print("\n### Key Observations")
    s2 = r2["total"] / r1["total"] if r1["total"] > 0 else 0
    print(
        f"  1. SAME factors, serial: vec={r1['total']:.3f}s vs "
        f"forced-thread={r2['total']:.3f}s = {s2:.1f}x"
    )
    print("     Vec: 1 bulk I/O → numba on panel → vec_to_wide")
    print("     Thread: 1 bulk I/O (shared ctx) + N×M per-stock I/O + per-stock pandas")
    print("  2. Parallel (serial=False) at stock level:")
    print(
        f"     vec={r4['total']:.3f}s vs thread={r5['total']:.3f}s "
        f"= {r5['total'] / r4['total']:.1f}x"
        if r4["total"] > 0
        else ""
    )
    print(
        "  3. Thread path bottleneck: each stock's compute() calls "
        "get_stock_daily(single) individually."
    )
    print(
        f"     {n_stocks} stocks × {n_factors} factors = "
        f"{n_stocks * n_factors} individual parquet scans"
    )
    print("     vs vec path: 1 scan for all stocks")
    print(
        "  4. Factor-level ThreadPool (n_factors>4) + stock-level "
        "ThreadPool (serial=False) = nested pools → thread oversubscription"
    )


# ==================================================================


def _large_profile() -> None:
    """Large sample test: 100 stocks, 60 days, 10 factors.

    Compare:
    1. Vectorized: panel_utils (all stocks at once, pandas groupby)
    2. Threaded: per-stock FactorBase.compute_batch (ThreadPoolExecutor)
    """
    from analysis_v2.factor_batch.panel_utils import (
        compute_ma_ema_factors,
        compute_oscillator_factors,
    )
    from analysis_v2.factors._panel_ctx import clear_batch_ctx

    n_stocks, n_days, n_factors = 100, 60, 10
    syms = SYMBOLS[:n_stocks]

    print(f"\n{'=' * 72}")
    print(f"LARGE SAMPLE PROFILE: S={n_stocks} D={n_days} F={n_factors}")
    print(f"{'=' * 72}")
    print(f"  cpu_count={os.cpu_count()}")
    print(f"  stock_workers=cpu//4={max(1, (os.cpu_count() or 8) // 4)}")
    print()

    # ---- Build shared panel (cold vs warm) ----
    print("Building shared panel...")
    t_panel = {}
    with _timer("build_panel_cold", t_panel):
        panel_cold = FactorRegistry._build_shared_panel_ctx(
            syms,
            None,
            END_DATE,
            0,
            count=n_days,
        )
    build_cold = t_panel["build_panel_cold"]
    print(f"  build_panel (cold): {build_cold:.3f}s")

    # warm measurement
    clear_batch_ctx()
    with _timer("build_panel_warm", t_panel):
        panel_warm = FactorRegistry._build_shared_panel_ctx(
            syms,
            None,
            END_DATE,
            0,
            count=n_days,
        )
    build_warm = t_panel["build_panel_warm"]
    print(f"  build_panel (warm): {build_warm:.3f}s")

    # Get panel DataFrame
    panel_df = panel_warm.daily
    if hasattr(panel_df, "reset_index"):
        panel_df = panel_df.reset_index(drop=True)

    print(f"  Panel: {len(panel_df)} rows, {panel_df['symbol'].nunique()} symbols\n")

    # ---- Prepare same factors for both paths ----
    # For fair comparison, only keep last `n_days` dates in vec output
    panel_dates = sorted(panel_df["date"].unique())
    cutoff_date = panel_dates[-n_days] if len(panel_dates) >= n_days else panel_dates[0]
    panel_df_filtered = (
        panel_df[panel_df["date"] >= cutoff_date].copy().reset_index(drop=True)
    )
    print(
        f"  Filtered panel: {len(panel_df_filtered)} rows (last {n_days} trading days)\n"
    )

    # RSI factors for both paths
    rsi_factors = ["rsi_6", "rsi_14"]

    # MA factors for both paths
    ma_factors = [
        "ma_5",
        "ma_10",
        "ma_20",
        "ma_60",
        "ma_120",
        "ema_12",
        "ema_20",
        "ema_26",
        "MAC5",
        "MAC10",
    ]
    ma_factors = ma_factors[:n_factors]

    # ---- Test 1: Vectorized (panel_utils) ----
    print("## Test 1: Vectorized (panel_utils, single call)")
    print("-" * 72)

    t_vec = {}
    with _timer("vec_ma", t_vec):
        df_ma = compute_ma_ema_factors(
            panel_df_filtered, only_columns=frozenset(ma_factors)
        )
    t_ma_vec = t_vec["vec_ma"]

    with _timer("vec_rsi", t_vec):
        df_rsi = compute_oscillator_factors(
            panel_df_filtered, only_columns=frozenset(rsi_factors)
        )
    t_rsi_vec = t_vec["vec_rsi"]

    print(f"  vec (ma_ema): {t_ma_vec:.3f}s, output shape: {df_ma.shape}")
    print(f"  vec (oscillators/rsi): {t_rsi_vec:.3f}s, output shape: {df_rsi.shape}")

    # ---- Test 2: Threaded (per-stock compute_batch) ----
    print("\n## Test 2: Threaded (per-stock, ThreadPoolExecutor)")
    print("-" * 72)

    # Warm up cache first
    clear_batch_ctx()
    _ = FactorRegistry._build_shared_panel_ctx(syms, None, END_DATE, 0, count=n_days)

    t_thread = {}

    # Threaded MA (using registered factors)
    with _timer("thread_ma", t_thread):
        df_thread_ma = FactorRegistry.compute_factors_batch(
            names=ma_factors,
            symbols=syms,
            end_date=END_DATE,
            count=n_days,
            serial=False,
        )
    t_ma_thread = t_thread["thread_ma"]

    # Threaded RSI
    with _timer("thread_rsi", t_thread):
        df_thread_rsi = FactorRegistry.compute_factors_batch(
            names=rsi_factors,
            symbols=syms,
            end_date=END_DATE,
            count=n_days,
            serial=False,
        )
    t_rsi_thread = t_thread["thread_rsi"]

    thread_ma_shape = (
        df_thread_ma[ma_factors[0]].shape if ma_factors[0] in df_thread_ma else "N/A"
    )
    thread_rsi_shape = (
        df_thread_rsi[rsi_factors[0]].shape
        if rsi_factors[0] in df_thread_rsi
        else "N/A"
    )
    print(f"  thread (ma_ema): {t_ma_thread:.3f}s, output shape: {thread_ma_shape}")
    print(f"  thread (rsi): {t_rsi_thread:.3f}s, output shape: {thread_rsi_shape}")

    # ---- Test 3: Vectorized all at once ----
    print("\n## Test 3: Vectorized all factors together")
    print("-" * 72)

    all_vec_factors = ma_factors + rsi_factors
    t_all_vec = {}

    with _timer("all_vec", t_all_vec):
        df_all = compute_ma_ema_factors(
            panel_df_filtered, only_columns=frozenset(all_vec_factors)
        )
        df_all2 = compute_oscillator_factors(
            panel_df_filtered, only_columns=frozenset(all_vec_factors)
        )
        # Merge
        df_all_merged = df_all.merge(df_all2, on=["date", "symbol"], how="outer")
    t_vec_all = t_all_vec["all_vec"]

    print(f"  vec (all): {t_vec_all:.3f}s, output shape: {df_all_merged.shape}")

    # ---- Summary ----
    print(f"\n{'=' * 72}")
    print("## Summary")
    print(f"{'=' * 72}")

    def _sp(v1, v2):
        return f"{v2 / v1:.2f}x" if v1 > 0 else "-"

    print("\nBuild Panel (I/O):")
    print(f"  cold: {build_cold:.3f}s")
    print(f"  warm: {build_warm:.3f}s")

    print("\nFactor Computation (same factors, warm cache):")
    print("| Path     | MA/EMA (s) | Speedup | RSI (s)  | Speedup |")
    print("|----------|-----------|---------|----------|---------|")
    print(f"| Vec      | {t_ma_vec:.3f}     |   -     | {t_rsi_vec:.3f}   |   -     |")
    print(
        f"| Thread   | {t_ma_thread:.3f}     | {_sp(t_ma_vec, t_ma_thread):>6} | {t_rsi_thread:.3f}   | {_sp(t_rsi_vec, t_rsi_thread):>6} |"
    )

    print("\n## Key Insights")
    print("  1. Vectorized (panel_utils): batch compute ALL stocks at once")
    print("     - Single pandas groupby, no threading overhead")
    print("     - Benefits: O(stocks) operations → O(1) bulk numpy ops")
    print("  2. Threaded (FactorBase.compute_batch): per-stock loop")
    print("     - Each stock: I/O + compute + assembly")
    print("     - Thread pool for parallelism, but GIL limits CPU-bound work")
    print("  3. Same factors comparison:")
    print(
        f"     - MA/EMA: vec={t_ma_vec:.3f}s vs thread={t_ma_thread:.3f}s = {_sp(t_ma_vec, t_ma_thread)}"
    )
    print(
        f"     - RSI:    vec={t_rsi_vec:.3f}s vs thread={t_rsi_thread:.3f}s = {_sp(t_rsi_vec, t_rsi_thread)}"
    )


def main() -> None:
    if "--profile" in sys.argv:
        logging.getLogger("analysis_v2.factors.base").setLevel(logging.INFO)
        _detailed_profile()
    elif "--large" in sys.argv:
        logging.getLogger("analysis_v2.factors.base").setLevel(logging.WARNING)
        _large_profile()
    else:
        _run_benchmark()


if __name__ == "__main__":
    main()
