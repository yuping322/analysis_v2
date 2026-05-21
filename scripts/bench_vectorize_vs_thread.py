#!/usr/bin/env python3
"""Benchmark: vectorized vs multi-threaded compute_batch performance.

Compares compute_batch timing for:
  A_vec:   vectorized factors (PanelContext + numba _group_rolling)
  B_thread: multi-threaded factors (FactorBase ThreadPoolExecutor per-stock)

Note: both paths always load >= 250 days of underlying data (hard minimum
in get_or_create_ctx / compute), so the "days" parameter only affects the
output window size, not I/O volume. The main variable is stock count.

Usage:
    uv run python scripts/bench_vectorize_vs_thread.py
"""

from __future__ import annotations

import logging
import statistics
import sys
import time

for _name in [
    "analysis_v2.factors", "analysis_v2.factors.base",
    "analysis_v2.data", "analysis_v2.factor_batch", "analysis_v2.core",
]:
    logging.getLogger(_name).setLevel(logging.WARNING)

from analysis_v2.factors.base import FactorRegistry
import analysis_v2.factors.technical  # noqa: F401  # trigger registration

END_DATE = "2026-05-15"
N_TRIALS = 3

VEC_CANDIDATES = [
    "ma_5", "ma_10", "ma_20", "ma_60", "ma_120",
    "ema_12", "ema_20", "ema_26",
    "MAC5", "MAC10", "MAC20",
    "emac_5", "emac_12", "emac_20",
]

THREAD_CANDIDATES = [
    "macd", "rsi_6", "rsi_14", "kdj", "boll",
    "atr_14", "atr_6",
    "roc_10", "roc_20",
    "bias_6", "bias_10", "bias_20",
    "momentum_10", "vol_ratio", "amount_ratio",
]

# Hardcoded known-good liquid stocks (avoids slow data validation I/O).
SYMBOLS = [
    "000001.SZ", "000002.SZ", "000333.SZ", "000651.SZ", "000725.SZ",
    "000858.SZ", "600000.SH", "600036.SH", "600519.SH", "601318.SH",
    "000063.SZ", "000338.SZ", "000568.SZ", "000625.SZ", "000876.SZ",
    "600009.SH", "600104.SH", "600585.SH", "600809.SH", "600887.SH",
    "600900.SH", "601012.SH", "601166.SH", "601288.SH", "601398.SH",
    "601628.SH", "601668.SH", "601857.SH", "601888.SH", "601899.SH",
    "601919.SH", "601939.SH", "603259.SH", "603288.SH", "603799.SH",
    "002007.SZ", "002008.SZ", "002142.SZ", "002230.SZ", "002241.SZ",
    "002271.SZ", "002304.SZ", "002352.SZ", "002415.SZ", "002460.SZ",
    "002475.SZ", "002594.SZ", "002714.SZ", "002916.SZ", "300750.SZ",
    "300059.SZ", "300124.SZ", "300274.SZ", "300502.SZ", "300763.SZ",
    "600030.SH", "600048.SH", "600196.SH", "600276.SH", "600309.SH",
    "600436.SH", "600438.SH", "600690.SH", "601088.SH", "601211.SH",
    "601328.SH", "601390.SH", "601601.SH", "601688.SH", "601766.SH",
    "601818.SH", "601985.SH", "601988.SH", "603986.SH", "603993.SH",
    "000100.SZ", "000157.SZ", "000425.SZ", "000538.SZ", "000596.SZ",
    "000661.SZ", "000776.SZ", "000800.SZ", "000895.SZ", "000938.SZ",
    "000963.SZ", "000977.SZ", "002027.SZ", "002049.SZ", "002074.SZ",
    "002120.SZ", "002129.SZ", "002311.SZ", "300015.SZ", "300122.SZ",
    "300347.SZ", "300433.SZ", "300498.SZ", "300529.SZ", "300601.SZ",
]


def _pick(names: list[str], n: int) -> list[str]:
    result = []
    while len(result) < n:
        result.extend(names[: n - len(result)])
    return result


def _trial(factor_names: list[str], symbols: list[str], day_count: int) -> dict:
    t0 = time.perf_counter()
    try:
        results = FactorRegistry.compute_factors_batch(
            names=factor_names,
            symbols=symbols,
            end_date=END_DATE,
            count=day_count,
            serial=True,
        )
    except Exception as exc:
        return {"elapsed": time.perf_counter() - t0, "error": str(exc)}

    elapsed = time.perf_counter() - t0
    total_rows = sum(len(df) for df in results.values())
    total_nan = sum(df.isna().sum().sum() for df in results.values())
    total_cells = sum(df.size for df in results.values())
    nan_ratio = total_nan / max(total_cells, 1)
    return {"elapsed": elapsed, "total_rows": total_rows, "nan_ratio": nan_ratio}


def main() -> None:
    # --- verify candidates ---
    registered = set(FactorRegistry.list_factors())
    vec_c = [n for n in VEC_CANDIDATES if n in registered]
    thread_c = [n for n in THREAD_CANDIDATES if n in registered]
    print(f"Vec candidates: {len(vec_c)}  Thread candidates: {len(thread_c)}")
    if not vec_c or not thread_c:
        print("ERROR: no factor candidates")
        sys.exit(1)

    # --- warmup: compile numba JIT + fill session cache ---
    print("Warming up (vec + thread, 10 stocks, 60 days) ...")
    t0 = time.perf_counter()
    FactorRegistry.compute_factors_batch(
        names=["ma_5"], symbols=SYMBOLS[:10], end_date=END_DATE, count=60,
        serial=True,
    )
    FactorRegistry.compute_factors_batch(
        names=["macd"], symbols=SYMBOLS[:10], end_date=END_DATE, count=60,
        serial=True,
    )
    print(f"  Warmup done in {time.perf_counter() - t0:.1f}s\n")

    # --- benchmark ---
    stock_counts = [1, 5, 10, 50, 100]
    day_counts = [1, 5, 10]
    factor_counts = [1, 5, 10]
    total = len(stock_counts) * len(day_counts) * len(factor_counts)

    results = []
    idx = 0
    for n_stocks in stock_counts:
        for n_days in day_counts:
            for n_factors in factor_counts:
                idx += 1
                syms = SYMBOLS[:n_stocks]
                row = {"n_stocks": n_stocks, "n_days": n_days,
                       "n_factors": n_factors}

                for label, names in [
                    ("vec", vec_c),
                    ("thread", thread_c),
                    ("mixed", vec_c[: max(1, n_factors // 2)]
                             + thread_c[: max(1, n_factors - n_factors // 2)]),
                ]:
                    picked = _pick(names, n_factors)
                    times = []
                    for _ in range(N_TRIALS):
                        r = _trial(picked, syms, n_days)
                        times.append(r["elapsed"])
                        if r.get("nan_ratio", 0) > 0.2:
                            row.setdefault("nan_warn", []).append(
                                f"{label}({r['nan_ratio']:.0%})")

                    row[f"{label}_median"] = statistics.median(times)
                    row[f"{label}_min"] = min(times)

                results.append(row)

                parts = []
                for label in ["vec", "thread", "mixed"]:
                    parts.append(f"{label}={row[f'{label}_median']:.2f}s")
                vm = row["vec_median"]
                tm = row["thread_median"]
                sp = f" {tm/vm:.1f}x" if vm and tm and vm > 0 else ""
                warns = f" ⚠{','.join(row.get('nan_warn', []))}" if "nan_warn" in row else ""
                print(f"  [{idx}/{total}] S={n_stocks:3d} D={n_days:2d} F={n_factors:2d}"
                      f" | {' | '.join(parts)} |{sp}{warns}")

    # --- report ---
    print("\n" + "=" * 72)
    print("## Results")
    print(f"end_date={END_DATE}  trials={N_TRIALS}")
    print()
    print("| Stocks | Days | Factors | Vec (s) | Thread (s) | Mixed (s) | Speedup |")
    print("|--------|------|---------|---------|------------|-----------|---------|")

    for r in results:
        vm, tm, mm = r.get("vec_median"), r.get("thread_median"), r.get("mixed_median")
        sp = f"{tm/vm:.1f}x" if vm and tm and vm > 0 else "-"
        warns = f" ⚠{','.join(r['nan_warn'])}" if "nan_warn" in r else ""
        print(f"| {r['n_stocks']:6d} | {r['n_days']:4d} | {r['n_factors']:7d} | "
              f"{vm:.3f} | {tm:.3f} | {mm:.3f} | {sp:>7s} |{warns}")

    # --- conclusions ---
    print()
    print("## Conclusions")
    all_sp = []
    for r in results:
        vm, tm = r.get("vec_median"), r.get("thread_median")
        if vm and tm and vm > 0:
            all_sp.append((r["n_stocks"], r["n_days"], r["n_factors"], tm / vm))

    # By stock count.
    by_s = {}
    for ns, nd, nf, sp in all_sp:
        by_s.setdefault(ns, []).append(sp)
    print("\n### Speedup by stock count (thread/vec, higher = vec faster)")
    for ns in sorted(by_s):
        vals = by_s[ns]
        print(f"- **{ns:3d} stocks**: avg {statistics.mean(vals):.1f}x "
              f"({min(vals):.1f}x–{max(vals):.1f}x)")

    # By day count.
    by_d = {}
    for ns, nd, nf, sp in all_sp:
        by_d.setdefault(nd, []).append(sp)
    print("\n### Speedup by day count")
    for nd in sorted(by_d):
        vals = by_d[nd]
        print(f"- **{nd:3d} days**: avg {statistics.mean(vals):.1f}x "
              f"({min(vals):.1f}x–{max(vals):.1f}x)")

    # By factor count.
    by_f = {}
    for ns, nd, nf, sp in all_sp:
        by_f.setdefault(nf, []).append(sp)
    print("\n### Speedup by factor count")
    for nf in sorted(by_f):
        vals = by_f[nf]
        print(f"- **{nf:3d} factors**: avg {statistics.mean(vals):.1f}x "
              f"({min(vals):.1f}x–{max(vals):.1f}x)")

    print(f"\n### Key takeaways")
    sp_vals = [v for _, _, _, v in all_sp]
    print(f"- Overall avg speedup: **{statistics.mean(sp_vals):.1f}x**")
    vec_wins = sum(1 for v in sp_vals if v > 1.0)
    print(f"- Vec faster in **{vec_wins}/{len(sp_vals)}** combos "
          f"(thread faster in {len(sp_vals)-vec_wins})")
    print(f"- Best: **{max(sp_vals):.1f}x**, worst: **{min(sp_vals):.1f}x**")
    print(f"- Note: both paths load >=250d raw data regardless of 'days' param. "
          f"The 'days' value only limits output rows. Main lever is stock count.")


if __name__ == "__main__":
    main()
