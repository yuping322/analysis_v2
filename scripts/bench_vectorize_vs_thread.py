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
    uv run python scripts/bench_vectorize_vs_thread.py --profile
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

# ── TRACE: monitor compute_batch changes ──
_orig_cb_dispatch = FactorRegistry.compute_batch.__func__
import traceback as _tb
def _traced_cb_dispatch(cls, name, symbols, **kwargs):
    factor = FactorRegistry._FactorRegistry__factors.get(name)
    if factor:
        cb = factor.compute_batch
        cb_func = getattr(cb, '__func__', cb)
        from analysis_v2.factors.base import FactorBase
        if cb_func is FactorBase.compute_batch:
            print(f"[BASE_CB] {name} using BASE compute_batch in thread!", flush=True)
            _tb.print_stack(limit=10, file=sys.stdout)
    return _orig_cb_dispatch(cls, name, symbols, **kwargs)
FactorRegistry.compute_batch = classmethod(_traced_cb_dispatch)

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
    print(f"[TRACE] main() called, sys.argv={sys.argv}", flush=True)
    if "--profile" in sys.argv:
        _detailed_profile()
        return
    print("[TRACE] main() falling through to benchmark", flush=True)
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


def _detailed_profile(end_date: str = END_DATE) -> None:
    """Run one combination with granular internal timing to see where time goes.

    Three scenarios:
      1) Vec path:    vec factors via overridden compute_batch (numba group-rolling)
      2) Thread same: SAME vec factors forced to use default FactorBase.compute_batch (per-stock)
      3) Thread nat:  native thread factors (MACD, RSI, etc.)
    """
    print("[TRACE2] _detailed_profile started", flush=True)
    from analysis_v2.data.session_cache import SessionDataSource
    print("[TRACE2] imports done 1/5", flush=True)
    from analysis_v2.factors.base import FactorRegistry, FactorBase
    print("[TRACE2] imports done 2/5", flush=True)
    from analysis_v2.factors._panel_ctx import clear_batch_ctx
    print("[TRACE2] imports done 3/5", flush=True)
    from analysis_v2.data.abstract_data_source import DataSourceContext
    print("[TRACE2] imports done 4/5", flush=True)
    import analysis_v2.factors._vectorize as vec_mod
    print("[TRACE2] imports done 5/5", flush=True)

    n_stocks, n_days, n_factors = 5, 10, 5
    syms = SYMBOLS[:n_stocks]

    registered = set(FactorRegistry.list_factors())
    vec_c = [n for n in VEC_CANDIDATES if n in registered]
    thread_c = [n for n in THREAD_CANDIDATES if n in registered]
    vec_picked = _pick(vec_c, n_factors)
    thread_picked = _pick(thread_c, n_factors)

    print("\n" + "=" * 72)
    print("## DETAILED PROFILE (internal time breakdown)")
    print(f"S={n_stocks}, D={n_days}, F={n_factors}, end_date={end_date}")
    print(f"Vec factors:  {vec_picked}")
    print(f"Thread fact:  {thread_picked}")
    print("=" * 72)

    # DEBUG: check ma5 factor state
    _ma5 = FactorRegistry.get("ma_5")
    print(f"\n[DEBUG] ma5 type={type(_ma5).__name__}, compute_batch={type(_ma5.compute_batch).__name__}, is_overridden={_ma5.compute_batch.__func__ is not FactorBase.compute_batch}")
    print(f"[DEBUG] FactorBase.compute_batch id={id(FactorBase.compute_batch)}")
    print(f"[DEBUG] MA5Factor.compute_batch id={id(type(_ma5).compute_batch)}")

    logging.getLogger("analysis_v2.factors.base").setLevel(logging.INFO)

    # ─── Warmup ───
    print("\n[Warmup] Loading data into session cache...")
    result = FactorRegistry.compute_factors_batch(
        names=["ma_5"], symbols=syms, end_date=end_date, count=60, serial=True,
    )
    print(f"[DEBUG] Warmup result: {type(result)}")
    clear_batch_ctx()

    def _time_load_and_run(names, syms, n_days, label, force_thread=False):
        """Time data_load vs compute+overhead for one scenario."""
        load_times = []
        io_times = []

        # ── Patch data I/O ──
        # For vec path: get_or_create_ctx is the data load entry point
        orig_get_or_create = vec_mod.get_or_create_ctx
        def _timed_get_or_create(ctx, symbols, end_date, start_date, data_source, **kw):
            t0 = time.perf_counter()
            r = orig_get_or_create(ctx, symbols, end_date, start_date, data_source, **kw)
            load_times.append(time.perf_counter() - t0)
            return r
        vec_mod.get_or_create_ctx = _timed_get_or_create

        # For thread path: patch SessionDataSource to measure per-stock I/O
        ds = DataSourceContext.get_data_source()
        _patched_ds = False
        orig_underlying_get = None
        if ds and isinstance(ds, SessionDataSource) and hasattr(ds, '_ds'):
            underlying = ds._ds
            orig_underlying_get = underlying.get_stock_daily
            def _make_timed(sym_arg):
                # Capture symbol name from outer scope
                pass
            _orig = orig_underlying_get
            def _timed_get_stock_daily(symbol, **kw):
                t0 = time.perf_counter()
                r = _orig(symbol, **kw)
                io_times.append((str(symbol), time.perf_counter() - t0))
                return r
            underlying.get_stock_daily = _timed_get_stock_daily
            _patched_ds = True

        # ── Force thread path if requested (monkey-patch compute_batch) ──
        saved_batches = {}
        if force_thread:
            for vn in names:
                inst = FactorRegistry.get(vn)
                saved_batches[vn] = inst.compute_batch
                # Set on the CLASS, not the instance, to avoid shadowing
                type(inst).compute_batch = FactorBase.compute_batch

        # Debug: check factor state
        for vn in names:
            inst = FactorRegistry.get(vn)
            cb = inst.compute_batch
            cb_func = cb.__func__ if hasattr(cb, '__func__') else cb
            is_base = cb_func is FactorBase.compute_batch
            print(f"[DEBUG_CB] {vn}: cb={type(cb).__name__}, func={cb_func.__name__ if hasattr(cb_func, '__name__') else '?'}, is_base={is_base}", flush=True)
            if is_base:
                import traceback as _tb
                print(f"[WHEN_BASE] {vn} is BASE, stack:", flush=True)
                _tb.print_stack(limit=15, file=sys.stdout)

        # ── Force thread path if requested (monkey-patch compute_batch) ──
        saved_batches = {}
        if force_thread:
            for vn in names:
                inst = FactorRegistry.get(vn)
                saved_batches[vn] = inst.compute_batch
                # Set on the CLASS, not the instance, to avoid shadowing
                type(inst).compute_batch = FactorBase.compute_batch

        # ── Run ──
        t0 = time.perf_counter()
        try:  # noqa: SIM105
            FactorRegistry.compute_factors_batch(
                names=names, symbols=syms, end_date=end_date, count=n_days, serial=True,
            )
        except Exception:
            import traceback
            traceback.print_exc()
            raise
        total = time.perf_counter() - t0

        # ── Restore patches ──
        vec_mod.get_or_create_ctx = orig_get_or_create
        if _patched_ds:
            underlying.get_stock_daily = orig_underlying_get
        if saved_batches:
            for vn, orig_cb in saved_batches.items():
                FactorRegistry.get(vn).compute_batch = orig_cb

        # ── Compute breakdown ──
        data_total = sum(load_times) + sum(t[1] for t in io_times)
        compute_total = total - data_total

        # Per-stock detail
        by_stock = {}
        for sym, t in io_times:
            by_stock.setdefault(sym, 0.0)
            by_stock[sym] += t

        return {
            "label": label,
            "total": total,
            "data_load": data_total,
            "compute_oh": compute_total,
            "data_pct": data_total / total * 100 if total else 0,
            "n_stock_io": len(io_times),
            "n_stocks_unique": len(by_stock),
            "avg_stock_io": sum(by_stock.values()) / len(by_stock) if by_stock else 0,
        }

    # ─── Scenario 1: Vec path ───
    r1 = _time_load_and_run(vec_picked, syms, n_days, "Vec (MA/EMA)")
    clear_batch_ctx()

    # ─── Scenario 2: Same factors, forced thread path ───
    r2 = _time_load_and_run(vec_picked, syms, n_days,
                            f"Thread-same ({n_factors} MA/EMA forced per-stock)",
                            force_thread=True)
    clear_batch_ctx()

    # ─── Scenario 3: Native thread factors ───
    r3 = _time_load_and_run(thread_picked, syms, n_days, f"Thread-native (MACD/RSI/...)")
    clear_batch_ctx()

    # ─── Print results ───
    print(f"\n{'─'*72}")
    print(f"### Time breakdown (S={n_stocks}, D={n_days})")
    print(f"{'Scenario':<50s} {'Total':>8s} {'Data':>8s} {'Compute':>8s} {'Data%':>7s}")
    print(f"{'─'*50} {'─'*8} {'─'*8} {'─'*8} {'─'*7}")
    for r in [r1, r2, r3]:
        sp = ""
        if r is r2:
            sp = f"  ({r1['total']/r['total']:.1f}x vs vec)"
        elif r is r3:
            sp = f"  ({r1['total']/r['total']:.1f}x vs vec)"
        print(f"{r['label']:<50s} {r['total']:>7.3f}s {r['data_load']:>7.3f}s "
              f"{r['compute_oh']:>7.3f}s {r['data_pct']:>6.0f}%{sp}")
    print(f"{'─'*72}")
    print(f"Stock I/O detail:")
    print(f"  Vec path:                      get_or_create_ctx called "
          f"{r1['n_stock_io']} time(s)")
    print(f"  Thread-same (forced per-stock): {r2['n_stock_io']} data_source calls across "
          f"{r2['n_stocks_unique']} stocks")
    print(f"  Thread-native:                 {r3['n_stock_io']} data_source calls across "
          f"{r3['n_stocks_unique']} stocks")
    print()

    logging.getLogger("analysis_v2.factors.base").setLevel(logging.WARNING)

    # Print key insight
    print("### Key Observations")
    print(f"  1. Data loading: negligible after warmup (cache hit) — {r1['data_pct']:.0f}% / "
          f"{r2['data_pct']:.0f}% / {r3['data_pct']:.0f}% of total)")
    print(f"  2. Same factors, same serial=True: vec={r1['total']:.3f}s vs "
          f"forced-per-stock={r2['total']:.3f}s")
    if r2['total'] > 0:
        print(f"     → {r2['total']/r1['total']:.1f}x slowdown from numba→per-stock (PURE overhead of "
              f"per-stock Python loop + per-stock Series construction)")
    print(f"  3. Thread-native vs vec: {r3['total']/r1['total']:.1f}x — but this is contaminated by "
          f"different factors (more complex indicators)")


if __name__ == "__main__":
    main()
