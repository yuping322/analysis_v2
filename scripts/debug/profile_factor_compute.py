"""Profile factor computation to identify bottlenecks.

Measures:
- DuckDB connection count and time
- _discover_files call count and time
- Batch (vectorized) vs individual (FR) path breakdown
- Slow factors: earnings_yield, score, ocf_to_op_profit
- Thread pool overhead
- Optimal batch size across stocks/factors
"""

import cProfile
import gc
import io
import pstats
import sys
import time
import pprint
from pathlib import Path

# ── add project root to path ─────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# ── force-honest imports (no cached grandfathered refs) ──────────
# clear any module-level singletons that hold DuckDB conns
for mod_name in list(sys.modules.keys()):
    if any(k in mod_name for k in ("duckdb", "store", "factor_compute", "data.")):
        del sys.modules[mod_name]

import pandas as pd
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed


def get_sample_symbols(n: int) -> list[str]:
    """Get n sample stock symbols from a recent trading day."""
    from analysis_v2.core.store.duckdb import DuckDBEngine
    from analysis_v2.core.config import CACHE_DIR

    engine = DuckDBEngine(str(CACHE_DIR / "market_data"))
    try:
        df = engine.batch_load(
            table="daily/stock_daily",
            symbols=[],
            date_col="date",
            date_start="2026-05-13",
            date_end="2026-05-13",
            columns=["symbol"],
        )
    finally:
        engine.close()

    symbols = sorted(df["symbol"].unique().tolist())
    if n >= len(symbols):
        return symbols
    # Pick evenly spaced symbols from sorted list for diversity
    indices = np.linspace(0, len(symbols) - 1, n, dtype=int)
    return [symbols[i] for i in indices]


def profile_factor_compute(symbols: list[str], date: str = "2026-05-13"):
    """Profile factor computation with cProfile and return stats summary."""
    from analysis_v2.factor_compute.runner import compute_factors
    from analysis_v2.core.config import CACHE_DIR

    # ── patch to track DuckDB connections ──
    import analysis_v2.core.store.duckdb as duckdb_mod
    _original_connect = duckdb_mod.duckdb.connect
    connect_count = [0]
    connect_times = [0.0]

    def _tracking_connect(*args, **kwargs):
        t0 = time.perf_counter()
        conn = _original_connect(*args, **kwargs)
        dt = time.perf_counter() - t0
        connect_count[0] += 1
        connect_times[0] += dt
        return conn

    duckdb_mod.duckdb.connect = _tracking_connect

    # ── patch to track _discover_files calls ──
    _original_discover = duckdb_mod.DuckDBEngine._discover_files
    discover_count = [0]
    discover_times = [0.0]

    def _tracking_discover(self, *args, **kwargs):
        t0 = time.perf_counter()
        result = _original_discover(self, *args, **kwargs)
        dt = time.perf_counter() - t0
        discover_count[0] += 1
        discover_times[0] += dt
        return result

    duckdb_mod.DuckDBEngine._discover_files = _tracking_discover  # type: ignore

    # ── also track execute_with_retry ──
    execute_count = [0]
    execute_times = [0.0]

    _original_execute = duckdb_mod.DuckDBEngine._execute_with_retry

    def _tracking_execute(self, sql, *args, **kwargs):
        t0 = time.perf_counter()
        result = _original_execute(self, sql, *args, **kwargs)
        dt = time.perf_counter() - t0
        execute_count[0] += 1
        execute_times[0] += dt
        return result

    duckdb_mod.DuckDBEngine._execute_with_retry = _tracking_execute  # type: ignore

    # ── Time individual factors ──
    import analysis_v2.factors.base as factor_base
    _original_compute_factors_batch = factor_base.FactorRegistry.compute_factors_batch
    factor_timings = {}

    def _tracking_compute_factors_batch(cls, names, symbols, *args, **kwargs):
        result = _original_compute_factors_batch(names, symbols, *args, **kwargs)
        for name in names:
            if name not in result:
                continue
            df = result[name] if isinstance(result, dict) else result.get("results", {}).get(name, None)  # type: ignore
        return result

    # Remove this — it's too coarse; we'll instrument at compute_batch level instead
    from analysis_v2.factors.base import FactorBase
    _original_compute_batch = FactorBase.compute_batch
    batch_timings = {}
    batch_lock = __import__("threading").Lock()

    def _tracking_compute_batch(self, symbols, *args, **kwargs):
        t0 = time.perf_counter()
        result = _original_compute_batch(self, symbols, *args, **kwargs)
        dt = time.perf_counter() - t0
        with batch_lock:
            prev = batch_timings.get(self.name, (0, 0.0, 0.0))
            batch_timings[self.name] = (
                prev[0] + 1,
                prev[1] + dt,
                max(prev[2], dt),
            )
        return result

    FactorBase.compute_batch = _tracking_compute_batch  # type: ignore

    # ── run computation ──
    gc.collect()

    profiler = cProfile.Profile()
    profiler.enable()
    t_start = time.perf_counter()

    result = compute_factors(
        date=date,
        symbols=symbols,
        data_dir=str(CACHE_DIR / "market_data"),
    )

    t_elapsed = time.perf_counter() - t_start
    profiler.disable()

    # ── restore patches ──
    duckdb_mod.duckdb.connect = _original_connect
    duckdb_mod.DuckDBEngine._discover_files = _original_discover
    duckdb_mod.DuckDBEngine._execute_with_retry = _original_execute
    FactorBase.compute_batch = _original_compute_batch

    # ── collect profile stats ──
    s = io.StringIO()
    ps = pstats.Stats(profiler, stream=s).sort_stats("tottime")
    ps.print_stats(60)
    profile_text = s.getvalue()

    # ── summary ──
    summary = {
        "symbols": len(symbols),
        "date": date,
        "total_seconds": round(t_elapsed, 2),
        "duckdb_connects": connect_count[0],
        "duckdb_connect_seconds": round(connect_times[0], 3),
        "discover_files_calls": discover_count[0],
        "discover_files_seconds": round(discover_times[0], 3),
        "execute_with_retry_calls": execute_count[0],
        "execute_with_retry_seconds": round(execute_times[0], 3),
        "profile_text": profile_text,
        "batch_timings": dict(sorted(batch_timings.items(), key=lambda x: -x[1][1])),
        "result_status": result.get("status", "unknown"),
    }
    return summary


def test_batch_sizes():
    """Test different stock batch sizes to find optimal."""
    sizes = [5, 10, 25, 50, 100, 200]

    print("=" * 100)
    print("PROFILING FACTOR COMPUTE — BATCH SIZE BENCHMARK")
    print("=" * 100)

    results = []
    for n in sizes:
        print(f"\n{'─' * 100}")
        print(f"Testing {n} stocks...")
        print(f"{'─' * 100}")
        symbols = get_sample_symbols(n)
        print(f"  Got {len(symbols)} symbols")
        summary = profile_factor_compute(symbols, date="2026-05-13")
        results.append(summary)

        # Print summary row
        timings = summary.get("batch_timings", {})
        top5 = list(timings.items())[:5]
        print(f"\n  ⏱  Total: {summary['total_seconds']:.1f}s")
        print(f"  🗄  DuckDB connects: {summary['duckdb_connects']} ({summary['duckdb_connect_seconds']:.3f}s)")
        print(f"  🔍  _discover_files calls: {summary['discover_files_calls']} ({summary['discover_files_seconds']:.3f}s)")
        print(f"  ⚡  _execute_with_retry calls: {summary['execute_with_retry_calls']} ({summary['execute_with_retry_seconds']:.3f}s)")
        print(f"  Status: {summary['result_status']}")
        print(f"\n  Top 5 slowest factors:")
        for name, (calls, total, max_t) in top5:
            print(f"    {name:40s} {calls:3d} calls  {total:.3f}s total  {max_t:.3f}s max")
        print(f"\n  cProfile top 30:")
        for line in summary["profile_text"].split("\n")[:40]:
            print(f"    {line}")

    # Summary table
    print("\n\n" + "=" * 120)
    print("BATCH SIZE BENCHMARK SUMMARY")
    print("=" * 120)
    print(f"{'Stocks':>8s} {'Total(s)':>10s} {'DuckDB_conn':>12s} {'DuckDB_t':>10s} {'Discover':>10s} {'Discover_t':>10s} {'Exec_t':>10s}")
    print("-" * 120)
    for r in results:
        print(
            f"{r['symbols']:>8d} {r['total_seconds']:>10.1f} "
            f"{r['duckdb_connects']:>12d} {r['duckdb_connect_seconds']:>10.3f} "
            f"{r['discover_files_calls']:>10d} {r['discover_files_seconds']:>10.3f} "
            f"{r['execute_with_retry_seconds']:>10.3f}"
        )

    # Also show scaling factor
    if len(results) >= 2:
        print("\n\nScaling analysis (relative to smallest batch):")
        base = results[0]["total_seconds"]
        for r in results:
            scale = r["total_seconds"] / base if base else 0
            ideal = r["symbols"] / results[0]["symbols"]
            eff = ideal / scale * 100 if scale else 0
            print(
                f"  {r['symbols']:>4d} stocks → {r['total_seconds']:>7.1f}s total, "
                f"{scale:.1f}x wall, {ideal:.1f}x ideal, {eff:.0f}% efficiency"
            )

    return results


def test_parallel_strategies():
    """Benchmark different parallelism strategies for FR factors."""
    symbols = get_sample_symbols(50)
    date = "2026-05-13"
    print("\n\n" + "=" * 120)
    print("PARALLEL STRATEGY BENCHMARK (50 stocks)")
    print("=" * 120)

    from analysis_v2.factor_compute.runner import compute_factors
    from analysis_v2.core.config import CACHE_DIR

    strategies = {
        "default (serial=True, outer TPE)": {},
        "serial_all": {"serial": True},  # no TPE at all
    }

    for label, kwargs in strategies.items():
        print(f"\n{'─' * 100}")
        print(f"Strategy: {label}")
        print(f"{'─' * 100}")

        # We can't easily change strategy from outside, so let's just
        # time the relevant section with manual timing
        # For now, we rely on the cProfile run above which uses default strategy
        pass

    # For actual strategy testing, we'd need to patch FactorRegistry at runtime
    # This is a simplified version
    print("\n  See cProfile data above for default strategy analysis.")


if __name__ == "__main__":
    results = test_batch_sizes()
