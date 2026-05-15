"""Profile factor computation — compute only, no write step.

Measures the breakdown by phase:
1. SessionDataSource init (data preload)
2. Batch (vectorized) factor compute
3. Individual (FR) factor compute

Tests different stock counts and parallelism strategies.
"""

import gc
import sys
import time
import pprint
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import numpy as np

# ──────────────────────────────────────────────
#  instrumentation helpers
# ──────────────────────────────────────────────

_counter_registry = {}


def _make_counter(name: str, color: str = ""):
    """Return (start, stop) context-manager helpers that accumulate timing."""
    data = {"calls": 0, "total_s": 0.0}
    _counter_registry[name] = data

    def start():
        data["_t0"] = time.perf_counter()

    def stop():
        dt = time.perf_counter() - data.pop("_t0")
        data["calls"] += 1
        data["total_s"] += dt

    return start, stop, data


def instrument_class_method(cls, method_name: str, counter_name: str):
    """Wrap a method with timing instrumentation."""
    original = getattr(cls, method_name)
    _, stop_cb, _ = _make_counter(counter_name)

    def wrapper(*args, **kwargs):
        t0 = time.perf_counter()
        try:
            return original(*args, **kwargs)
        finally:
            dt = time.perf_counter() - t0
            c = _counter_registry[counter_name]
            c["calls"] += 1
            c["total_s"] += dt

    setattr(cls, method_name, wrapper)
    return original


# ──────────────────────────────────────────────
#  helpers
# ──────────────────────────────────────────────


def get_sample_symbols(n: int, date: str = "2026-05-13") -> list[str]:
    from analysis_v2.core.store.duckdb import DuckDBEngine
    from analysis_v2.core.config import CACHE_DIR

    engine = DuckDBEngine(str(CACHE_DIR / "market_data"))
    try:
        df = engine.batch_load(
            table="daily/stock_daily",
            symbols=[],
            date_col="date",
            date_start=date,
            date_end=date,
            columns=["symbol"],
        )
    finally:
        engine.close()
    symbols = sorted(df["symbol"].unique().tolist())
    if n >= len(symbols):
        return symbols
    indices = np.linspace(0, len(symbols) - 1, n, dtype=int)
    return [symbols[i] for i in indices]


def run_single(
    symbols: list[str],
    date: str = "2026-05-13",
) -> dict:
    """Run compute_factors but capture timing breakdown."""
    from analysis_v2.factor_compute.runner import compute_factors
    from analysis_v2.core.config import CACHE_DIR
    from analysis_v2.core.store.duckdb import DuckDBEngine
    from analysis_v2.factors.base import FactorRegistry as FR, FactorBase

    # ── instrument key methods ──
    orig_connect = instrument_class_method(
        DuckDBEngine, "_get_connection", "duckdb_connect"
    )
    orig_discover = instrument_class_method(
        DuckDBEngine, "_discover_files", "discover_files"
    )
    orig_execute = instrument_class_method(
        DuckDBEngine, "_execute_with_retry", "execute_with_retry"
    )
    orig_exec_raw = instrument_class_method(
        DuckDBEngine, "_execute", "execute_raw"
    )

    # per-factor timing
    factor_times = {}
    _flock = __import__("threading").Lock()
    orig_compute_batch = FactorBase.compute_batch

    def _timed_compute_batch(self, symbols, *args, **kwargs):
        t0 = time.perf_counter()
        try:
            return orig_compute_batch(self, symbols, *args, **kwargs)
        finally:
            dt = time.perf_counter() - t0
            with _flock:
                prev = factor_times.get(self.name, (0, 0.0))
                factor_times[self.name] = (prev[0] + 1, prev[1] + dt)

    FactorBase.compute_batch = _timed_compute_batch  # type: ignore

    # ── run (compute only, skip write by catching error) ──
    gc.collect()
    t_start = time.perf_counter()
    try:
        result = compute_factors(
            date=date,
            symbols=symbols,
            data_dir=str(CACHE_DIR / "market_data"),
            force=True,
        )
        t_total = time.perf_counter() - t_start
        status = result.get("status", "unknown")
    except Exception as e:
        t_total = time.perf_counter() - t_start
        status = f"error: {e}"

    # ── restore ──
    FactorBase.compute_batch = orig_compute_batch

    return {
        "n_symbols": len(symbols),
        "total_s": round(t_total, 2),
        "status": status,
        "timers": {
            name: data
            for name, data in sorted(
                _counter_registry.items(), key=lambda x: -x[1]["total_s"]
            )
        },
        "factor_times": dict(
            sorted(factor_times.items(), key=lambda x: -x[1][1])[:30]
        ),
    }


def test_batch_sizes():
    sizes = [5, 10, 25, 50, 100]
    results = []

    print(f"{'='*110}")
    print(f"  FACTOR COMPUTE PROFILING — batch size sweep")
    print(f"{'='*110}")

    for n in sizes:
        # reset instrumentation
        _counter_registry.clear()
        symbols = get_sample_symbols(n)
        effective = len(symbols)
        print(f"\n{'─'*110}")
        print(f"  {n} stocks → {effective} available")
        print(f"{'─'*110}")

        r = run_single(symbols)
        results.append(r)

        print(f"  ⏱  Total: {r['total_s']:.1f}s  |  Status: {r['status']}")
        for name, data in r["timers"].items():
            if data["total_s"] > 0.01:
                print(f"    {name:30s}  {data['calls']:>6d} calls  {data['total_s']:>8.3f}s")
        print(f"\n  Top 10 slowest factors:")
        for fname, (calls, total) in list(r["factor_times"].items())[:10]:
            print(f"    {fname:45s}  {calls:>2d} call(s)  {total:.3f}s")

    # ── summary table ──
    print(f"\n\n{'='*110}")
    print(f"  SUMMARY")
    print(f"{'='*110}")
    header = f"{'stocks':>8s} {'total_s':>10s} {'duckdb_conn':>14s} {'discover':>10s} {'exec_raw':>10s} {'exec_retry':>10s}"
    print(header)
    print(f"{'─'*110}")
    for r in results:
        t = r["timers"]
        print(
            f"{r['n_symbols']:>8d} {r['total_s']:>10.1f} "
            f"{t.get('duckdb_connect',{}).get('total_s',0):>8.3f}s ({t.get('duckdb_connect',{}).get('calls',0):>3d}) "
            f"{t.get('discover_files',{}).get('total_s',0):>8.3f}s ({t.get('discover_files',{}).get('calls',0):>3d}) "
            f"{t.get('execute_raw',{}).get('total_s',0):>8.3f}s ({t.get('execute_raw',{}).get('calls',0):>3d}) "
            f"{t.get('execute_with_retry',{}).get('total_s',0):>8.3f}s ({t.get('execute_with_retry',{}).get('calls',0):>3d}) "
        )


if __name__ == "__main__":
    test_batch_sizes()
