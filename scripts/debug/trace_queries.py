"""Trace exactly where each DuckDB _execute call comes from."""
import gc
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

# install a trace on DuckDBEngine._execute
from analysis_v2.core.store.duckdb import DuckDBEngine

_orig_execute = DuckDBEngine._execute
_orig_discover = DuckDBEngine._discover_files
_orig_batch_load = DuckDBEngine.batch_load
_orig_connect = DuckDBEngine._get_connection

call_stack_counter = Counter()
discover_counter = Counter()
batch_load_counter = Counter()
connect_counter = Counter()

SLOW_QUERY_THRESHOLD = 0.5  # seconds


def _traced_execute(self, sql):
    stack = "".join(traceback.format_stack()[-6:-1])
    t0 = time.perf_counter()
    try:
        return _orig_execute(self, sql)
    finally:
        dt = time.perf_counter() - t0
        key = "slow" if dt > SLOW_QUERY_THRESHOLD else "fast"
        call_stack_counter[(key, round(dt, 3))] += 1
        if dt > SLOW_QUERY_THRESHOLD:
            with open("/tmp/duckdb_slow_trace.log", "a") as f:
                f.write(f"\n--- _execute {dt:.3f}s ---\n")
                f.write(f"SQL: {sql[:200]}\n")
                f.write(stack)
                f.write("\n")



def _traced_discover(self, table_path, *args, **kwargs):
    freq = kwargs.get("freq", "D")
    key = f"{Path(table_path).parent.name}_{freq}"
    discover_counter[key] += 1
    return _orig_discover(self, table_path, *args, **kwargs)


def _traced_batch_load(self, table, *args, **kwargs):
    batch_load_counter[table] += 1
    return _orig_batch_load(self, table, *args, **kwargs)


connect_stacks = []
MAX_CONNECT_TRACES = 20


def _traced_connect(self):
    if connect_counter["total"] < MAX_CONNECT_TRACES:
        connect_stacks.append("".join(traceback.format_stack()[-5:-1]))
    connect_counter["total"] += 1
    return _orig_connect(self)


DuckDBEngine._execute = _traced_execute  # type: ignore
DuckDBEngine._discover_files = _traced_discover  # type: ignore
DuckDBEngine.batch_load = _traced_batch_load  # type: ignore
DuckDBEngine._get_connection = _traced_connect  # type: ignore


def get_sample_symbols(n: int, date: str = "2026-05-13") -> list[str]:
    from analysis_v2.core.config import CACHE_DIR
    from analysis_v2.core.store.duckdb import DuckDBEngine as E2

    e = E2(str(CACHE_DIR / "market_data"))
    try:
        df = e.batch_load(
            table="daily/stock_daily",
            symbols=[],
            date_col="date",
            date_start=date,
            date_end=date,
            columns=["symbol"],
        )
    finally:
        e.close()
    symbols = sorted(df["symbol"].unique().tolist())
    if n >= len(symbols):
        return symbols
    indices = np.linspace(0, len(symbols) - 1, n, dtype=int)
    return [symbols[i] for i in indices]


def run_single(symbols, date="2026-05-13"):
    from analysis_v2.factor_compute.runner import compute_factors

    gc.collect()
    t0 = time.perf_counter()
    try:
        result = compute_factors(date=date, symbols=symbols, force=True)
        status = result.get("status", "unknown")
    except Exception as e:
        status = f"error: {e}"
    t_total = time.perf_counter() - t0

    print(f"\n{'='*80}")
    print(f"  RESULTS: {len(symbols)} stocks, {t_total:.1f}s total, status={status}")
    print(f"{'='*80}")

    print(f"\n  DuckDB connections: {connect_counter['total']}")
    if connect_stacks:
        print(f"\n  First {len(connect_stacks)} connection traces:")
        for i, s in enumerate(connect_stacks[:5]):
            print(f"  --- connect trace {i+1} ---")
            for line in s.split("\n"):
                print(f"    {line}")

    print("\n  batch_load calls:")
    for table, cnt in sorted(batch_load_counter.items(), key=lambda x: -x[1])[:30]:
        print(f"    {table:50s} {cnt:>4d}×")

    print("\n  _discover_files calls:")
    for table, cnt in sorted(discover_counter.items(), key=lambda x: -x[1]):
        print(f"    {table:50s} {cnt:>4d}×")

    print("\n  _execute calls summary:")
    fast_cnt = sum(c for (key, _), c in call_stack_counter.items() if key == "fast")
    slow_cnt = sum(c for (key, _), c in call_stack_counter.items() if key == "slow")
    slow_time = sum(dt for (key, dt), c in call_stack_counter.items() if key == "slow" for _ in range(c))
    print(f"    fast queries: {fast_cnt}")
    print(f"    slow queries (> {SLOW_QUERY_THRESHOLD}s): {slow_cnt} (total {slow_time:.1f}s)")

    print("\n  Slow query breakdown:")
    slow_data = {}
    for (key, dt), cnt in sorted(call_stack_counter.items()):
        if key == "slow":
            bucket = f"{dt:.1f}s" if dt < 10 else f"{dt:.0f}s"
            slow_data[bucket] = slow_data.get(bucket, 0) + cnt
    for bucket, cnt in sorted(slow_data.items()):
        print(f"    {bucket:>10s}: {cnt:>4d} calls")


if __name__ == "__main__":
    symbols = get_sample_symbols(5)
    run_single(symbols)
