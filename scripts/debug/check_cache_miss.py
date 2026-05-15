"""Check if SessionDataSource caches are being hit or missed."""
import gc
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

pd.set_option("display.max_columns", 10)

# monkey-patch get_financial and get_valuation to trace cache hit/miss
import analysis_v2.data.session_cache as sc

_orig_gf = sc.SessionDataSource.get_financial
_orig_gv = sc.SessionDataSource.get_valuation
_orig_gd = sc.SessionDataSource.get_stock_daily
_orig_ga = sc.SessionDataSource.__getattr__

_hits = {"fin": 0, "val": 0, "daily": 0, "raw": 0}
_misses = {"fin": 0, "val": 0, "daily": 0, "raw": 0}

def _patched_get_financial(self, symbol, table=None, period="quarterly", columns=None):
    symbol_key = str(symbol).lower()
    cached = None
    if table == "income":
        cached = self._raw_cache.get("financial_income", {}).get(symbol_key)
    elif table == "balance":
        cached = self._raw_cache.get("financial_balance", {}).get(symbol_key)
    elif table == "cashflow":
        cached = self._raw_cache.get("financial_cashflow", {}).get(symbol_key)
    if cached is not None:
        _hits["fin"] += 1
        return _orig_gf(self, symbol, table=table, period=period, columns=columns)
    _misses["fin"] += 1
    return _orig_gf(self, symbol, table=table, period=period, columns=columns)

def _patched_get_valuation(self, symbol, **kwargs):
    sym_key = str(symbol).lower()
    if sym_key in self._valuation:
        _hits["val"] += 1
    else:
        _misses["val"] += 1
    return _orig_gv(self, symbol, **kwargs)

def _patched_get_stock_daily(self, symbol, **kwargs):
    sym_key = str(symbol).lower()
    _adj = kwargs.get("adjust", "qfq")
    if sym_key in self._daily and _adj in self._daily.get(sym_key, {}):
        _hits["daily"] += 1
    else:
        _misses["daily"] += 1
    return _orig_gd(self, symbol, **kwargs)

# also track __getattr__ raw_method_map hits
_dispatched_raw = {"hits": 0, "misses": 0}

_orig_init = sc.SessionDataSource.__init__
_orig_ds_attr = None

def _patched_init(self, *args, **kwargs):
    _orig_init(self, *args, **kwargs)
    global _orig_ds_attr
    _orig_ds_attr = self._ds

sc.SessionDataSource.get_financial = _patched_get_financial
sc.SessionDataSource.get_valuation = _patched_get_valuation
sc.SessionDataSource.get_stock_daily = _patched_get_stock_daily

from analysis_v2.core.config import CACHE_DIR
from analysis_v2.core.store.duckdb import DuckDBEngine
from analysis_v2.factor_compute.runner import compute_factors

# get sample symbols
engine = DuckDBEngine(str(CACHE_DIR / "market_data"))
df = engine.batch_load(
    table="daily/stock_daily",
    symbols=[], date_col="date",
    date_start="2026-05-13", date_end="2026-05-13",
    columns=["symbol"],
)
import numpy as np

all_syms = sorted(df["symbol"].unique().tolist())
indices = np.linspace(0, len(all_syms) - 1, 5, dtype=int)
symbols = [all_syms[i] for i in indices]
engine.close()

print(f"Testing with 5 symbols: {symbols}")

gc.collect()
t0 = time.perf_counter()
try:
    result = compute_factors(date="2026-05-13", symbols=symbols, force=True)
    print(f"\nStatus: {result.get('status', 'unknown')}")
except Exception as e:
    print(f"\nError: {e}")
t_total = time.perf_counter() - t0

print(f"\n{'='*60}")
print(f"  Total time: {t_total:.1f}s")
print(f"  DuckDB connections: {DuckDBEngine._connection_count if hasattr(DuckDBEngine, '_connection_count') else 'N/A'}")
print(f"{'='*60}")

print("\nSessionDataSource Cache Stats:")
print(f"  get_financial:    hits={_hits['fin']:>6d}  misses={_misses['fin']:>6d}")
print(f"  get_valuation:    hits={_hits['val']:>6d}  misses={_misses['val']:>6d}")
print(f"  get_stock_daily:  hits={_hits['daily']:>6d}  misses={_misses['daily']:>6d}")

if _misses["fin"] > 0:
    print(f"\n  ⚠️  {_misses['fin']} CACHE MISSES on get_financial!")

# check what's actually in the caches
# create SessionDataSource to inspect caches
from analysis_v2.data.session_cache import SessionDataSource
from analysis_v2.data.storage import StorageDataSource

print("\n\nInspecting cache contents...")
base_ds = StorageDataSource()
session = SessionDataSource(base_ds, symbols, end_date="2026-05-13")

for tbl in ["financial_income", "financial_balance", "financial_cashflow"]:
    cache = session._raw_cache.get(tbl, {})
    print(f"  _raw_cache['{tbl}']: {len(cache)} symbols cached")
    if cache:
        sample_sym = next(iter(cache.keys()))
        print(f"    sample: {sample_sym} -> {len(cache[sample_sym])} rows, cols={list(cache[sample_sym].columns[:5])}")
        # check if our test symbols are in cache
        for s in symbols:
            s_lower = s.lower()
            status = "✓ CACHED" if s_lower in cache else "✗ MISSING"
            if s_lower not in cache and "." in s_lower:
                bare = s_lower.split(".")[0]
                status = "✓ CACHED (bare)" if bare in cache else "✗ MISSING"
            print(f"    symbol {s}: {status}")
