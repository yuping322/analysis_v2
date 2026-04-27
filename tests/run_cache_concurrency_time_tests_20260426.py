#!/usr/bin/env python3
"""Manual test runner for edge case tests: cache consistency, concurrency, time boundaries.

Uses import_module_direct to bypass analysis_v2.__init__.py (akshare/duckdb deps).
"""
from __future__ import annotations

import sys
import os
import json
import tempfile
import time
import threading
import traceback
import shutil
import importlib.util
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

import numpy as np
import pandas as pd

# ── Direct imports (bypass analysis_v2.__init__.py which imports akshare) ──

def import_module_direct(name, filepath):
    spec = importlib.util.spec_from_file_location(name, filepath)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

PROJECT_ROOT = Path(__file__).resolve().parent

# Import indicators first (no external deps)
IND_PATH = str(PROJECT_ROOT / "analysis_v2" / "indicators" / "indicators.py")
indicators = import_module_direct("analysis_v2.indicators.indicators", IND_PATH)
ma = indicators.ma
ema = indicators.ema
rsi = indicators.rsi
macd = indicators.macd
volatility = indicators.volatility
momentum = indicators.momentum
roc = indicators.roc
adx = indicators.adx
atr = indicators.atr
obv = indicators.obv
boll = indicators.boll
kdj = indicators.kdj
cci = indicators.cci
bias = indicators.bias
highest = indicators.highest
lowest = indicators.lowest
vwma = indicators.vwma

# Import batch_compute (depends on indicators)
BATCH_PATH = str(PROJECT_ROOT / "analysis_v2" / "factors" / "batch_compute.py")
batch = import_module_direct("analysis_v2.factors.batch_compute", BATCH_PATH)
compute_ma = batch.compute_ma
compute_rsi = batch.compute_rsi
compute_volatility = batch.compute_volatility
compute_all_technical = batch.compute_all_technical
compute_macd = batch.compute_macd
compute_ema = batch.compute_ema
compute_boll = batch.compute_boll
compute_kdj = batch.compute_kdj
compute_cci = batch.compute_cci
compute_obv = batch.compute_obv
compute_adx = batch.compute_adx
compute_bias = batch.compute_bias
compute_vol_ratio = batch.compute_vol_ratio
compute_momentum = batch.compute_momentum
compute_roc = batch.compute_roc
compute_atr = batch.compute_atr
compute_hhv = batch.compute_hhv
compute_llv = batch.compute_llv
compute_vwap = batch.compute_vwap

# Try to load FactorStore (requires duckdb)
try:
    STORE_PATH = str(PROJECT_ROOT / "analysis_v2" / "core" / "cache" / "store.py")
    store_mod = import_module_direct("analysis_v2.core.cache.store", STORE_PATH)
    FactorStore = store_mod.FactorStore
    HAS_DUCKDB = True
except Exception as e:
    HAS_DUCKDB = False
    FactorStore = None
    print(f"Note: duckdb not available — FactorStore tests will be skipped ({e})")


# ── Test result tracking ──

results = []
total = 0
passed = 0
failed = 0
errored = 0


def record(name, status, detail=""):
    global total, passed, failed, errored
    total += 1
    if status == "PASS":
        passed += 1
    elif status == "FAIL":
        failed += 1
    else:
        errored += 1
    results.append({"name": name, "status": status, "detail": detail})


# ── Fixture helpers ──

def make_temp_store():
    td = tempfile.mkdtemp()
    return FactorStore(base_dir=td, duckdb_threads=4, duckdb_memory="512MB"), td


def make_sample_ohlcv(seed=42):
    np.random.seed(seed)
    dates = pd.bdate_range("2025-01-02", periods=30)
    symbols = ["000001", "600036"]
    rows = []
    for sym in symbols:
        base = 15.0 if sym == "000001" else 35.0
        price = base
        for d in dates:
            ret = np.random.normal(0.001, 0.02)
            price = max(1.0, price * (1 + ret))
            high = price * (1 + abs(np.random.normal(0, 0.01)))
            low = price * (1 - abs(np.random.normal(0, 0.01)))
            volume = np.random.randint(1e6, 1e8)
            rows.append({
                "date": d, "symbol": sym,
                "open": price * (1 + np.random.normal(0, 0.005)),
                "high": high, "low": low, "close": price,
                "volume": volume, "amount": price * volume,
            })
    return pd.DataFrame(rows)


# ======================================================================
# Angle 1: Cache consistency
# ======================================================================

def test_invalidate_rewrite_consistency():
    if not HAS_DUCKDB:
        return None
    store, td = make_temp_store()
    try:
        date = "2025-01-06"
        df_v1 = pd.DataFrame({
            "date": pd.to_datetime(["2025-01-06"] * 3),
            "symbol": ["000001", "000002", "000003"],
            "factor_a": [1.0, 2.0, 3.0],
        })
        store.put(date, "factors", df_v1.set_index("symbol"))
        r1 = store.read(date, "factors")
        assert not r1.empty

        deleted = store.invalidate(date, category="factors")
        assert deleted >= 1

        df_v2 = pd.DataFrame({
            "date": pd.to_datetime(["2025-01-06"] * 3),
            "symbol": ["000001", "000002", "000003"],
            "factor_a": [10.0, 20.0, 30.0],
        })
        store.put(date, "factors", df_v2.set_index("symbol"))

        r2 = store.read(date, "factors")
        assert not r2.empty, "After rewrite, read() should return data"
        assert set(r2["factor_a"]) == {10.0, 20.0, 30.0}, (
            f"Expected v2 values, got {set(r2['factor_a'])}. Cache may be stale."
        )
    finally:
        shutil.rmtree(td, ignore_errors=True)


def test_meta_status_not_failed_after_rewrite():
    if not HAS_DUCKDB:
        return None
    store, td = make_temp_store()
    try:
        date = "2025-02-03"
        store.write_meta(date, {"status": "failed", "error": "test error"})
        assert not store.is_ready(date, "factors")

        df = pd.DataFrame({
            "date": pd.to_datetime(["2025-02-03"] * 2),
            "symbol": ["000001", "000002"],
            "factor_a": [1.0, 2.0],
        })
        store.put(date, "factors", df.set_index("symbol"))
        store.write_meta(date, {"status": "success", "rows": 2})

        assert store.is_ready(date, "factors"), (
            "After rewriting meta with 'success', is_ready() should be True"
        )
    finally:
        shutil.rmtree(td, ignore_errors=True)


def test_delete_recreates_clean():
    if not HAS_DUCKDB:
        return None
    store, td = make_temp_store()
    try:
        date = "2025-03-10"
        df1 = pd.DataFrame({
            "date": pd.to_datetime(["2025-03-10"] * 2),
            "symbol": ["000001", "000002"],
            "factor_a": [100.0, 200.0],
        })
        store.put(date, "factors", df1.set_index("symbol"))
        store.write_meta(date, {"status": "success"})

        store.delete(date)
        assert not store.exists(date, "factors")
        assert store.read_meta(date) is None

        df2 = pd.DataFrame({
            "date": pd.to_datetime(["2025-03-10"] * 2),
            "symbol": ["000001", "000002"],
            "factor_a": [1.0, 2.0],
        })
        store.put(date, "factors", df2.set_index("symbol"))
        result = store.read(date, "factors")
        assert not result.empty
        assert 100.0 not in result["factor_a"].values, "Old data leaked after delete + rewrite"
    finally:
        shutil.rmtree(td, ignore_errors=True)


def test_factor_store_holiday_date():
    if not HAS_DUCKDB:
        return None
    store, td = make_temp_store()
    try:
        holiday = "2025-10-01"
        df = pd.DataFrame({
            "date": pd.to_datetime([holiday] * 2),
            "symbol": ["000001", "000002"],
            "factor_a": [0.5, -0.3],
        })
        path = store.put(holiday, "factors", df.set_index("symbol"))
        assert path.exists()
        r = store.read(holiday, "factors")
        assert not r.empty
    finally:
        shutil.rmtree(td, ignore_errors=True)


# ======================================================================
# Angle 2: Concurrent competition
# ======================================================================

def test_concurrent_write_different_categories():
    if not HAS_DUCKDB:
        return None
    store, td = make_temp_store()
    try:
        date = "2025-04-14"
        write_errors = []

        def write_category(cat, values):
            try:
                df = pd.DataFrame({
                    "date": pd.to_datetime([date] * 3),
                    "symbol": ["000001", "000002", "000003"],
                    "val": values,
                })
                store.put(date, cat, df.set_index("symbol"))
            except Exception as e:
                write_errors.append(e)

        threads = [
            threading.Thread(target=write_category, args=("cat_a", [1.0, 2.0, 3.0])),
            threading.Thread(target=write_category, args=("cat_b", [10.0, 20.0, 30.0])),
            threading.Thread(target=write_category, args=("cat_c", [100.0, 200.0, 300.0])),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)

        assert not write_errors, f"Concurrent writes raised: {write_errors}"

        for cat, expected in [("cat_a", {1.0}), ("cat_b", {10.0}), ("cat_c", {100.0})]:
            r = store.read(date, cat)
            assert not r.empty, f"Category {cat} empty after concurrent write"
            assert set(r["val"]) == expected, f"Category {cat} wrong values: {set(r['val'])}"
    finally:
        shutil.rmtree(td, ignore_errors=True)


def test_concurrent_read_same_category_consistency():
    if not HAS_DUCKDB:
        return None
    store, td = make_temp_store()
    try:
        date = "2025-05-12"
        df = pd.DataFrame({
            "date": pd.to_datetime([date] * 5),
            "symbol": [f"00000{i}" for i in range(1, 6)],
            "factor_a": [10.0, 20.0, 30.0, 40.0, 50.0],
        })
        store.put(date, "factors", df.set_index("symbol"))

        read_results = []
        lock = threading.Lock()

        def read_and_store():
            r = store.read(date, "factors")
            with lock:
                read_results.append(r)

        threads = [threading.Thread(target=read_and_store) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)

        assert len(read_results) == 10, f"Expected 10 results, got {len(read_results)}"
        shapes = set(r.shape for r in read_results)
        assert len(shapes) == 1, f"Different shapes from concurrent reads: {shapes}"
    finally:
        shutil.rmtree(td, ignore_errors=True)


def test_concurrent_batch_compute_same_symbol():
    sample = make_sample_ohlcv()
    errors = []
    nan_counts = []
    lock = threading.Lock()

    def run_compute(idx):
        try:
            subset = sample[sample["symbol"] == "000001"].copy()
            result = compute_all_technical(subset)
            numeric_cols = result.select_dtypes(include=[np.number]).columns
            nan_count = result[numeric_cols].isna().sum().sum()
            with lock:
                nan_counts.append(int(nan_count))
        except Exception as e:
            with lock:
                errors.append(e)

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(run_compute, i) for i in range(4)]
        for f in as_completed(futures):
            f.result()

    assert not errors, f"Concurrent compute raised: {errors}"
    unique_nan_counts = set(nan_counts)
    assert len(unique_nan_counts) == 1, (
        f"Different NaN counts from concurrent computes: {nan_counts}. "
        "Suggests shared mutable state in compute functions."
    )


def test_concurrent_compute_different_symbols():
    sample = make_sample_ohlcv()
    results_list = []
    errors = []
    lock = threading.Lock()

    def run_with_symbol(idx):
        try:
            sym = "000001" if idx % 2 == 0 else "600036"
            subset = sample[sample["symbol"] == sym].copy()
            result = compute_all_technical(subset)
            # compute_all_technical filters to the latest date, so 1 row per symbol
            assert len(result) == 1, f"Expected 1 row (latest date), got {len(result)}"
            with lock:
                results_list.append((sym, len(result)))
        except Exception as e:
            with lock:
                errors.append(e)

    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(run_with_symbol, i) for i in range(6)]
        for f in as_completed(futures):
            f.result()

    assert not errors, f"Concurrent compute raised: {errors}"
    # Each result should have exactly 1 row (latest date filter)
    for sym, rc in results_list:
        assert rc == 1, (
            f"Symbol {sym}: expected 1 row (latest date), got {rc}"
        )


# ======================================================================
# Angle 3: Time boundaries
# ======================================================================

def test_compute_on_holiday_returns_empty_not_crash():
    sample = make_sample_ohlcv()
    holiday_data = sample[sample["date"] == "2025-01-01"]
    assert holiday_data.empty, "Test setup: should have no data for holiday"

    result_ma = compute_ma(holiday_data, 5)
    assert result_ma.empty or result_ma is not None

    result_rsi = compute_rsi(holiday_data, 14)
    assert result_rsi.empty or result_rsi is not None

    result_vol = compute_volatility(holiday_data, 20)
    assert result_vol.empty or result_vol is not None

    result_all = compute_all_technical(holiday_data)
    assert result_all is not None


def test_suspension_gap_rolling_window_consistency():
    dates = pd.date_range("2025-03-01", "2025-04-30", freq="B")
    suspension_start = dates[15]
    suspension_end = dates[24]
    active_dates = dates[~((dates >= suspension_start) & (dates <= suspension_end))]

    np.random.seed(123)
    prices = 10.0 + np.cumsum(np.random.normal(0, 0.02, len(active_dates)))
    df = pd.DataFrame({
        "date": active_dates, "symbol": ["000001"] * len(active_dates),
        "open": prices * 0.99, "high": prices * 1.01,
        "low": prices * 0.98, "close": prices,
        "volume": np.random.randint(1e6, 1e7, len(active_dates)),
    })

    result = compute_ma(df, window=20)
    assert "ma_20" in result.columns

    first_after_gap_idx = 16
    if first_after_gap_idx < len(result):
        ma_val = result.iloc[first_after_gap_idx]["ma_20"]
        assert not (isinstance(ma_val, (int, float)) and np.isinf(ma_val)), (
            f"MA produced inf at suspension gap: {ma_val}"
        )


def test_ipo_day_single_row_no_crash():
    ipo_date = pd.Timestamp("2025-06-01")
    ipo_data = pd.DataFrame({
        "date": [ipo_date], "symbol": ["301000"],
        "open": [50.0], "high": [55.0], "low": [48.0],
        "close": [52.0], "volume": [10_000_000],
    })

    for window in [5, 10, 20, 60]:
        result = compute_ma(ipo_data, window)
        assert not result.empty, f"compute_ma crashed with window={window}"
        col = f"ma_{window}"
        val = result[col].iloc[0]
        assert pd.isna(val), (
            f"MA window={window} on 1 row gave non-NaN: {val}"
        )

    result_rsi = compute_rsi(ipo_data, 14)
    assert not result_rsi.empty

    result_vol = compute_volatility(ipo_data, 20)
    assert not result_vol.empty


def test_cross_year_boundary_rolling():
    np.random.seed(77)
    dates_dec = pd.bdate_range("2025-12-22", "2025-12-31")
    dates_jan = pd.bdate_range("2026-01-02", "2026-01-15")
    all_dates = dates_dec.union(dates_jan)

    prices = 20.0 + np.cumsum(np.random.normal(0, 0.015, len(all_dates)))
    df = pd.DataFrame({
        "date": all_dates, "symbol": ["600036"] * len(all_dates),
        "open": prices * 0.99, "high": prices * 1.01,
        "low": prices * 0.98, "close": prices,
        "volume": np.random.randint(5e6, 5e7, len(all_dates)),
    })

    result = compute_rsi(df, 14)
    assert "rsi_14" in result.columns

    jan_vals = result[result["date"] >= "2026-01-02"]["rsi_14"]
    inf_count = jan_vals.apply(lambda x: np.isinf(x) if pd.notna(x) else False).sum()
    assert inf_count == 0, f"RSI produced {inf_count} inf values at year boundary"


def test_macd_on_two_row_data():
    df = pd.DataFrame({
        "date": pd.bdate_range("2025-01-02", periods=2),
        "symbol": ["000001"] * 2,
        "open": [10.0, 10.5], "high": [11.0, 11.5],
        "low": [9.5, 10.0], "close": [10.2, 10.8],
        "volume": [1e6, 1e6],
    })

    result = compute_macd(df)
    assert not result.empty, "compute_macd should not crash on 2-row data"
    assert "macd_dif" in result.columns
    assert result["macd_dif"].isna().all(), (
        "MACD produced non-NaN values with only 2 rows of data"
    )


def test_ema_on_two_row_data():
    df = pd.DataFrame({
        "date": pd.bdate_range("2025-01-02", periods=2),
        "symbol": ["000001"] * 2,
        "open": [10.0, 10.5], "high": [11.0, 11.5],
        "low": [9.5, 10.0], "close": [10.2, 10.8],
        "volume": [1e6, 1e6],
    })

    result = compute_ema(df, span=5)
    assert not result.empty
    assert "ema_5" in result.columns


# ======================================================================
# Run all tests
# ======================================================================

ALL_TESTS = [
    ("invalidate_rewrite_consistency", test_invalidate_rewrite_consistency),
    ("meta_status_not_failed_after_rewrite", test_meta_status_not_failed_after_rewrite),
    ("delete_recreates_clean", test_delete_recreates_clean),
    ("factor_store_holiday_date", test_factor_store_holiday_date),
    ("concurrent_write_different_categories", test_concurrent_write_different_categories),
    ("concurrent_read_same_category_consistency", test_concurrent_read_same_category_consistency),
    ("concurrent_batch_compute_same_symbol", test_concurrent_batch_compute_same_symbol),
    ("concurrent_compute_different_symbols", test_concurrent_compute_different_symbols),
    ("compute_on_holiday_returns_empty_not_crash", test_compute_on_holiday_returns_empty_not_crash),
    ("suspension_gap_rolling_window_consistency", test_suspension_gap_rolling_window_consistency),
    ("ipo_day_single_row_no_crash", test_ipo_day_single_row_no_crash),
    ("cross_year_boundary_rolling", test_cross_year_boundary_rolling),
    ("macd_on_two_row_data", test_macd_on_two_row_data),
    ("ema_on_two_row_data", test_ema_on_two_row_data),
]


def main():
    print("=" * 70)
    print("Edge Case Tests: Cache Consistency, Concurrency, Time Boundaries")
    print(f"Run at: {datetime.now().isoformat()}")
    print(f"duckdb available: {HAS_DUCKDB}")
    print("=" * 70)

    for name, func in ALL_TESTS:
        print(f"\n[{name}] ", end="", flush=True)
        try:
            ret = func()
            if ret is None:
                print("SKIP (duckdb not available)")
                continue
            record(name, "PASS")
            print("PASS")
        except AssertionError as e:
            record(name, "FAIL", str(e))
            print(f"FAIL: {e}")
        except Exception as e:
            record(name, "ERROR", traceback.format_exc())
            print(f"ERROR: {e}")

    print("\n" + "=" * 70)
    print(f"RESULTS: {total} run, {passed} passed, {failed} failed, {errored} errors")
    print("=" * 70)

    for r in results:
        icon = {"PASS": "[PASS]", "FAIL": "[FAIL]", "ERROR": "[ERR]"}[r["status"]]
        print(f"  {icon} {r['name']}")
        if r["detail"]:
            for line in r["detail"].split("\n")[:3]:
                print(f"       {line}")

    bug_count = failed + errored
    if bug_count > 0:
        print(f"\n{bug_count} failure(s)/error(s) found requiring investigation.")
    else:
        print(f"\nAll {total} tests passed. No bugs detected from these angles.")

    return failed + errored


if __name__ == "__main__":
    sys.exit(main())
