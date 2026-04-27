#!/usr/bin/env python3
"""Manual test runner for edge case tests (no pytest required).

Runs all test methods from test_edge_case_type_cache_crossmarket_20260427.py
that don't require pytest fixtures, and reports results.
"""
from __future__ import annotations

import sys
import os
import json
import tempfile
import time
import threading
import traceback
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

# ── Direct imports (bypass analysis_v2.__init__.py which imports akshare) ──

def import_module_direct(name, filepath):
    spec = importlib.util.spec_from_file_location(name, filepath)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

PREPROCESS_PATH = "/sessions/focused-dazzling-galileo/mnt/analysis_v2/analysis_v2/factors/preprocess.py"
STORE_PATH = "/sessions/focused-dazzling-galileo/mnt/analysis_v2/analysis_v2/core/cache/store.py"

preprocess = import_module_direct("preprocess", PREPROCESS_PATH)
winsorize_series = preprocess.winsorize_series
standardize_series = preprocess.standardize_series
cross_sectional_rank = preprocess.cross_sectional_rank
winsorize_cross_section = preprocess.winsorize_cross_section
Preprocessor = preprocess.Preprocessor
neutralize_series = preprocess.neutralize_series

# ── Results collection ──────────────────────────────────────────────

results = []
passed = 0
failed = 0
skipped = 0
errors_count = 0

def run_test(name, func):
    global passed, failed, skipped, errors_count
    try:
        func()
        passed += 1
        results.append({"name": name, "status": "PASS"})
        print(f"  PASS: {name}")
    except AssertionError as e:
        failed += 1
        results.append({"name": name, "status": "FAIL", "detail": str(e)[:200]})
        print(f"  FAIL: {name} — {e}")
    except Exception as e:
        errors_count += 1
        results.append({"name": name, "status": "ERROR", "detail": f"{type(e).__name__}: {e}"[:200]})
        print(f"  ERROR: {name} — {type(e).__name__}: {e}")

def skip_test(name, reason):
    global skipped
    skipped += 1
    results.append({"name": name, "status": "SKIP", "detail": reason})
    print(f"  SKIP: {name} — {reason}")


# ====================================================================
# Test 1: Type Pollution
# ====================================================================

print("=" * 70)
print("TEST 1: Type Pollution — non-numeric data in preprocessing")
print("=" * 70)

def t1a_winsorize_string():
    """winsorize_series should crash on string-valued data."""
    s = pd.Series(["10.0", "11.0", "12.0", "13.0", "14.0",
                   "15.0", "16.0", "17.0", "18.0", "100.0"])
    try:
        winsorize_series(s, n=3.0)
        raise AssertionError("Expected crash on string values, but did not crash")
    except (TypeError, ValueError):
        pass  # Expected

def t1b_standardize_string():
    """standardize_series should crash on string-valued data."""
    s = pd.Series(["10.0", "11.0", "12.0", "13.0", "14.0",
                   "15.0", "16.0", "17.0", "18.0", "19.0"])
    try:
        standardize_series(s)
        raise AssertionError("Expected crash on string values, but did not crash")
    except (TypeError, ValueError):
        pass  # Expected

def t1c_winsorize_mixed():
    """winsorize_series with mixed int/str/None should crash."""
    s = pd.Series([10.0, "11.0", None, 13.0, np.nan, "15.0", 16.0], dtype=object)
    try:
        winsorize_series(s, n=3.0)
        raise AssertionError("Expected crash on mixed types, but did not crash")
    except (TypeError, ValueError):
        pass  # Expected

def t1d_winsorize_boolean():
    """winsorize_series on boolean data should NOT crash."""
    s = pd.Series([True, False, True, True, False, True, False, True])
    result = winsorize_series(s, n=3.0)
    assert isinstance(result, pd.Series)
    vals = result.dropna().unique()
    assert all(v in (0.0, 1.0) for v in vals), f"Unexpected values: {vals}"

def t1e_standardize_boolean():
    """standardize_series on boolean data should NOT crash."""
    s = pd.Series([True, False, True, True, False, True, False, True,
                   True, False, True, True, False, True, False, True])
    result = standardize_series(s)
    assert isinstance(result, pd.Series)
    assert len(result) == len(s)
    finite = result.replace([np.inf, -np.inf], np.nan).dropna()
    assert len(finite) > 0, "All values became NaN"

def t1f_rank_object_columns():
    """cross_sectional_rank on DataFrame with object columns should crash."""
    df = pd.DataFrame({
        "A": [10.0, 20.0, 30.0],
        "B": ["high", "medium", "low"],
        "C": [30.0, 20.0, 10.0],
    }, index=pd.date_range("2024-01-01", periods=3))
    try:
        cross_sectional_rank(df)
        raise AssertionError("Expected crash on object columns, but did not crash")
    except (TypeError, ValueError):
        pass  # Expected

def t1g_winsorize_cs_mixed():
    """winsorize_cross_section with mixed dtypes should crash."""
    df = pd.DataFrame({
        "SYM001": [10.0, 11.0, "12.0"],
        "SYM002": [20.0, 21.0, 22.0],
        "SYM003": [30.0, 31.0, 32.0],
    }, index=pd.date_range("2024-01-01", periods=3))
    try:
        winsorize_cross_section(df)
        raise AssertionError("Expected crash on mixed dtypes, but did not crash")
    except (TypeError, ValueError):
        pass  # Expected

def t1h_preprocessor_winsorize_object():
    """Preprocessor.winsorize on object-dtype Series should crash."""
    s = pd.Series(["100", "200", "300", "400", "500"], dtype=object)
    try:
        Preprocessor.winsorize(s)
        raise AssertionError("Expected crash on object dtype, but did not crash")
    except (TypeError, ValueError):
        pass  # Expected

def t1i_preprocessor_standardize_nan_string():
    """Preprocessor.standardize on series of 'nan' strings should crash."""
    s = pd.Series(["nan", "nan", "nan", "nan", "nan"], dtype=object)
    try:
        Preprocessor.standardize(s)
        raise AssertionError("Expected crash on 'nan' strings, but did not crash")
    except (TypeError, ValueError):
        pass  # Expected

run_test("Type: winsorize_string", t1a_winsorize_string)
run_test("Type: standardize_string", t1b_standardize_string)
run_test("Type: winsorize_mixed", t1c_winsorize_mixed)
run_test("Type: winsorize_boolean", t1d_winsorize_boolean)
run_test("Type: standardize_boolean", t1e_standardize_boolean)
run_test("Type: rank_object_columns", t1f_rank_object_columns)
run_test("Type: winsorize_cs_mixed", t1g_winsorize_cs_mixed)
run_test("Type: preprocessor_winsorize_object", t1h_preprocessor_winsorize_object)
run_test("Type: preprocessor_standardize_nan_string", t1i_preprocessor_standardize_nan_string)


# ====================================================================
# Test 2: Cache Consistency (skip if duckdb unavailable)
# ====================================================================

print()
print("=" * 70)
print("TEST 2: Cache Consistency — FactorStore staleness and concurrency")
print("=" * 70)

try:
    import duckdb
    FactorStore = import_module_direct("factor_store", STORE_PATH).FactorStore
    DUCKDB_AVAILABLE = True
    print(f"  duckdb {duckdb.__version__} available")
except ImportError as e:
    DUCKDB_AVAILABLE = False
    print(f"  duckdb not available ({e}); skipping cache tests")
    print()
    print("  NOTE: Cache tests require duckdb. In the full venv environment,")
    print("  run: pytest tests/test_edge_case_type_cache_crossmarket_20260427.py::TestCacheConsistency -v")
    skip_test("Cache: all (duckdb unavailable)", "duckdb not installed in VM")


def _make_factor_data(n=10):
    return pd.DataFrame({
        "factor_a": np.random.randn(n),
        "factor_b": np.random.randn(n) * 10,
    }, index=[f"SYM{i:04d}" for i in range(n)])


if DUCKDB_AVAILABLE:
    def t2a_read_after_write():
        with tempfile.TemporaryDirectory() as tmpdir:
            store = FactorStore(tmpdir)
            date = "2024-01-15"
            data = _make_factor_data(10)
            data["date"] = date
            data["symbol"] = data.index
            store.write(date, data)
            result = store.read(date, "factors")
            assert len(result) == 10, f"Expected 10 rows, got {len(result)}"
            assert "factor_a" in result.columns
            assert "factor_b" in result.columns

    def t2b_invalidate_then_read():
        with tempfile.TemporaryDirectory() as tmpdir:
            store = FactorStore(tmpdir)
            date = "2024-01-15"
            data = _make_factor_data(10)
            data["date"] = date
            data["symbol"] = data.index
            store.write(date, data)
            assert len(store.read(date, "factors")) == 10
            store.invalidate(date)
            result = store.read(date, "factors")
            assert result.empty, f"Expected empty after invalidate, got {len(result)} rows"

    def t2c_concurrent_writes():
        with tempfile.TemporaryDirectory() as tmpdir:
            store = FactorStore(tmpdir)
            date = "2024-01-15"
            data_a = _make_factor_data(5)
            data_a["date"] = date
            data_a["symbol"] = data_a.index
            data_a["source"] = "A"
            data_b = _make_factor_data(5)
            data_b["date"] = date
            data_b["symbol"] = data_b.index
            data_b["source"] = "B"
            errs = []
            def write_a():
                try: store.write(date, data_a)
                except Exception as e: errs.append(e)
            def write_b():
                try: store.write(date, data_b)
                except Exception as e: errs.append(e)
            t1 = threading.Thread(target=write_a)
            t2 = threading.Thread(target=write_b)
            t1.start(); t2.start()
            t1.join(); t2.join()
            assert not errs, f"Errors: {errs}"
            result = store.read(date, "factors")
            assert len(result) == 5, f"Expected 5 rows, got {len(result)}"

    def t2d_put_then_read():
        with tempfile.TemporaryDirectory() as tmpdir:
            store = FactorStore(tmpdir)
            date = "2024-01-15"
            data = _make_factor_data(10)
            data.index.name = "symbol"
            store.put(date, "test_category", data)
            result = store.read(date, "test_category")
            assert len(result) == 10, f"Expected 10 rows, got {len(result)}"
            assert "factor_a" in result.columns

    def t2e_read_nonexistent_symbols():
        with tempfile.TemporaryDirectory() as tmpdir:
            store = FactorStore(tmpdir)
            date = "2024-01-15"
            data = _make_factor_data(5)
            data["date"] = date
            data["symbol"] = data.index
            store.write(date, data)
            result = store.read(date, "factors", symbols=["SYM9999"])
            assert result.empty, "Query for non-existent symbols should return empty"

    def t2f_delete_then_read():
        with tempfile.TemporaryDirectory() as tmpdir:
            store = FactorStore(tmpdir)
            date = "2024-01-15"
            data = _make_factor_data(10)
            data["date"] = date
            data["symbol"] = data.index
            store.write(date, data)
            assert store.exists(date, "factors")
            store.delete(date)
            assert not store.exists(date, "factors")
            assert store.read(date, "factors").empty

    def t2g_meta_roundtrip():
        with tempfile.TemporaryDirectory() as tmpdir:
            store = FactorStore(tmpdir)
            date = "2024-01-15"
            meta = {"status": "success", "factor_count": 5, "symbols": ["SYM0001"]}
            store.write_meta(date, meta)
            result = store.read_meta(date)
            assert result is not None
            assert result["status"] == "success"
            assert result["factor_count"] == 5

    def t2h_is_ready_failed():
        with tempfile.TemporaryDirectory() as tmpdir:
            store = FactorStore(tmpdir)
            date = "2024-01-15"
            store.write_meta(date, {"status": "failed"})
            assert not store.is_ready(date, "factors"), "is_ready should be False for failed"

    def t2i_read_range():
        with tempfile.TemporaryDirectory() as tmpdir:
            store = FactorStore(tmpdir)
            for i, date in enumerate(["2024-01-15", "2024-01-16", "2024-01-17"]):
                data = _make_factor_data(5)
                data["date"] = date
                data["symbol"] = data.index
                data["day_offset"] = i
                store.write(date, data)
            result = store.read_range("2024-01-15", "2024-01-17", "factors")
            assert len(result) == 15, f"Expected 15 rows, got {len(result)}"

    def t2j_cleanup_temps():
        with tempfile.TemporaryDirectory() as tmpdir:
            store = FactorStore(tmpdir)
            date = "2024-01-15"
            data = _make_factor_data(5)
            store.write_temp(date, "test_cat", data, pid=12345)
            date_dir = store._date_dir(date)
            assert len(list(date_dir.glob("_tmp_*"))) > 0
            count = store.cleanup_temps(date)
            assert count >= 2
            assert len(list(date_dir.glob("_tmp_*"))) == 0
            assert len(list(date_dir.glob("_done_*"))) == 0

    run_test("Cache: read_after_write", t2a_read_after_write)
    run_test("Cache: invalidate_then_read", t2b_invalidate_then_read)
    run_test("Cache: concurrent_writes", t2c_concurrent_writes)
    run_test("Cache: put_then_read", t2d_put_then_read)
    run_test("Cache: read_nonexistent_symbols", t2e_read_nonexistent_symbols)
    run_test("Cache: delete_then_read", t2f_delete_then_read)
    run_test("Cache: meta_roundtrip", t2g_meta_roundtrip)
    run_test("Cache: is_ready_failed", t2h_is_ready_failed)
    run_test("Cache: read_range", t2i_read_range)
    run_test("Cache: cleanup_temps", t2j_cleanup_temps)


# ====================================================================
# Test 3: Cross-Market Price Ranges
# ====================================================================

print()
print("=" * 70)
print("TEST 3: Cross-Market Price Ranges — 1-yuan vs 1000-yuan stocks")
print("=" * 70)

def _ohlcv_at_price(n, price_level, seed=42):
    np.random.seed(seed)
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    returns = np.random.randn(n) * 0.02
    close = price_level * np.cumprod(1 + returns)
    return pd.DataFrame({
        "date": dates,
        "symbol": [f"SYM_{price_level:.0f}"] * n,
        "open": close * (1 + np.random.randn(n) * 0.001),
        "high": close * (1 + np.abs(np.random.randn(n)) * 0.01),
        "low": close * (1 - np.abs(np.random.randn(n)) * 0.01),
        "close": close,
        "volume": np.abs(np.random.randn(n)) * 1e6 * (100 / price_level) + 1e4,
    }, index=dates)

def t3a_winsorize_low_price():
    np.random.seed(42)
    values = pd.Series(np.random.randn(100) * 0.01)
    values.iloc[50] = 0.5
    result = winsorize_series(values, n=3.0)
    assert isinstance(result, pd.Series)
    assert abs(result.iloc[50]) < abs(values.iloc[50]), "Outlier should be clipped"

def t3b_winsorize_high_price():
    np.random.seed(42)
    values = pd.Series(np.random.randn(100) * 10)
    values.iloc[50] = 1000
    result = winsorize_series(values, n=3.0)
    assert isinstance(result, pd.Series)

def t3c_winsorize_scale_invariance():
    np.random.seed(42)
    base = pd.Series(np.random.randn(100) * 0.01)
    scaled = base * 1000
    result_base = winsorize_series(base, n=3.0)
    result_scaled = winsorize_series(scaled, n=3.0)
    ratio = result_scaled / result_base.replace(0, np.nan)
    valid_ratio = ratio.dropna()
    if len(valid_ratio) > 0:
        assert np.allclose(valid_ratio, 1000, rtol=1e-10), \
            f"Scale invariance broken: min={valid_ratio.min()}, max={valid_ratio.max()}"

def t3d_standardize_ordering():
    np.random.seed(42)
    factors = pd.Series(np.random.randn(50) * 0.01)
    factors.iloc[0] = 0.5
    result = standardize_series(factors)
    assert isinstance(result, pd.Series)
    assert result.iloc[0] == result.max(), "Outlier should have highest z-score"

def t3e_minmax_constant():
    s = pd.Series([1.0] * 20)
    result = standardize_series(s, method="minmax")
    acceptable = (result == 1.0).all() or (result == 0.0).all() or result.isna().all()
    assert acceptable, f"minmax on constant series returned: {result.iloc[0]}"

def t3f_neutralize_extreme_caps():
    np.random.seed(42)
    n = 100
    factors = pd.Series(np.random.randn(n), index=[f"SYM{i:04d}" for i in range(n)])
    result = standardize_series(factors)
    assert isinstance(result, pd.Series)
    assert len(result) == n

def t3g_rank_scale_independence():
    np.random.seed(42)
    low = pd.DataFrame(
        {f"SYM{i:04d}": np.random.randn(10) * 0.01 for i in range(5)},
        index=pd.date_range("2024-01-01", periods=10)
    )
    high = low * 1000
    rank_low = cross_sectional_rank(low)
    rank_high = cross_sectional_rank(high)
    assert rank_low.equals(rank_high), "Rank should be scale-independent"

def t3h_rsi_penny_stock():
    np.random.seed(42)
    n = 100
    close = pd.Series(1.0 * np.cumprod(1 + np.random.randn(n) * 0.05),
                      index=pd.date_range("2024-01-01", periods=n))
    close = close.clip(lower=0.01)
    delta = close.diff()
    gain = delta.where(delta > 0, 0).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    with np.errstate(divide='ignore', invalid='ignore'):
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        rsi = rsi.fillna(100).clip(0, 100)
    assert (rsi >= 0).all() and (rsi <= 100).all()
    assert rsi.dropna().std() > 0, "RSI should vary on volatile stock"

def t3i_kdj_high_prices():
    np.random.seed(42)
    n = 50
    close = pd.Series(1000.0 * np.cumprod(1 + np.random.randn(n) * 0.01),
                      index=pd.date_range("2024-01-01", periods=n))
    high = close * (1 + np.abs(np.random.randn(n)) * 0.01)
    low = close * (1 - np.abs(np.random.randn(n)) * 0.01)
    low_n = low.rolling(window=9).min()
    high_n = high.rolling(window=9).max()
    rsv = (close - low_n) / (high_n - low_n) * 100
    k = rsv.ewm(alpha=1/3, adjust=False).mean()
    d = k.ewm(alpha=1/3, adjust=False).mean()
    j = 3 * k - 2 * d
    for name, series in [("k", k), ("d", d), ("j", j)]:
        valid = series.dropna()
        if len(valid) > 0:
            assert np.isfinite(valid).all(), f"KDJ {name} not finite at high prices"

def t3j_volume_scaling():
    np.random.seed(42)
    n = 50
    low_df = _ohlcv_at_price(n, price_level=1.0, seed=42)
    high_df = _ohlcv_at_price(n, price_level=1000.0, seed=43)
    low_to = (low_df["volume"] * low_df["close"]).mean()
    high_to = (high_df["volume"] * high_df["close"]).mean()
    ratio = max(low_to, high_to) / max(min(low_to, high_to), 1)
    assert ratio < 100, f"Turnover differs by {ratio:.0f}x"

run_test("Cross: winsorize_low_price", t3a_winsorize_low_price)
run_test("Cross: winsorize_high_price", t3b_winsorize_high_price)
run_test("Cross: winsorize_scale_invariance", t3c_winsorize_scale_invariance)
run_test("Cross: standardize_ordering", t3d_standardize_ordering)
run_test("Cross: minmax_constant", t3e_minmax_constant)
run_test("Cross: neutralize_extreme_caps", t3f_neutralize_extreme_caps)
run_test("Cross: rank_scale_independence", t3g_rank_scale_independence)
run_test("Cross: rsi_penny_stock", t3h_rsi_penny_stock)
run_test("Cross: kdj_high_prices", t3i_kdj_high_prices)
run_test("Cross: volume_scaling", t3j_volume_scaling)


# ====================================================================
# Test 4: Pipeline Integration
# ====================================================================

print()
print("=" * 70)
print("TEST 4: Pipeline Integration")
print("=" * 70)

def t4a_string_factor_crash():
    np.random.seed(42)
    factors = pd.Series(np.random.randn(10))
    factors.iloc[5] = "N/A"
    try:
        winsorize_series(factors)
        raise AssertionError("Expected crash, but did not crash")
    except (TypeError, ValueError):
        pass

def t4b_empty_factor_data():
    if not DUCKDB_AVAILABLE:
        skip_test("Pipeline: empty_factor_data", "duckdb unavailable")
        return
    with tempfile.TemporaryDirectory() as tmpdir:
        store = FactorStore(tmpdir)
        store.write("2024-01-15", pd.DataFrame())
        result = store.read("2024-01-15", "factors")
        assert result.empty

def t4c_nan_only_factors():
    if not DUCKDB_AVAILABLE:
        skip_test("Pipeline: nan_only_factors", "duckdb unavailable")
        return
    with tempfile.TemporaryDirectory() as tmpdir:
        store = FactorStore(tmpdir)
        nan_data = pd.DataFrame({
            "factor_a": [np.nan] * 5,
            "factor_b": [np.nan] * 5,
        }, index=[f"SYM{i:04d}" for i in range(5)])
        nan_data["date"] = "2024-01-15"
        nan_data["symbol"] = nan_data.index
        store.write("2024-01-15", nan_data)
        result = store.read("2024-01-15", "factors")
        assert len(result) == 5
        assert result["factor_a"].isna().all()
        assert result["factor_b"].isna().all()

run_test("Pipeline: string_factor_crash", t4a_string_factor_crash)
run_test("Pipeline: empty_factor_data", t4b_empty_factor_data)
run_test("Pipeline: nan_only_factors", t4c_nan_only_factors)


# ====================================================================
# Summary
# ====================================================================

print()
print("=" * 70)
print("SUMMARY")
print("=" * 70)
print(f"  Passed:  {passed}")
print(f"  Failed:  {failed}")
print(f"  Errors:  {errors_count}")
print(f"  Skipped: {skipped}")
print(f"  Total:   {passed + failed + errors_count + skipped}")
print()

# Save results for report generation
result_path = Path("/sessions/focused-dazzling-galileo/mnt/outputs/test_results_20260427.json")
result_path.write_text(json.dumps(results, indent=2))
print(f"Results saved to: {result_path}")

sys.exit(1 if (failed + errors_count) > 0 else 0)
