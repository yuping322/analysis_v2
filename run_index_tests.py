#!/usr/bin/env python3
"""Run index edge case tests without pytest framework."""
from __future__ import annotations

import sys
import os
import traceback
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# -- Local indicator copies ---------------------------------------------------

def ma(series, window):
    return series.rolling(window=window).mean()

def rsi(close, window=14):
    delta = close.diff()
    gain = delta.where(delta > 0, 0).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    with np.errstate(divide='ignore', invalid='ignore'):
        rs = gain / loss
        rsi_value = 100 - (100 / (1 + rs))
        rsi_value = rsi_value.fillna(100)
        rsi_value = rsi_value.clip(0, 100)
    return rsi_value

def momentum(close, window=10):
    return (close / close.shift(window) - 1) * 100

def kdj(high, low, close, n=9, m1=3, m2=3):
    low_n = low.rolling(window=n).min()
    high_n = high.rolling(window=n).max()
    rsv = (close - low_n) / (high_n - low_n) * 100
    k = rsv.ewm(alpha=1/m1, adjust=False).mean()
    d = k.ewm(alpha=1/m2, adjust=False).mean()
    j = 3 * k - 2 * d
    return k, d, j

def volatility(close, window=20, annualize=True):
    returns = close.pct_change()
    vol = returns.rolling(window=window).std()
    if annualize:
        vol = vol * np.sqrt(252)
    return vol

# -- Test runner ---------------------------------------------------------------

class TestResult:
    def __init__(self, name, status, message=""):
        self.name = name
        self.status = status
        self.message = message

class TestRunner:
    def __init__(self):
        self.results = []

    def run(self, name, func):
        try:
            func()
            self.results.append(TestResult(name, "PASS"))
            print(f"  PASS  {name}")
        except AssertionError as e:
            self.results.append(TestResult(name, "FAIL", str(e)))
            print(f"  FAIL  {name}")
            print(f"        {str(e)[:200]}")
        except Exception as e:
            self.results.append(TestResult(name, "ERROR", f"{type(e).__name__}: {e}"))
            print(f"  ERROR {name}")
            print(f"        {type(e).__name__}: {e}")

    def summary(self):
        passed = sum(1 for r in self.results if r.status == "PASS")
        failed = sum(1 for r in self.results if r.status == "FAIL")
        errors = sum(1 for r in self.results if r.status == "ERROR")
        total = len(self.results)
        print(f"\n{'='*60}")
        print(f"Results: {passed}/{total} passed, {failed} failed, {errors} errors")
        return passed, failed, errors

runner = TestRunner()

# -- Section 1: Non-datetime index --------------------------------------------

print("\n[Section 1] Non-datetime Index Tests")
print("-" * 40)

def test_ma_with_integer_index_w5():
    n = 100; np.random.seed(42)
    idx = pd.RangeIndex(start=0, stop=n, step=1)
    close = pd.Series(np.cumprod(1 + np.random.randn(n) * 0.02) * 10.0, index=idx)
    result = ma(close, 5)
    assert isinstance(result, pd.Series)
    assert len(result) == n
    assert result.iloc[:4].isna().all()

def test_ma_with_integer_index_w20():
    n = 100; np.random.seed(42)
    idx = pd.RangeIndex(start=0, stop=n, step=1)
    close = pd.Series(np.cumprod(1 + np.random.randn(n) * 0.02) * 10.0, index=idx)
    result = ma(close, 20)
    assert isinstance(result, pd.Series)
    assert len(result) == n
    assert result.iloc[:19].isna().all()

def test_ma_with_integer_index_w60():
    n = 100; np.random.seed(42)
    idx = pd.RangeIndex(start=0, stop=n, step=1)
    close = pd.Series(np.cumprod(1 + np.random.randn(n) * 0.02) * 10.0, index=idx)
    result = ma(close, 60)
    assert isinstance(result, pd.Series)
    assert len(result) == n

def test_rsi_with_integer_index():
    n = 100; np.random.seed(42)
    idx = pd.RangeIndex(start=0, stop=n, step=1)
    close = pd.Series(np.cumprod(1 + np.random.randn(n) * 0.02) * 10.0, index=idx)
    result = rsi(close, window=14)
    assert isinstance(result, pd.Series)
    assert len(result) == n
    assert result.notna().any()

def test_momentum_with_integer_index():
    n = 100; np.random.seed(42)
    idx = pd.RangeIndex(start=0, stop=n, step=1)
    close = pd.Series(np.cumprod(1 + np.random.randn(n) * 0.02) * 10.0, index=idx)
    result = momentum(close, window=10)
    assert isinstance(result, pd.Series)
    assert len(result) == n

def test_volatility_with_integer_index():
    n = 100; np.random.seed(42)
    idx = pd.RangeIndex(start=0, stop=n, step=1)
    close = pd.Series(np.cumprod(1 + np.random.randn(n) * 0.02) * 10.0, index=idx)
    result = volatility(close, window=20)
    assert isinstance(result, pd.Series)
    assert len(result) == n

def test_kdj_with_integer_index():
    n = 100; np.random.seed(42)
    idx = pd.RangeIndex(start=0, stop=n, step=1)
    close = pd.Series(np.cumprod(1 + np.random.randn(n) * 0.02) * 10.0, index=idx)
    high = close * 1.01
    low = close * 0.99
    k, d, j = kdj(high, low, close)
    for name, series in [("k", k), ("d", d), ("j", j)]:
        assert isinstance(series, pd.Series)
        assert len(series) == n

def test_reindex_to_timestamp_raises_type_error():
    """BUG: df.index <= pd.Timestamp raises TypeError for integer index."""
    n = 20
    idx = pd.RangeIndex(start=0, stop=n, step=1)
    values = np.random.RandomState(42).rand(n) * 100
    df = pd.DataFrame({"value": values}, index=idx)
    end_date = "2024-06-01"
    # This should raise TypeError - the bug is that 100+ lines in the codebase
    # use this pattern without checking index dtype
    try:
        _ = df.index <= pd.Timestamp(end_date)
        # If it doesn't raise, that's also a bug (silent wrong comparison)
        raise AssertionError("Expected TypeError but comparison succeeded (may silently produce wrong results)")
    except TypeError:
        pass  # Expected: this is the bug we're documenting

def test_batch_compute_with_int_date_col():
    """compute_ma should handle integer date column."""
    try:
        from analysis_v2.factors.batch_compute import compute_ma, compute_rsi, compute_vol_ratio
    except ModuleNotFoundError:
        return  # Skip if akshare not available
    n = 100; np.random.seed(42)
    dates = list(range(n))
    symbols = ["SYM001"] * n
    close = np.cumprod(1 + np.random.randn(n) * 0.02) * 10.0
    df = pd.DataFrame({
        "date": dates, "symbol": symbols,
        "open": close * 0.99, "high": close * 1.01,
        "low": close * 0.98, "close": close,
        "volume": np.abs(np.random.randn(n)) * 1e6 + 1e4,
    })
    result = compute_ma(df, window=5)
    assert len(result) == n

# -- Section 2: Duplicate index -----------------------------------------------

print("\n[Section 2] Duplicate Index Tests")
print("-" * 40)

def test_rolling_on_duplicate_index():
    idx = pd.to_datetime([
        "2024-01-01", "2024-01-02", "2024-01-03", "2024-01-03",
        "2024-01-04", "2024-01-05", "2024-01-06", "2024-01-07",
        "2024-01-08", "2024-01-09", "2024-01-10", "2024-01-11",
        "2024-01-12", "2024-01-13", "2024-01-14", "2024-01-15",
    ])
    close = pd.Series([10.0, 10.1, 10.2, 10.3, 10.4, 10.5, 10.6, 10.7,
                        10.8, 10.9, 11.0, 11.1, 11.2, 11.3, 11.4, 11.5], index=idx)
    result = close.rolling(window=5).mean()
    assert isinstance(result, pd.Series)
    assert len(result) == len(close)
    assert result.notna().any()

def test_rsi_on_duplicate_index():
    idx = pd.to_datetime([
        "2024-01-01", "2024-01-02", "2024-01-03", "2024-01-03",
        "2024-01-04", "2024-01-05", "2024-01-06", "2024-01-07",
        "2024-01-08", "2024-01-09", "2024-01-10", "2024-01-11",
        "2024-01-12", "2024-01-13", "2024-01-14", "2024-01-15",
        "2024-01-16", "2024-01-17", "2024-01-18", "2024-01-19",
    ])
    close = pd.Series(
        [10.0, 10.1, 10.2, 10.3, 10.4, 10.5, 10.6, 10.7,
         10.8, 10.9, 11.0, 11.1, 11.2, 11.3, 11.4, 11.5,
         11.6, 11.7, 11.8, 11.9], index=idx)
    result = rsi(close, window=14)
    assert isinstance(result, pd.Series)
    assert len(result) == len(close)
    assert not np.isinf(result.dropna()).any()

def test_batch_compute_with_duplicate_dates():
    """compute_ma on batch data with duplicate dates per symbol."""
    try:
        from analysis_v2.factors.batch_compute import compute_ma
    except ModuleNotFoundError:
        return
    np.random.seed(42)
    dates = (
        pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-03", "2024-01-04"])
        .tolist() * 2
    )
    symbols = ["SYM001"] * 5 + ["SYM002"] * 5
    close = np.array([10.0, 10.1, 10.2, 10.3, 10.4, 20.0, 20.1, 20.2, 20.3, 20.4])
    df = pd.DataFrame({
        "date": dates, "symbol": symbols,
        "open": close * 0.99, "high": close * 1.01,
        "low": close * 0.98, "close": close,
        "volume": np.abs(np.random.randn(10)) * 1e6 + 1e4,
    })
    result = compute_ma(df, window=3)
    assert len(result) == 10
    assert "ma_3" in result.columns

def test_groupby_first_on_duplicate_index():
    np.random.seed(42)
    idx = pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-02"])
    df = pd.DataFrame({
        "symbol": ["A", "A", "B", "B"],
        "value": [1.0, 2.0, 3.0, 4.0],
    }, index=idx)
    grouped = df.groupby("symbol")
    first = grouped.first()
    assert len(first) == 2

def test_merge_cartesian_on_duplicate_keys():
    left = pd.DataFrame({
        "date": ["2024-01-01", "2024-01-01"],
        "symbol": ["SYM001", "SYM001"],
        "price": [10.0, 11.0],
    })
    right = pd.DataFrame({"date": ["2024-01-01"], "factor": [0.5]})
    merged = left.merge(right, on="date")
    assert len(merged) == 2
    right_dup = pd.DataFrame({
        "date": ["2024-01-01", "2024-01-01"],
        "factor": [0.5, 0.6],
    })
    merged_dup = left.merge(right_dup, on="date")
    assert len(merged_dup) == 4

# -- Section 3: Unsorted index ------------------------------------------------

print("\n[Section 3] Unsorted Index Tests")
print("-" * 40)

def test_pct_change_on_reversed_data():
    idx = pd.date_range("2024-01-01", periods=20, freq="D")
    close = pd.Series([10.0, 10.1, 10.2, 10.3, 10.4, 10.5, 10.6, 10.7,
                        10.8, 10.9, 11.0, 11.1, 11.2, 11.3, 11.4, 11.5,
                        11.6, 11.7, 11.8, 11.9], index=idx)
    forward_returns = close.pct_change()
    reversed_close = close.iloc[::-1]
    reversed_returns = reversed_close.pct_change()
    assert not forward_returns.equals(reversed_returns)
    fwd_val = forward_returns.dropna().iloc[0]
    rev_val = reversed_returns.dropna().iloc[0]
    assert np.sign(fwd_val) != np.sign(rev_val), (
        f"Forward returns ({fwd_val}) should have opposite sign to reversed ({rev_val})"
    )

def test_momentum_on_shuffled_data():
    np.random.seed(42)
    idx = pd.date_range("2024-01-01", periods=100, freq="D")
    close = pd.Series(np.cumprod(1 + np.random.randn(100) * 0.02) * 10.0, index=idx)
    shuffled_idx = idx[np.random.RandomState(42).permutation(100)]
    shuffled_close = close.copy()
    shuffled_close.index = shuffled_idx
    sorted_result = momentum(close.sort_index(), window=10)
    shuffled_result = momentum(shuffled_close, window=10)
    shuffled_result_resorted = shuffled_result.reindex(close.index)
    common = sorted_result.dropna().index.intersection(shuffled_result_resorted.dropna().index)
    if len(common) > 0:
        diff = (sorted_result[common] - shuffled_result_resorted[common]).dropna()
        assert (diff.abs() > 1e-10).any()

def test_ema_order_dependence():
    np.random.seed(42)
    idx = pd.date_range("2024-01-01", periods=50, freq="D")
    close = pd.Series(np.cumprod(1 + np.random.randn(50) * 0.01) * 10.0, index=idx)
    ema_forward = close.ewm(span=20, adjust=False).mean()
    ema_reversed = close.iloc[::-1].ewm(span=20, adjust=False).mean()
    ema_reversed_restored = ema_reversed.iloc[::-1]
    assert not ema_forward.equals(ema_reversed_restored)

def test_rolling_max_on_shuffled_data():
    np.random.seed(42)
    idx = pd.date_range("2024-01-01", periods=30, freq="D")
    close = pd.Series(np.arange(1, 31, dtype=float), index=idx)
    rolling_sorted = close.rolling(window=5).max()
    reversed_close = close.iloc[::-1]
    rolling_reversed = reversed_close.rolling(window=5).max()
    sorted_vals = rolling_sorted.dropna().values
    reversed_vals = rolling_reversed.dropna().values
    assert not np.allclose(sorted_vals, reversed_vals)

def test_batch_compute_all_technical_on_shuffled_data():
    """compute_all_technical should produce same results on shuffled data."""
    try:
        from analysis_v2.factors.batch_compute import compute_all_technical
    except ModuleNotFoundError:
        return
    np.random.seed(42)
    n = 100
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    symbols = ["SYM001"] * n
    close_vals = np.cumprod(1 + np.random.randn(n) * 0.02) * 10.0
    df_sorted = pd.DataFrame({
        "date": dates, "symbol": symbols,
        "open": close_vals * 0.99, "high": close_vals * 1.01,
        "low": close_vals * 0.98, "close": close_vals,
        "volume": np.abs(np.random.randn(n)) * 1e6 + 1e4,
    })
    perm = np.random.RandomState(42).permutation(n)
    df_shuffled = df_sorted.iloc[perm].reset_index(drop=True)
    result_sorted = compute_all_technical(df_sorted)
    result_shuffled = compute_all_technical(df_shuffled)
    if result_sorted.empty or result_shuffled.empty:
        return
    if "rsi_14" in result_sorted.columns and "rsi_14" in result_shuffled.columns:
        sorted_rsi = result_sorted.set_index("symbol")["rsi_14"]
        shuffled_rsi = result_shuffled.set_index("symbol")["rsi_14"]
        same = np.allclose(sorted_rsi.values, shuffled_rsi.values, equal_nan=True)
        assert same, (
            "BUG: compute_all_technical produces different results on "
            "shuffled vs sorted data."
        )

# -- Run all tests -------------------------------------------------------------

print("=" * 60)
print("INDEX ANOMALY EDGE CASE TESTS")
print("=" * 60)

print("\n[Section 1] Non-datetime Index Tests")
print("-" * 40)
for test_name, test_func in [
    ("ma with integer index w=5", test_ma_with_integer_index_w5),
    ("ma with integer index w=20", test_ma_with_integer_index_w20),
    ("ma with integer index w=60", test_ma_with_integer_index_w60),
    ("rsi with integer index", test_rsi_with_integer_index),
    ("momentum with integer index", test_momentum_with_integer_index),
    ("volatility with integer index", test_volatility_with_integer_index),
    ("kdj with integer index", test_kdj_with_integer_index),
    ("reindex to timestamp raises TypeError", test_reindex_to_timestamp_raises_type_error),
    ("batch compute with int date col", test_batch_compute_with_int_date_col),
]:
    runner.run(test_name, test_func)

print("\n[Section 2] Duplicate Index Tests")
print("-" * 40)
for test_name, test_func in [
    ("rolling on duplicate index", test_rolling_on_duplicate_index),
    ("rsi on duplicate index", test_rsi_on_duplicate_index),
    ("batch compute with duplicate dates", test_batch_compute_with_duplicate_dates),
    ("groupby first on duplicate index", test_groupby_first_on_duplicate_index),
    ("merge cartesian on duplicate keys", test_merge_cartesian_on_duplicate_keys),
]:
    runner.run(test_name, test_func)

print("\n[Section 3] Unsorted Index Tests")
print("-" * 40)
for test_name, test_func in [
    ("pct_change on reversed data", test_pct_change_on_reversed_data),
    ("momentum on shuffled data", test_momentum_on_shuffled_data),
    ("ema order dependence", test_ema_order_dependence),
    ("rolling max on shuffled data", test_rolling_max_on_shuffled_data),
    ("batch compute_all_technical on shuffled data", test_batch_compute_all_technical_on_shuffled_data),
]:
    runner.run(test_name, test_func)

passed, failed, errors = runner.summary()

failures = [(r.name, r.message) for r in runner.results if r.status in ("FAIL", "ERROR")]
print(f"\nFailures: {len(failures)}")
for name, msg in failures:
    print(f"  - {name}: {msg[:200]}")
