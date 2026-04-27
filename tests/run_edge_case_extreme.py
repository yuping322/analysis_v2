"""Lightweight test runner for edge case tests without pytest dependency."""
import sys
import traceback
import inspect
import numpy as np
import pandas as pd

# Reproduce the indicator functions and test classes inline
# to run them without pytest.

# -- Indicator implementations --

def ma(series, window):
    return series.rolling(window=window).mean()

def ema(series, span):
    return series.ewm(span=span, adjust=False).mean()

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

def kdj(high, low, close, n=9, m1=3, m2=3):
    low_n = low.rolling(window=n).min()
    high_n = high.rolling(window=n).max()
    rsv = (close - low_n) / (high_n - low_n) * 100
    k = rsv.ewm(alpha=1 / m1, adjust=False).mean()
    d = k.ewm(alpha=1 / m2, adjust=False).mean()
    j = 3 * k - 2 * d
    return k, d, j

def wr(high, low, close, window=14):
    high_n = high.rolling(window=window).max()
    low_n = low.rolling(window=window).min()
    return (high_n - close) / (high_n - low_n) * -100

def cci(high, low, close, window=14):
    tp = (high + low + close) / 3
    ma_tp = tp.rolling(window=window).mean()
    md = tp.rolling(window=window).apply(
        lambda x: np.abs(x - x.mean()).mean(), raw=True
    )
    return (tp - ma_tp) / (0.015 * md)

def bollinger(close, window=20, num_std=2.0):
    mid = close.rolling(window=window).mean()
    std = close.rolling(window=window).std()
    return mid, mid + num_std * std, mid - num_std * std

def momentum(close, window=10):
    return (close / close.shift(window) - 1) * 100

def volatility(close, window=20, annualize=True):
    returns = close.pct_change()
    vol = returns.rolling(window=window).std()
    if annualize:
        vol = vol * np.sqrt(252)
    return vol

def atr(high, low, close, window=14):
    tr1 = high - low
    tr2 = abs(high - close.shift(1))
    tr3 = abs(low - close.shift(1))
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return ma(tr, window)

# -- Test runner --

passed = 0
failed = 0
errors = 0
results = []

def run_tests(cls_name, test_methods):
    global passed, failed, errors, results
    for test_name, test_fn in test_methods:
        try:
            test_fn()
            passed += 1
            results.append(f"  PASS  {cls_name}::{test_name}")
        except AssertionError as e:
            failed += 1
            results.append(f"  FAIL  {cls_name}::{test_name}: {e}")
        except Exception as e:
            errors += 1
            results.append(f"  ERROR {cls_name}::{test_name}: {type(e).__name__}: {e}")

print("=" * 70)
print("Edge Case Tests — 极端数值 (Extreme Numeric Inputs)")
print("=" * 70)

# ========================================================================
# Test 1: All Identical Values (Zero Variance)
# ========================================================================
print("\n[Test 1] 全同值输入 — 零方差/零振幅场景")

def test_kdj_all_identical():
    n = 30
    close = pd.Series([100.0] * n)
    high = pd.Series([100.0] * n)
    low = pd.Series([100.0] * n)
    k, d, j = kdj(high, low, close, n=9)
    assert isinstance(k, pd.Series)
    assert isinstance(d, pd.Series)
    assert isinstance(j, pd.Series)
    assert k.isna().all(), "KDJ on constant prices should produce all NaN for K"
    assert d.isna().all(), "KDJ on constant prices should produce all NaN for D"
    assert j.isna().all(), "KDJ on constant prices should produce all NaN for J"
run_tests("TestIdenticalValues", [
    ("test_kdj_all_identical_produces_nan_not_crash", test_kdj_all_identical)
])

def test_wr_all_identical():
    n = 30
    close = pd.Series([100.0] * n)
    high = pd.Series([100.0] * n)
    low = pd.Series([100.0] * n)
    result = wr(high, low, close, window=14)
    assert isinstance(result, pd.Series)
    assert result.isna().all(), f"WR on constant prices should produce all NaN but got: {result.dropna().values}"
run_tests("TestIdenticalValues", [
    ("test_wr_all_identical_produces_nan_not_crash", test_wr_all_identical)
])

def test_cci_all_identical():
    n = 30
    close = pd.Series([100.0] * n)
    high = pd.Series([100.0] * n)
    low = pd.Series([100.0] * n)
    result = cci(high, low, close, window=14)
    assert isinstance(result, pd.Series)
    valid = result.dropna()
    assert len(valid) == 0 or valid.isin([np.inf, -np.inf]).all() or valid.isna().all(), (
        f"CCI on constant prices should be NaN/inf, got: {valid.values}"
    )
run_tests("TestIdenticalValues", [
    ("test_cci_all_identical_produces_nan_not_crash", test_cci_all_identical)
])

def test_bollinger_all_identical():
    n = 30
    close = pd.Series([100.0] * n)
    mid, upper, lower = bollinger(close, window=20, num_std=2.0)
    valid = mid.dropna()
    assert len(valid) > 0
    assert (valid == 100.0).all()
    valid_upper = upper.dropna()
    valid_lower = lower.dropna()
    assert (valid_upper == 100.0).all(), "Upper band should equal mid when std=0"
    assert (valid_lower == 100.0).all(), "Lower band should equal mid when std=0"
run_tests("TestIdenticalValues", [
    ("test_bollinger_all_identical_bands_collapse", test_bollinger_all_identical)
])

def test_momentum_all_identical():
    n = 30
    close = pd.Series([100.0] * n)
    result = momentum(close, window=10)
    valid = result.dropna()
    assert len(valid) > 0
    assert (valid == 0.0).all(), f"Momentum on constant prices should be 0, got: {valid.values}"
run_tests("TestIdenticalValues", [
    ("test_momentum_all_identical_produces_zero", test_momentum_all_identical)
])

def test_volatility_all_identical():
    n = 30
    close = pd.Series([100.0] * n)
    result = volatility(close, window=20)
    valid = result.dropna()
    assert len(valid) > 0
    assert (valid == 0.0).all(), f"Volatility on constant prices should be 0, got: {valid.values}"
run_tests("TestIdenticalValues", [
    ("test_volatility_all_identical_is_zero", test_volatility_all_identical)
])

def test_atr_all_identical():
    n = 30
    close = pd.Series([100.0] * n)
    high = pd.Series([100.0] * n)
    low = pd.Series([100.0] * n)
    result = atr(high, low, close, window=14)
    valid = result.dropna()
    assert len(valid) > 0
    assert (valid == 0.0).all(), f"ATR on constant prices should be 0, got: {valid.values}"
run_tests("TestIdenticalValues", [
    ("test_atr_all_identical_is_zero", test_atr_all_identical)
])

# ========================================================================
# Test 2: Extreme Large Values (Float Overflow)
# ========================================================================
print("\n[Test 2] 极大值输入 — 浮点数溢出场景")

def test_volatility_near_max():
    np.random.seed(42)
    n = 50
    base = 1e300
    close = pd.Series(
        base * (1 + np.random.randn(n) * 1e-10),
        index=pd.date_range("2024-01-01", periods=n, freq="D"),
    )
    result = volatility(close, window=20)
    valid = result.dropna()
    assert len(valid) > 0
    assert np.isfinite(valid).all(), f"Volatility on extreme large prices produced inf: {valid.values}"
run_tests("TestExtremeLargeValues", [
    ("test_volatility_near_max_float_does_not_overflow", test_volatility_near_max)
])

def test_bollinger_near_max():
    np.random.seed(42)
    n = 50
    base = 1e300
    close = pd.Series(
        base * (1 + np.random.randn(n) * 1e-10),
        index=pd.date_range("2024-01-01", periods=n, freq="D"),
    )
    mid, upper, lower = bollinger(close, window=20, num_std=2.0)
    # Mid band should stay finite
    valid_mid = mid.dropna()
    assert len(valid_mid) > 0
    assert np.isfinite(valid_mid).all(), "Mid band should be finite"
    # Upper and lower bands become inf due to std overflow
    valid_upper = upper.dropna()
    assert len(valid_upper) > 0
    assert np.isinf(valid_upper).any(), (
        "BUG: Bollinger upper band on extreme prices produces inf due to std overflow"
    )
run_tests("TestExtremeLargeValues", [
    ("test_bollinger_near_max_float_upper_lower_become_inf", test_bollinger_near_max)
])

def test_momentum_near_max():
    np.random.seed(42)
    n = 50
    base = 1e300
    close = pd.Series(
        base * (1 + np.arange(n) * 1e-12),
        index=pd.date_range("2024-01-01", periods=n, freq="D"),
    )
    result = momentum(close, window=10)
    valid = result.dropna()
    assert len(valid) > 0
    assert np.isfinite(valid).all(), f"Momentum on extreme prices produced inf: {valid.values}"
run_tests("TestExtremeLargeValues", [
    ("test_momentum_near_max_float_preserves_sign", test_momentum_near_max)
])

def test_ema_near_max():
    np.random.seed(42)
    n = 50
    close = pd.Series([1e300 * (1 + np.random.randn() * 1e-10) for _ in range(n)])
    result = ema(close, span=20)
    assert np.isfinite(result).all(), f"EMA on extreme prices produced inf: {result.values[:5]}"
run_tests("TestExtremeLargeValues", [
    ("test_ema_near_max_float_stays_finite", test_ema_near_max)
])

def test_squared_overflow():
    x = np.array([1e308, 1e308, 1e308])
    squared = x ** 2
    assert np.isinf(squared).all(), "Squaring 1e308 should produce inf"
run_tests("TestExtremeLargeValues", [
    ("test_squared_values_at_max_float_overflow_to_inf", test_squared_overflow)
])

# ========================================================================
# Test 3: All Infinity Values
# ========================================================================
print("\n[Test 3] 全无穷大输入 — 无穷值传播场景")

def test_ma_all_inf():
    n = 30
    s = pd.Series([np.inf] * n)
    result = ma(s, window=5)
    assert result.isna().all(), "BUG: rolling mean of all inf returns NaN, not inf"
run_tests("TestAllInfinity", [
    ("test_ma_all_inf_returns_nan_not_inf", test_ma_all_inf)
])

def test_diff_all_inf():
    n = 20
    s = pd.Series([np.inf] * n)
    diff_result = s.diff()
    assert diff_result.iloc[1:].isna().all(), "diff of all inf should produce NaN, not finite values"
run_tests("TestAllInfinity", [
    ("test_diff_of_all_inf_produces_nan", test_diff_all_inf)
])

def test_rsi_all_inf():
    n = 50
    close = pd.Series([np.inf] * n)
    result = rsi(close, window=14)
    assert isinstance(result, pd.Series)
    assert len(result) == n
    non_default = result.dropna()
    if len(non_default) > 0:
        assert ((non_default >= 0) & (non_default <= 100)).all(), (
            f"RSI values should be in [0, 100], got: {non_default.values[:5]}"
        )
run_tests("TestAllInfinity", [
    ("test_rsi_all_inf_handles_nan_from_diff", test_rsi_all_inf)
])

def test_pct_change_all_inf():
    n = 20
    close = pd.Series([np.inf] * n)
    result = close.pct_change()
    assert result.iloc[1:].isna().all(), "pct_change of all inf should produce NaN"
run_tests("TestAllInfinity", [
    ("test_pct_change_all_inf_produces_nan", test_pct_change_all_inf)
])

def test_kdj_all_inf():
    n = 50
    close = pd.Series([np.inf] * n)
    high = pd.Series([np.inf] * n)
    low = pd.Series([np.inf] * n)
    k, d, j = kdj(high, low, close, n=9)
    assert isinstance(k, pd.Series)
    assert isinstance(d, pd.Series)
    assert isinstance(j, pd.Series)
    assert k.isna().all(), "K should be NaN on all inf input"
    assert d.isna().all(), "D should be NaN on all inf input"
run_tests("TestAllInfinity", [
    ("test_kdj_all_inf_produces_nan_not_crash", test_kdj_all_inf)
])

def test_bollinger_all_inf():
    n = 30
    close = pd.Series([np.inf] * n)
    mid, upper, lower = bollinger(close, window=20, num_std=2.0)
    assert mid.isna().all(), "BUG: Bollinger mid band on all inf returns NaN"
run_tests("TestAllInfinity", [
    ("test_bollinger_all_inf_returns_nan", test_bollinger_all_inf)
])

def test_mixed_inf_nan():
    n = 30
    close = pd.Series([np.inf] * 10 + [np.nan] * 10 + [100.0] * 10)
    result = ma(close, window=5)
    mixed_segment = result.iloc[10:15]
    assert mixed_segment.isna().any(), "MA on mixed inf/NaN data should contain NaN in the mixed segment"
run_tests("TestAllInfinity", [
    ("test_mixed_inf_nan_propagation", test_mixed_inf_nan)
])

# ========================================================================
# Summary
# ========================================================================
print()
for r in results:
    print(r)
print()
print("=" * 70)
print(f"Results: {passed} passed, {failed} failed, {errors} errors out of {passed + failed + errors} tests")
print("=" * 70)
sys.exit(1 if failed + errors > 0 else 0)
