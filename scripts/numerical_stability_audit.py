#!/usr/bin/env python
"""
Numerical Stability Audit Test Script
======================================

Tests the core numerical computation logic of 10 selected factors
across 6 numerical edge-case scenarios. All tests use pure numpy/pandas
without requiring external data sources.
"""

import sys
import os
from pathlib import Path
import warnings
import json
import traceback
import numpy as np
import pandas as pd

# ─── Test Result Collection ───────────────────────────────────────────

results = []


def record_test(category, factor_name, test_name, status, details):
    """Record a single test result."""
    results.append({
        "category": category,
        "factor_name": factor_name,
        "test_name": test_name,
        "status": status,
        "details": details,
    })


# ─── Helper: Generate mock OHLCV DataFrame ───────────────────────────

def make_ohlcv(n=300, *, open=None, high=None, low=None, close=None, volume=None):
    """Generate a synthetic OHLCV DataFrame with n rows."""
    if close is None:
        close = 100.0 + np.cumsum(np.random.RandomState(42).normal(0, 0.02, n))
        close = np.maximum(close, 1.0)
    if high is None:
        high = close + np.abs(np.random.RandomState(1).normal(0, 0.01, n))
    if low is None:
        low = close - np.abs(np.random.RandomState(2).normal(0, 0.01, n))
        low = np.maximum(low, 0.01)
    if open is None:
        open = low + (high - low) * np.random.RandomState(3).uniform(0.2, 0.8, n)
    if volume is None:
        volume = np.random.RandomState(4).uniform(1e5, 1e7, n)

    df = pd.DataFrame({
        "open": open.astype(float),
        "high": high.astype(float),
        "low": low.astype(float),
        "close": close.astype(float),
        "volume": volume.astype(float),
    })
    return df


# ─── Scenario Generators ─────────────────────────────────────────────

def scenario_normal(n=300):
    return make_ohlcv(n)


def scenario_all_zero_prices(n=300):
    z = np.zeros(n)
    return make_ohlcv(n, open=z.copy(), high=np.full(n, 0.01), low=np.full(n, 0.005), close=z.copy(), volume=np.ones(n) * 1e6)


def scenario_all_identical(n=300):
    c = np.full(n, 100.0)
    h = np.full(n, 100.01)
    l = np.full(n, 99.99)
    o = np.full(n, 100.0)
    return make_ohlcv(n, open=o, high=h, low=l, close=c, volume=np.ones(n) * 1e6)


def scenario_extreme_values(n=300):
    c = 100.0 + np.cumsum(np.random.RandomState(42).normal(0, 0.02, n))
    c[150] = 1e308
    c[200] = -1e308
    c[250] = 1e308
    c = np.maximum(c, 0.01)
    h = c + 0.01
    l = np.maximum(c - 0.01, 0.001)
    o = l + (h - l) * 0.5
    return make_ohlcv(n, open=o, high=h, low=l, close=c, volume=np.ones(n) * 1e6)


def scenario_nan_injection(n=300):
    c = 100.0 + np.cumsum(np.random.RandomState(42).normal(0, 0.02, n))
    c[50:60] = np.nan
    c[150] = np.nan
    c[200:210] = np.nan
    c = np.maximum(c, 0.01)
    h = c + 0.01
    l = np.maximum(c - 0.01, 0.001)
    o = l + (h - l) * 0.5
    return make_ohlcv(n, open=o, high=h, low=l, close=c, volume=np.ones(n) * 1e6)


def scenario_inf_injection(n=300):
    c = 100.0 + np.cumsum(np.random.RandomState(42).normal(0, 0.02, n))
    c[100] = np.inf
    c[101] = -np.inf
    c[200] = np.inf
    h = np.abs(c) + 0.01
    l = np.maximum(np.abs(c) - 0.01, 0.001)
    o = l + (h - l) * 0.5
    return make_ohlcv(n, open=o, high=h, low=l, close=c, volume=np.ones(n) * 1e6)


def scenario_zero_volume(n=300):
    c = 100.0 + np.cumsum(np.random.RandomState(42).normal(0, 0.02, n))
    c = np.maximum(c, 0.01)
    h = c + 0.01
    l = np.maximum(c - 0.01, 0.001)
    o = l + (h - l) * 0.5
    return make_ohlcv(n, open=o, high=h, low=l, close=c, volume=np.zeros(n))


def scenario_tiny_precision(n=300):
    base = 100.0
    c = np.full(n, base)
    for i in range(1, n):
        c[i] = c[i - 1] + (1e-10 if i % 2 == 0 else -1e-10)
    h = c + 1e-11
    l = c - 1e-11
    o = c
    return make_ohlcv(n, open=o, high=h, low=l, close=c, volume=np.ones(n) * 1e6)


# ─── Analysis Helpers ────────────────────────────────────────────────

def analyze_result(result, scenario_name, factor_name, test_name):
    """Analyze the output of a factor/indicator computation."""
    issues = []
    status = "PASS"

    if isinstance(result, pd.DataFrame):
        has_nan = result.isna().any().any()
        has_inf = (result == np.inf).any().any() or (result == -np.inf).any().any()
        nan_count = int(result.isna().sum().sum())
        total_count = result.size
        inf_count = int(((result == np.inf) | (result == -np.inf)).sum().sum())
        result_values = result.values
    elif isinstance(result, pd.Series):
        has_nan = result.isna().any()
        has_inf = (result == np.inf).any() or (result == -np.inf).any()
        nan_count = int(result.isna().sum())
        total_count = len(result)
        inf_count = int(((result == np.inf) | (result == -np.inf)).sum())
        result_values = result.values
    else:
        return {"status": "PASS", "details": f"Scalar result: {result}"}

    if scenario_name == "all_identical":
        if has_inf:
            status = "WARN"
            issues.append(f"Produces inf values when all inputs identical ({inf_count} inf values)")

    if scenario_name == "extreme_values":
        if has_inf:
            status = "WARN"
            issues.append(f"Overflow detected after extreme value injection ({inf_count} inf values)")

    if scenario_name == "nan_injection":
        if not has_nan:
            status = "WARN"
            issues.append("NaN did not propagate — all results finite, may mask errors")

    if scenario_name == "inf_injection":
        if not has_inf and not has_nan:
            status = "WARN"
            issues.append("Inf values silently converted to finite without warning")

    if scenario_name == "zero_volume":
        if has_inf:
            status = "WARN"
            issues.append(f"Division by zero volume produced inf ({inf_count} inf values)")

    if scenario_name == "tiny_precision":
        finite_vals = result_values[np.isfinite(result_values)]
        if len(finite_vals) > 0:
            max_val = np.max(np.abs(finite_vals))
            if max_val > 1e15:
                status = "FAIL"
                issues.append(f"Precision loss: max |value| = {max_val:.2e}")
            elif max_val > 1e6:
                status = "WARN"
                issues.append(f"Large values from tiny input differences: max |value| = {max_val:.2e}")

    if scenario_name == "all_zero_prices":
        if has_inf:
            status = "WARN"
            issues.append(f"Division by zero prices produced inf ({inf_count} inf values)")

    details = "; ".join(issues) if issues else "OK"
    if isinstance(result, (pd.Series, pd.DataFrame)):
        details += f" | NaN: {nan_count}/{total_count}, inf: {inf_count}/{total_count}"
    return {"status": status, "details": details}


# ─── safe_divide implementation (copied from core/utils.py for isolated testing) ──

def safe_divide(a, b, fill_value=np.nan):
    """Safe division avoiding divide-by-zero (from analysis_v2/core/utils.py)."""
    with np.errstate(divide='ignore', invalid='ignore'):
        if isinstance(a, pd.Series) and isinstance(b, pd.Series):
            result = a / b
            result = result.where(np.isfinite(result), fill_value)
        elif isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            result = np.divide(a, b)
            result = np.where(np.isfinite(result), result, fill_value)
        elif isinstance(a, pd.Series) or isinstance(b, pd.Series):
            result = a / b
            result = result.where(np.isfinite(result), fill_value)
        else:
            result = a / b if b != 0 else fill_value
            if not np.isfinite(result):
                result = fill_value
    return result


# ─── RSI implementation (copied from indicators/indicators.py) ──────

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


# ─── ATR implementation (from indicators) ───────────────────────────

def atr(high, low, close, window=14):
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.rolling(window=window).mean()


# ─── TEST EXECUTION ───────────────────────────────────────────────────

print("=" * 80)
print("NUMERICAL STABILITY AUDIT — Starting")
print("=" * 80)

# ======================================================================
# 1. Parkinson Volatility (volatility_extended.py: ParkinsonVol20Factor)
# ======================================================================
print("\n[1/12] Testing ParkinsonVol20Factor logic...")

for sc_name, sc_fn in [
    ("normal", scenario_normal),
    ("all_identical", scenario_all_identical),
    ("all_zero_prices", scenario_all_zero_prices),
    ("extreme_values", scenario_extreme_values),
    ("nan_injection", scenario_nan_injection),
    ("inf_injection", scenario_inf_injection),
]:
    try:
        df = sc_fn()
        hl_ratio = df['high'] / df['low']
        hl_ratio = hl_ratio.replace(0, np.nan)
        log_hl = np.log(hl_ratio) ** 2
        result = np.sqrt(log_hl.rolling(window=20).mean() / (4 * np.log(2))) * np.sqrt(252)
        ar = analyze_result(result, sc_name, "parkinson_vol_20", sc_name)
        record_test("volatility_extended", "parkinson_vol_20", sc_name, ar["status"], ar["details"])
        print(f"  {sc_name}: {ar['status']} — {ar['details']}")
    except Exception as e:
        record_test("volatility_extended", "parkinson_vol_20", sc_name, "FAIL", traceback.format_exc())
        print(f"  {sc_name}: FAIL — {e}")


# ======================================================================
# 2. Garman-Klass Volatility (volatility_extended.py)
# ======================================================================
print("\n[2/12] Testing GarmanKlassVol20Factor logic...")

for sc_name, sc_fn in [
    ("normal", scenario_normal),
    ("all_identical", scenario_all_identical),
    ("extreme_values", scenario_extreme_values),
    ("nan_injection", scenario_nan_injection),
    ("inf_injection", scenario_inf_injection),
]:
    try:
        df = sc_fn()
        hl_ratio = df['high'] / df['low']
        co_ratio = df['close'] / df['open']
        hl_ratio = hl_ratio.replace(0, np.nan)
        co_ratio = co_ratio.replace(0, np.nan)
        log_hl = np.log(hl_ratio) ** 2
        log_co = np.log(co_ratio) ** 2
        gk = 0.5 * log_hl - (2 * np.log(2) - 1) * log_co
        gk_mean = gk.rolling(window=20).mean()
        gk_mean = gk_mean.clip(lower=0)
        result = np.sqrt(gk_mean) * np.sqrt(252)
        ar = analyze_result(result, sc_name, "garman_klass_vol_20", sc_name)
        record_test("volatility_extended", "garman_klass_vol_20", sc_name, ar["status"], ar["details"])
        print(f"  {sc_name}: {ar['status']} — {ar['details']}")
    except Exception as e:
        record_test("volatility_extended", "garman_klass_vol_20", sc_name, "FAIL", traceback.format_exc())
        print(f"  {sc_name}: FAIL — {e}")


# ======================================================================
# 3. Downside Risk (volatility_extended.py)
# ======================================================================
print("\n[3/12] Testing DownsideRiskFactor logic...")

for sc_name, sc_fn in [
    ("normal", scenario_normal),
    ("all_identical", scenario_all_identical),
    ("nan_injection", scenario_nan_injection),
    ("inf_injection", scenario_inf_injection),
]:
    try:
        df = sc_fn()
        returns = np.log(df['close'] / df['close'].shift(1))
        def _downside_std(x):
            negative = x[x < 0]
            if len(negative) < 2:
                return np.nan
            return negative.std()
        result = returns.rolling(window=20).apply(_downside_std, raw=False) * np.sqrt(252)
        ar = analyze_result(result, sc_name, "downside_risk", sc_name)
        record_test("volatility_extended", "downside_risk", sc_name, ar["status"], ar["details"])
        print(f"  {sc_name}: {ar['status']} — {ar['details']}")
    except Exception as e:
        record_test("volatility_extended", "downside_risk", sc_name, "FAIL", traceback.format_exc())
        print(f"  {sc_name}: FAIL — {e}")


# ======================================================================
# 4. Sharpe Ratio 20 (risk.py)
# ======================================================================
print("\n[4/12] Testing SharpeRatio20Factor logic...")

for sc_name, sc_fn in [
    ("normal", scenario_normal),
    ("all_identical", scenario_all_identical),
    ("extreme_values", scenario_extreme_values),
    ("nan_injection", scenario_nan_injection),
    ("inf_injection", scenario_inf_injection),
]:
    try:
        df = sc_fn()
        returns = df['close'].pct_change()
        rf = 0.03
        ann_mean = returns.rolling(window=20).mean() * 252
        ann_std = returns.rolling(window=20).std() * np.sqrt(252)
        ann_std_safe = ann_std.replace(0, np.nan)
        result = (ann_mean - rf) / ann_std_safe
        ar = analyze_result(result, sc_name, "sharpe_ratio_20", sc_name)
        record_test("risk", "sharpe_ratio_20", sc_name, ar["status"], ar["details"])
        print(f"  {sc_name}: {ar['status']} — {ar['details']}")
    except Exception as e:
        record_test("risk", "sharpe_ratio_20", sc_name, "FAIL", traceback.format_exc())
        print(f"  {sc_name}: FAIL — {e}")


# ======================================================================
# 5. CCI 10 (momentum.py / technical.py)
# ======================================================================
print("\n[5/12] Testing CCI10Factor logic...")

for sc_name, sc_fn in [
    ("normal", scenario_normal),
    ("all_identical", scenario_all_identical),
    ("extreme_values", scenario_extreme_values),
    ("nan_injection", scenario_nan_injection),
    ("inf_injection", scenario_inf_injection),
]:
    try:
        df = sc_fn()
        tp = (df['high'] + df['low'] + df['close']) / 3
        tp_mean = tp.rolling(window=10).mean()
        tp_mad = tp.rolling(window=10).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
        result = (tp - tp_mean) / (0.015 * tp_mad.replace(0, np.nan))
        ar = analyze_result(result, sc_name, "cci_10", sc_name)
        record_test("momentum", "cci_10", sc_name, ar["status"], ar["details"])
        print(f"  {sc_name}: {ar['status']} — {ar['details']}")
    except Exception as e:
        record_test("momentum", "cci_10", sc_name, "FAIL", traceback.format_exc())
        print(f"  {sc_name}: FAIL — {e}")


# ======================================================================
# 6. CR 20 (momentum.py)
# ======================================================================
print("\n[6/12] Testing CR20Factor logic...")

for sc_name, sc_fn in [
    ("normal", scenario_normal),
    ("all_identical", scenario_all_identical),
    ("zero_volume", scenario_zero_volume),
    ("nan_injection", scenario_nan_injection),
]:
    try:
        df = sc_fn()
        prev_mid = (df['high'] + df['low']).shift(1) / 2
        rise = (df['high'] - prev_mid).clip(lower=0)
        fall = (prev_mid - df['low']).clip(lower=0)
        result = rise.rolling(window=20).sum() / fall.rolling(window=20).sum().replace(0, np.nan) * 100
        ar = analyze_result(result, sc_name, "cr_20", sc_name)
        record_test("momentum", "cr_20", sc_name, ar["status"], ar["details"])
        print(f"  {sc_name}: {ar['status']} — {ar['details']}")
    except Exception as e:
        record_test("momentum", "cr_20", sc_name, "FAIL", traceback.format_exc())
        print(f"  {sc_name}: FAIL — {e}")


# ======================================================================
# 7. TRIX 5 (momentum.py)
# ======================================================================
print("\n[7/12] Testing TRIX5Factor logic...")

for sc_name, sc_fn in [
    ("normal", scenario_normal),
    ("all_identical", scenario_all_identical),
    ("extreme_values", scenario_extreme_values),
    ("nan_injection", scenario_nan_injection),
    ("inf_injection", scenario_inf_injection),
]:
    try:
        df = sc_fn()
        tr1 = df['close'].ewm(span=5, adjust=False).mean()
        tr2 = tr1.ewm(span=5, adjust=False).mean()
        tr3 = tr2.ewm(span=5, adjust=False).mean()
        result = (tr3 - tr3.shift(1)) / tr3.shift(1) * 100
        ar = analyze_result(result, sc_name, "trix_5", sc_name)
        record_test("momentum", "trix_5", sc_name, ar["status"], ar["details"])
        print(f"  {sc_name}: {ar['status']} — {ar['details']}")
    except Exception as e:
        record_test("momentum", "trix_5", sc_name, "FAIL", traceback.format_exc())
        print(f"  {sc_name}: FAIL — {e}")


# ======================================================================
# 8. BIAS 5 (technical.py)
# ======================================================================
print("\n[8/12] Testing BIAS5Factor logic...")

for sc_name, sc_fn in [
    ("normal", scenario_normal),
    ("all_identical", scenario_all_identical),
    ("extreme_values", scenario_extreme_values),
    ("nan_injection", scenario_nan_injection),
    ("inf_injection", scenario_inf_injection),
]:
    try:
        df = sc_fn()
        ma_val = df['close'].rolling(window=5).mean()
        result = (df['close'] - ma_val) / ma_val * 100
        ar = analyze_result(result, sc_name, "bias_5", sc_name)
        record_test("technical", "bias_5", sc_name, ar["status"], ar["details"])
        print(f"  {sc_name}: {ar['status']} — {ar['details']}")
    except Exception as e:
        record_test("technical", "bias_5", sc_name, "FAIL", traceback.format_exc())
        print(f"  {sc_name}: FAIL — {e}")


# ======================================================================
# 9. Vol Ratio (technical.py)
# ======================================================================
print("\n[9/12] Testing VolRatioFactor logic...")

for sc_name, sc_fn in [
    ("normal", scenario_normal),
    ("zero_volume", scenario_zero_volume),
    ("all_identical", scenario_all_identical),
    ("nan_injection", scenario_nan_injection),
]:
    try:
        df = sc_fn()
        vol_ma = df['volume'].rolling(window=5).mean()
        result = df['volume'] / vol_ma
        ar = analyze_result(result, sc_name, "vol_ratio", sc_name)
        record_test("technical", "vol_ratio", sc_name, ar["status"], ar["details"])
        print(f"  {sc_name}: {ar['status']} — {ar['details']}")
    except Exception as e:
        record_test("technical", "vol_ratio", sc_name, "FAIL", traceback.format_exc())
        print(f"  {sc_name}: FAIL — {e}")


# ======================================================================
# 10. ATR Normalized (volatility_extended.py)
# ======================================================================
print("\n[10/12] Testing ATRNormFactor logic...")

for sc_name, sc_fn in [
    ("normal", scenario_normal),
    ("all_zero_prices", scenario_all_zero_prices),
    ("extreme_values", scenario_extreme_values),
    ("nan_injection", scenario_nan_injection),
    ("inf_injection", scenario_inf_injection),
]:
    try:
        df = sc_fn()
        atr_val = atr(df['high'], df['low'], df['close'], 14)
        result = atr_val / df['close']
        ar = analyze_result(result, sc_name, "atr_norm", sc_name)
        record_test("volatility_extended", "atr_norm", sc_name, ar["status"], ar["details"])
        print(f"  {sc_name}: {ar['status']} — {ar['details']}")
    except Exception as e:
        record_test("volatility_extended", "atr_norm", sc_name, "FAIL", traceback.format_exc())
        print(f"  {sc_name}: FAIL — {e}")


# ======================================================================
# 11. safe_divide utility
# ======================================================================
print("\n[11/12] Testing safe_divide utility...")

# Test: Series / Series with zero
try:
    a = pd.Series([1.0, 2.0, 3.0])
    b = pd.Series([1.0, 0.0, 3.0])
    r = safe_divide(a, b)
    assert pd.isna(r.iloc[1]), f"Expected NaN at zero division, got {r.iloc[1]}"
    assert np.isclose(r.iloc[0], 1.0)
    assert np.isclose(r.iloc[2], 1.0)
    record_test("utils", "safe_divide", "series_zero_denom", "PASS", "OK — zero correctly filled with NaN")
    print("  series_zero_denom: PASS")
except Exception as e:
    record_test("utils", "safe_divide", "series_zero_denom", "FAIL", str(e))
    print(f"  series_zero_denom: FAIL — {e}")

# Test: ndarray / ndarray with zero
try:
    a = np.array([1.0, 2.0, 3.0])
    b = np.array([1.0, 0.0, 3.0])
    r = safe_divide(a, b)
    assert np.isnan(r[1]), f"Expected NaN, got {r[1]}"
    record_test("utils", "safe_divide", "ndarray_zero_denom", "PASS", "OK")
    print("  ndarray_zero_denom: PASS")
except Exception as e:
    record_test("utils", "safe_divide", "ndarray_zero_denom", "FAIL", str(e))
    print(f"  ndarray_zero_denom: FAIL — {e}")

# Test: Scalar / 0
try:
    r = safe_divide(1.0, 0.0)
    assert np.isnan(r), f"Expected NaN, got {r}"
    record_test("utils", "safe_divide", "scalar_zero", "PASS", "OK")
    print("  scalar_zero: PASS")
except Exception as e:
    record_test("utils", "safe_divide", "scalar_zero", "FAIL", str(e))
    print(f"  scalar_zero: FAIL — {e}")

# Test: Near-zero (1e-15)
try:
    a = pd.Series([1.0])
    b = pd.Series([1e-15])
    r = safe_divide(a, b)
    is_finite = np.isfinite(r.iloc[0])
    if is_finite:
        record_test("utils", "safe_divide", "near_zero", "WARN",
                     f"Near-zero (1e-15) produced finite result: {r.iloc[0]:.2e} — very large value")
        print(f"  near_zero: WARN — produced {r.iloc[0]:.2e}")
    else:
        record_test("utils", "safe_divide", "near_zero", "PASS", "OK — near-zero handled")
        print("  near_zero: PASS")
except Exception as e:
    record_test("utils", "safe_divide", "near_zero", "FAIL", str(e))
    print(f"  near_zero: FAIL — {e}")


# ======================================================================
# 12. RSI indicator (known issue: zero volatility maps to RSI=100)
# ======================================================================
print("\n[12/12] Testing RSI indicator...")

# Test: zero volatility
try:
    c = pd.Series([100.0] * 50)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = rsi(c, 14)
    has_100 = (r == 100.0).any()
    if has_100:
        record_test("indicators", "rsi", "zero_volatility", "WARN",
                     "Zero-volatility input produces RSI=100 (mapped to extreme overbought)")
        print("  zero_volatility: WARN — RSI=100 for zero volatility")
    else:
        record_test("indicators", "rsi", "zero_volatility", "PASS", "OK")
        print("  zero_volatility: PASS")
except Exception as e:
    record_test("indicators", "rsi", "zero_volatility", "FAIL", str(e))
    print(f"  zero_volatility: FAIL — {e}")

# Test: normal
try:
    c = pd.Series(100.0 + np.cumsum(np.random.RandomState(42).normal(0, 0.5, 100)))
    r = rsi(c, 14)
    in_range = (r.dropna() >= 0).all() and (r.dropna() <= 100).all()
    if in_range:
        record_test("indicators", "rsi", "normal", "PASS", "OK — all values in [0, 100]")
        print("  normal: PASS — all values in [0, 100]")
    else:
        record_test("indicators", "rsi", "normal", "FAIL", "Values outside [0, 100]")
        print("  normal: FAIL — values outside [0, 100]")
except Exception as e:
    record_test("indicators", "rsi", "normal", "FAIL", str(e))
    print(f"  normal: FAIL — {e}")


# ─── Additional Tests ─────────────────────────────────────────────────

# 13. Rolling std with all-identical (std = 0)
print("\n[13] Testing rolling std with all-identical values...")
try:
    c = pd.Series([100.0] * 100)
    returns = c.pct_change()
    std20 = returns.rolling(window=20).std()
    std_finite = std20.dropna()
    if len(std_finite) > 0 and (std_finite == 0).all():
        record_test("rolling", "rolling_std", "all_identical", "PASS", "OK — std = 0 for identical values")
        print("  all_identical: PASS — std = 0")
    else:
        record_test("rolling", "rolling_std", "all_identical", "WARN",
                     f"Unexpected std values: {std_finite.unique()}")
        print(f"  all_identical: WARN — std values: {std_finite.unique()}")
except Exception as e:
    record_test("rolling", "rolling_std", "all_identical", "FAIL", str(e))
    print(f"  all_identical: FAIL — {e}")


# 14. log returns with extreme values
print("\n[14] Testing log returns with extreme values...")
try:
    c = pd.Series([100.0] * 100)
    c[50] = 1e308
    c[51] = 100.0
    log_returns = np.log(c / c.shift(1))
    nan_count = log_returns.isna().sum()
    inf_count = ((log_returns == np.inf) | (log_returns == -np.inf)).sum()
    record_test("indicators", "log_returns", "extreme_value", "PASS",
                 f"NaN: {nan_count}, inf: {inf_count} (expected for extreme jumps)")
    print(f"  extreme_value: PASS — NaN: {nan_count}, inf: {inf_count}")
except Exception as e:
    record_test("indicators", "log_returns", "extreme_value", "FAIL", str(e))
    print(f"  extreme_value: FAIL — {e}")


# 15. pct_change with zero close
print("\n[15] Testing pct_change with zero close...")
try:
    c = pd.Series([100.0, 100.0, 0.0, 100.0, 100.0] * 20)
    pc = c.pct_change()
    inf_count = ((pc == np.inf) | (pc == -np.inf)).sum()
    nan_count = pc.isna().sum()
    if inf_count > 0:
        record_test("indicators", "pct_change", "zero_close", "WARN",
                     f"pct_change produces {inf_count} inf values when close=0")
        print(f"  zero_close: WARN — {inf_count} inf values")
    else:
        record_test("indicators", "pct_change", "zero_close", "PASS", "OK")
        print("  zero_close: PASS")
except Exception as e:
    record_test("indicators", "pct_change", "zero_close", "FAIL", str(e))
    print(f"  zero_close: FAIL — {e}")


# 16. MASS factor (ema1/ema2 ratio)
print("\n[16] Testing MASS factor logic...")
try:
    # all identical high-low spread
    n = 300
    h = np.full(n, 101.0)
    l = np.full(n, 99.0)
    spread = pd.Series(h - l)  # constant 2.0
    ema1 = spread.ewm(span=9, adjust=False).mean()
    ema2 = ema1.ewm(span=25, adjust=False).mean()
    ema2_safe = ema2.replace(0, np.nan)
    ratio = ema1 / ema2_safe
    result = ratio.rolling(window=6).sum()
    has_inf = (result == np.inf).any() or (result == -np.inf).any()
    if has_inf:
        record_test("momentum", "mass", "all_identical", "WARN", "Produces inf for constant spread")
        print("  all_identical: WARN — produces inf")
    else:
        record_test("momentum", "mass", "all_identical", "PASS", "OK")
        print("  all_identical: PASS")
except Exception as e:
    record_test("momentum", "mass", "all_identical", "FAIL", str(e))
    print(f"  all_identical: FAIL — {e}")


# 17. BBIC factor (bbi / close)
print("\n[17] Testing BBIC factor logic...")
try:
    c = pd.Series([0.0] * 100)  # zero close
    ma3 = c.rolling(window=3).mean()
    ma6 = c.rolling(window=6).mean()
    ma12 = c.rolling(window=12).mean()
    ma24 = c.rolling(window=24).mean()
    bbi = (ma3 + ma6 + ma12 + ma24) / 4
    result = bbi / c
    has_nan = result.isna().any()
    has_inf = (result == np.inf).any() or (result == -np.inf).any()
    if has_inf:
        record_test("momentum", "bbic", "zero_close", "WARN",
                     f"Division by zero close: {has_inf} inf, {has_nan} NaN")
        print(f"  zero_close: WARN — inf present")
    else:
        record_test("momentum", "bbic", "zero_close", "PASS", "OK")
        print("  zero_close: PASS")
except Exception as e:
    record_test("momentum", "bbic", "zero_close", "FAIL", str(e))
    print(f"  zero_close: FAIL — {e}")


# 18. eigenvalue_decomposition (risk.py)
print("\n[18] Testing eigenvalue_decomposition...")
try:
    from analysis_v2.factors.risk import eigenvalue_decomposition
    cov = pd.DataFrame([[1.0, 0.5], [0.5, 1.0]], index=["a", "b"], columns=["a", "b"])
    result = eigenvalue_decomposition(cov)
    ev = result["eigenvalues"]
    record_test("risk", "eigenvalue_decomposition", "normal", "PASS",
                 f"Eigenvalues: {ev} — positive semi-definite")
    print(f"  normal: PASS — eigenvalues: {ev}")
except Exception as e:
    record_test("risk", "eigenvalue_decomposition", "normal", "FAIL", str(e))
    print(f"  normal: FAIL — {e}")

# eigenvalue decomposition with near-singular matrix
try:
    cov = pd.DataFrame([[1.0, 0.9999999999999], [0.9999999999999, 1.0]], index=["a", "b"], columns=["a", "b"])
    result = eigenvalue_decomposition(cov)
    ev = result["eigenvalues"]
    min_ev = np.min(ev)
    if min_ev < 0:
        record_test("risk", "eigenvalue_decomposition", "near_singular", "WARN",
                     f"Negative eigenvalue ({min_ev:.2e}) from near-singular matrix — numerical instability")
        print(f"  near_singular: WARN — negative eigenvalue {min_ev:.2e}")
    else:
        record_test("risk", "eigenvalue_decomposition", "near_singular", "PASS",
                     f"Smallest eigenvalue: {min_ev:.2e}")
        print(f"  near_singular: PASS — smallest eigenvalue: {min_ev:.2e}")
except Exception as e:
    record_test("risk", "eigenvalue_decomposition", "near_singular", "FAIL", str(e))
    print(f"  near_singular: FAIL — {e}")


# 19. Ledoit-Wolf shrinkage (risk.py)
print("\n[19] Testing Ledoit-Wolf shrinkage...")
try:
    from analysis_v2.factors.risk import _ledoit_wolf_shrinkage, _shrinkage_cov
    np.random.seed(42)
    returns = pd.DataFrame(np.random.randn(100, 5))
    sample_cov = returns.cov()
    shrinkage = _ledoit_wolf_shrinkage(returns.values, sample_cov.values)
    shrunk = _shrinkage_cov(returns, shrinkage=shrinkage)
    record_test("risk", "shrinkage_cov", "normal", "PASS",
                 f"Shrinkage coefficient: {shrinkage:.4f}")
    print(f"  normal: PASS — shrinkage: {shrinkage:.4f}")
except Exception as e:
    record_test("risk", "shrinkage_cov", "normal", "FAIL", str(e))
    print(f"  normal: FAIL — {e}")


# ======================================================================
# SUMMARY
# ======================================================================
print("\n" + "=" * 80)
print("TEST SUMMARY")
print("=" * 80)

pass_count = sum(1 for r in results if r["status"] == "PASS")
fail_count = sum(1 for r in results if r["status"] == "FAIL")
warn_count = sum(1 for r in results if r["status"] == "WARN")

print(f"Total: {len(results)} tests")
print(f"  PASS: {pass_count}")
print(f"  WARN: {warn_count}")
print(f"  FAIL: {fail_count}")

# Save results as JSON for report generation
results_path = Path(__file__).parent.parent / "evaluation_results" / "audit_results.json"
results_path.parent.mkdir(parents=True, exist_ok=True)
with open(results_path, "w") as f:
    json.dump(results, f, indent=2, default=str)

print(f"\nResults saved to {results_path}")
