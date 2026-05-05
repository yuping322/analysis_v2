"""
Numerical Stability and Precision Audit - Fixed Version
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


import sys
import os
import importlib.util

spec = importlib.util.spec_from_file_location('indicators', '/sessions/gallant-practical-planck/mnt/analysis_v2/analysis_v2/indicators/indicators.py')
indicators = importlib.util.module_from_spec(spec)
spec.loader.exec_module(indicators)

rsi = indicators.rsi
macd = indicators.macd
atr = indicators.atr
volatility = indicators.volatility
ma = indicators.ma
ema = indicators.ema

import numpy as np
import pandas as pd


def create_test_series(name, values):
    return pd.Series(values, name=name)


def safe_divide(a, b, fill_value=np.nan):
    with np.errstate(divide='ignore', invalid='ignore'):
        if isinstance(a, pd.Series) and isinstance(b, pd.Series):
            result = a / b
            result = result.where(np.isfinite(result), fill_value)
        elif isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            result = np.divide(a, b)
            result = np.where(np.isfinite(result), result, fill_value)
        else:
            result = a / b
            if not np.isfinite(result):
                result = fill_value
    return result


def compute_parkinson_vol(high, low, window=20):
    hl_ratio = safe_divide(high, low)
    log_hl = np.log(hl_ratio) ** 2
    result = np.sqrt(log_hl.rolling(window=window).mean() / (4 * np.log(2))) * np.sqrt(252)
    return result


def compute_garman_klass_vol(high, low, close, open_val, window=20):
    hl_ratio = safe_divide(high, low)
    co_ratio = safe_divide(close, open_val)
    log_hl = np.log(hl_ratio) ** 2
    log_co = np.log(co_ratio) ** 2
    gk = 0.5 * log_hl - (2 * np.log(2) - 1) * log_co
    gk_mean = gk.rolling(window=window).mean()
    gk_mean = gk_mean.clip(lower=0)
    result = np.sqrt(gk_mean) * np.sqrt(252)
    return result


def compute_downside_risk(close, window=20):
    close_series = close if isinstance(close, pd.Series) else pd.Series(close)
    returns = safe_divide(close_series, close_series.shift(1))
    returns = returns.replace(0, np.nan)
    returns = np.log(returns)
    def _downside_std(x):
        negative = x[x < 0]
        if len(negative) < 2:
            return 0.0
        return negative.std()
    result = returns.rolling(window=window).apply(_downside_std, raw=False) * np.sqrt(252)
    return result


def compute_var(close, window=20):
    close_series = close if isinstance(close, pd.Series) else pd.Series(close)
    returns = safe_divide(close_series, close_series.shift(1))
    returns = returns.replace(0, np.nan)
    returns = np.log(returns)
    result = returns.rolling(window=window).quantile(0.05)
    return result


def test_single(name, actual, expected_behavior):
    """Test a single result"""
    result = {
        'name': name,
        'passed': False,
        'error': None,
        'result_sample': None,
        'has_nan_in_tail': False,
        'has_inf_in_tail': False,
        'nan_count': 0,
        'inf_count': 0,
        'total_count': 0
    }
    
    try:
        if isinstance(actual, tuple):
            actual = actual[0]
        
        result['total_count'] = len(actual)
        result['nan_count'] = pd.isna(actual).sum()
        result['inf_count'] = np.isinf(actual).sum()
        
        valid_tail = actual.dropna().iloc[-5:] if len(actual.dropna()) >= 5 else actual.dropna()
        result['has_nan_in_tail'] = pd.isna(valid_tail).any()
        result['has_inf_in_tail'] = np.isinf(valid_tail).any()
        
        result['result_sample'] = valid_tail.tolist()
        
        if expected_behavior == 'should_be_nan':
            result['passed'] = pd.isna(actual).all()
        elif expected_behavior == 'should_be_finite':
            result['passed'] = not result['has_nan_in_tail'] and not result['has_inf_in_tail']
        elif expected_behavior == 'should_not_crash':
            result['passed'] = actual is not None
        elif expected_behavior == 'should_propagate_nan':
            result['passed'] = result['nan_count'] > 0
        
    except Exception as e:
        result['error'] = str(e)
        result['passed'] = expected_behavior == 'should_crash'
    
    return result


print("=" * 80)
print("NUMERICAL STABILITY AND PRECISION AUDIT")
print("=" * 80)

all_results = []

# RSI Tests
print("\n[1/7] Testing RSI...")
n = 50

# RSI: Normal
normal = create_test_series('close', np.linspace(100, 110, n))
all_results.append(test_single('RSI_normal', rsi(normal, window=14), 'should_be_finite'))

# RSI: All zeros
zeros = create_test_series('close', np.zeros(n))
all_results.append(test_single('RSI_all_zeros', rsi(zeros, window=14), 'should_not_crash'))

# RSI: Constant (all same values)
constant = create_test_series('close', np.ones(n) * 100.0)
all_results.append(test_single('RSI_constant', rsi(constant, window=14), 'should_not_crash'))

# RSI: Near zero
near_zero = create_test_series('close', np.ones(n) * 1e-15)
all_results.append(test_single('RSI_near_zero', rsi(near_zero, window=14), 'should_not_crash'))

# RSI: NaN input
nan_input = create_test_series('close', np.array([np.nan] * 10 + list(range(100, 140))))
all_results.append(test_single('RSI_nan_input', rsi(nan_input, window=14), 'should_propagate_nan'))

# RSI: Inf input
inf_input = create_test_series('close', np.array([np.inf] * 10 + list(range(100, 140))))
all_results.append(test_single('RSI_inf_input', rsi(inf_input, window=14), 'should_propagate_nan'))

# RSI: Large overflow
large = create_test_series('close', np.ones(n) * 1e308)
all_results.append(test_single('RSI_large_overflow', rsi(large, window=14), 'should_not_crash'))

# RSI: Small differences (precision)
small_diff = create_test_series('close', 100.0 + np.arange(n) * 1e-10)
all_results.append(test_single('RSI_small_diff_precision', rsi(small_diff, window=14), 'should_be_finite'))

# Volatility Tests
print("[2/7] Testing Volatility...")

normal = create_test_series('close', np.linspace(100, 110, n))
all_results.append(test_single('Volatility_normal', volatility(normal, window=20), 'should_be_finite'))

zeros = create_test_series('close', np.zeros(n))
all_results.append(test_single('Volatility_all_zeros', volatility(zeros, window=20), 'should_not_crash'))

constant = create_test_series('close', np.ones(n) * 100.0)
all_results.append(test_single('Volatility_constant', volatility(constant, window=20), 'should_be_finite'))

nan_input = create_test_series('close', np.array([np.nan] * 10 + list(range(100, 140))))
all_results.append(test_single('Volatility_nan_input', volatility(nan_input, window=20), 'should_propagate_nan'))

inf_input = create_test_series('close', np.array([np.inf] * 10 + list(range(100, 140))))
all_results.append(test_single('Volatility_inf_input', volatility(inf_input, window=20), 'should_propagate_nan'))

large = create_test_series('close', np.ones(n) * 1e308)
all_results.append(test_single('Volatility_large_overflow', volatility(large, window=20), 'should_not_crash'))

negative = create_test_series('close', np.linspace(100, 50, n))
all_results.append(test_single('Volatility_negative', volatility(negative, window=20), 'should_be_finite'))

# ATR Tests
print("[3/7] Testing ATR...")
n = 50

high = create_test_series('high', np.ones(n) * 101)
low = create_test_series('low', np.ones(n) * 99)
close = create_test_series('close', np.linspace(100, 110, n))
open_val = create_test_series('open', np.linspace(99, 101, n))

all_results.append(test_single('ATR_normal', atr(high, low, close), 'should_be_finite'))

high_flat = create_test_series('high', np.ones(n) * 100)
low_flat = create_test_series('low', np.ones(n) * 100)
close_flat = create_test_series('close', np.ones(n) * 100)
all_results.append(test_single('ATR_flat', atr(high_flat, low_flat, close_flat), 'should_not_crash'))

high_zero = create_test_series('high', np.zeros(n))
low_zero = create_test_series('low', np.zeros(n))
close_zero = create_test_series('close', np.zeros(n))
all_results.append(test_single('ATR_zeros', atr(high_zero, low_zero, close_zero), 'should_not_crash'))

high_nan = create_test_series('high', np.array([np.nan] * 10 + [101] * (n-10)))
low_nan = create_test_series('low', np.array([np.nan] * 10 + [99] * (n-10)))
close_nan = create_test_series('close', np.array([np.nan] * 10 + list(range(100, 100+n-10))))
all_results.append(test_single('ATR_nan_input', atr(high_nan, low_nan, close_nan), 'should_propagate_nan'))

high_inf = create_test_series('high', np.array([np.inf] * 10 + [101] * (n-10)))
low_inf = create_test_series('low', np.array([np.inf] * 10 + [99] * (n-10)))
close_inf = create_test_series('close', np.array([np.inf] * 10 + list(range(100, 100+n-10))))
all_results.append(test_single('ATR_inf_input', atr(high_inf, low_inf, close_inf), 'should_propagate_nan'))

high_large = create_test_series('high', np.ones(n) * 1e308)
low_large = create_test_series('low', np.ones(n) * 1e100)
close_large = create_test_series('close', np.ones(n) * 1e200)
all_results.append(test_single('ATR_large_overflow', atr(high_large, low_large, close_large), 'should_not_crash'))

# Parkinson Volatility Tests
print("[4/7] Testing Parkinson Volatility...")
n = 100

high = create_test_series('high', np.ones(n) * 101)
low = create_test_series('low', np.ones(n) * 99)
close = create_test_series('close', np.linspace(100, 110, n))
open_val = create_test_series('open', np.linspace(99, 101, n))

all_results.append(test_single('Parkinson_normal', compute_parkinson_vol(high, low, window=20), 'should_be_finite'))

high_flat = create_test_series('high', np.ones(n) * 100)
low_flat = create_test_series('low', np.ones(n) * 100)
close_flat = create_test_series('close', np.ones(n) * 100)
all_results.append(test_single('Parkinson_flat', compute_parkinson_vol(high_flat, low_flat, window=20), 'should_be_finite'))

high_zero = create_test_series('high', np.zeros(n))
low_zero = create_test_series('low', np.zeros(n))
close_zero = create_test_series('close', np.zeros(n))
all_results.append(test_single('Parkinson_zeros', compute_parkinson_vol(high_zero, low_zero, window=20), 'should_not_crash'))

high_tiny = create_test_series('high', np.ones(n) * 1e-15)
low_tiny = create_test_series('low', np.ones(n) * 1e-16)
close_tiny = create_test_series('close', np.ones(n) * 1e-15)
all_results.append(test_single('Parkinson_tiny_values', compute_parkinson_vol(high_tiny, low_tiny, window=20), 'should_not_crash'))

high_large = create_test_series('high', np.ones(n) * 1e308)
low_large = create_test_series('low', np.ones(n) * 1e100)
close_large = create_test_series('close', np.ones(n) * 1e200)
all_results.append(test_single('Parkinson_large_overflow', compute_parkinson_vol(high_large, low_large, window=20), 'should_not_crash'))

# Garman-Klass Tests
print("[5/7] Testing Garman-Klass Volatility...")

high = create_test_series('high', np.ones(n) * 101)
low = create_test_series('low', np.ones(n) * 99)
close = create_test_series('close', np.linspace(100, 110, n))
open_val = create_test_series('open', np.linspace(99, 101, n))

all_results.append(test_single('GarmanKlass_normal', compute_garman_klass_vol(high, low, close, open_val, window=20), 'should_be_finite'))

high_flat = create_test_series('high', np.ones(n) * 101)
low_flat = create_test_series('low', np.ones(n) * 99)
close_flat = create_test_series('close', np.ones(n) * 100)
open_flat = create_test_series('open', np.ones(n) * 100)
all_results.append(test_single('GarmanKlass_flat', compute_garman_klass_vol(high_flat, low_flat, close_flat, open_flat, window=20), 'should_be_finite'))

high_zero = create_test_series('high', np.zeros(n))
low_zero = create_test_series('low', np.zeros(n))
close_zero = create_test_series('close', np.zeros(n))
open_zero = create_test_series('open', np.zeros(n))
all_results.append(test_single('GarmanKlass_zeros', compute_garman_klass_vol(high_zero, low_zero, close_zero, open_zero, window=20), 'should_not_crash'))

high_large = create_test_series('high', np.ones(n) * 1e308)
low_large = create_test_series('low', np.ones(n) * 1e100)
close_large = create_test_series('close', np.ones(n) * 1e200)
open_large = create_test_series('open', np.ones(n) * 1e150)
all_results.append(test_single('GarmanKlass_large_overflow', compute_garman_klass_vol(high_large, low_large, close_large, open_large, window=20), 'should_not_crash'))

high_neg = create_test_series('high', np.ones(n) * 101)
low_neg = create_test_series('low', np.ones(n) * 99)
close_neg = create_test_series('close', np.ones(n) * 50)
open_neg = create_test_series('open', np.ones(n) * 150)
all_results.append(test_single('GarmanKlass_neg_ratio', compute_garman_klass_vol(high_neg, low_neg, close_neg, open_neg, window=20), 'should_not_crash'))

# MACD Tests
print("[6/7] Testing MACD...")
n = 100

normal = create_test_series('close', np.linspace(100, 110, n))
all_results.append(test_single('MACD_normal', macd(normal), 'should_be_finite'))

zeros = create_test_series('close', np.zeros(n))
all_results.append(test_single('MACD_zeros', macd(zeros), 'should_not_crash'))

constant = create_test_series('close', np.ones(n) * 100.0)
all_results.append(test_single('MACD_constant', macd(constant), 'should_be_finite'))

nan_input = create_test_series('close', np.array([np.nan] * 10 + list(range(100, 100+n-10))))
all_results.append(test_single('MACD_nan_input', macd(nan_input), 'should_propagate_nan'))

inf_input = create_test_series('close', np.array([np.inf] * 10 + list(range(100, 100+n-10))))
all_results.append(test_single('MACD_inf_input', macd(inf_input), 'should_propagate_nan'))

large = create_test_series('close', np.ones(n) * 1e308)
all_results.append(test_single('MACD_large_overflow', macd(large), 'should_not_crash'))

small_diff = create_test_series('close', 100.0 + np.arange(n) * 1e-10)
all_results.append(test_single('MACD_small_diff_precision', macd(small_diff), 'should_be_finite'))

negative = create_test_series('close', np.linspace(100, -50, n))
all_results.append(test_single('MACD_negative', macd(negative), 'should_not_crash'))

# Downside Risk and VaR Tests
print("[7/7] Testing Downside Risk and VaR...")
n = 50

normal = create_test_series('close', np.linspace(100, 110, n))
all_results.append(test_single('DownsideRisk_normal', compute_downside_risk(normal, window=20), 'should_be_finite'))
all_results.append(test_single('DownsideRisk_constant', compute_downside_risk(np.ones(n) * 100.0, window=20), 'should_be_finite'))
all_results.append(test_single('DownsideRisk_zeros', compute_downside_risk(np.zeros(n), window=20), 'should_not_crash'))
nan_arr = np.array([np.nan] * 10 + list(range(100, 140)))
all_results.append(test_single('DownsideRisk_nan', compute_downside_risk(nan_arr, window=20), 'should_propagate_nan'))

all_results.append(test_single('VaR_normal', compute_var(normal, window=20), 'should_be_finite'))
all_results.append(test_single('VaR_constant', compute_var(np.ones(n) * 100.0, window=20), 'should_be_finite'))
all_results.append(test_single('VaR_zeros', compute_var(np.zeros(n), window=20), 'should_not_crash'))
all_results.append(test_single('VaR_nan', compute_var(nan_arr, window=20), 'should_propagate_nan'))

# Print summary
print("\n" + "=" * 80)
print("TEST SUMMARY")
print("=" * 80)

passed = sum(1 for r in all_results if r['passed'])
failed = sum(1 for r in all_results if not r['passed'])
total = len(all_results)

print(f"\nTotal Tests: {total}")
print(f"Passed: {passed}")
print(f"Failed: {failed}")
print(f"Pass Rate: {100*passed/total:.1f}%")

print("\n" + "-" * 80)
print("FAILED TESTS:")
print("-" * 80)

for r in all_results:
    if not r['passed']:
        print(f"\n  Test: {r['name']}")
        if r['error']:
            print(f"  Error: {r['error']}")
        else:
            print(f"  NaN count: {r['nan_count']}, Inf count: {r['inf_count']}")
            print(f"  Has NaN in tail: {r['has_nan_in_tail']}")
            print(f"  Has Inf in tail: {r['has_inf_in_tail']}")
            print(f"  Result Sample: {r['result_sample']}")

print("\n" + "-" * 80)
print("ALL TESTS:")
print("-" * 80)

for r in all_results:
    status = "PASS" if r['passed'] else "FAIL"
    print(f"  [{status}] {r['name']}")

# Save JSON
import json

def convert_to_serializable(obj):
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj

serializable_results = [{k: convert_to_serializable(v) for k, v in r.items()} for r in all_results]

output = {
    'summary': {
        'total': len(all_results),
        'passed': sum(1 for r in all_results if r['passed']),
        'failed': sum(1 for r in all_results if not r['passed'])
    },
    'tests': serializable_results
}

with open('/sessions/gallant-practical-planck/mnt/analysis_v2/numerical_audit_results.json', 'w') as f:
    json.dump(output, f, indent=2)

print("\n\nResults saved to numerical_audit_results.json")
