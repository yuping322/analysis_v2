"""
Numerical Stability and Precision Audit for Factors

Tests for:
- Division by zero (exact 0, near 0, all zeros)
- Overflow scenarios (1e308, -1e308)
- Precision scenarios (tiny differences)
- NaN propagation
- Infinity values (inf, -inf)
- All same values (std=0)
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


import sys
import os
import importlib.util

# Direct import to avoid going through main package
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
    """Create a pandas Series for testing"""
    return pd.Series(values, name=name)


def test_case(name, series_data, test_func, expected_behavior, **kwargs):
    """Run a single test case and report results"""
    result = {
        'name': name,
        'test_func': test_func.__name__,
        'input_type': kwargs.get('input_type', 'series'),
        'expected_behavior': expected_behavior,
        'passed': False,
        'error': None,
        'result_sample': None,
        'has_nan_in_tail': False,  # NaN in last 5 values
        'has_inf_in_tail': False,
        'nan_count': 0,
        'inf_count': 0,
        'total_count': 0
    }
    
    try:
        if kwargs.get('input_type') == 'ohlcv':
            high = series_data.get('high')
            low = series_data.get('low')
            close = series_data.get('close')
            open_val = series_data.get('open')
            if test_func.__name__ == 'atr':
                actual = test_func(high, low, close, **kwargs.get('params', {}))
            else:
                actual = test_func(high, low, close, **kwargs.get('params', {}))
        else:
            actual = test_func(series_data, **kwargs.get('params', {}))
        
        # Handle tuple returns (like MACD)
        if isinstance(actual, tuple):
            # Just check the first element (dif)
            actual = actual[0]
        
        result['total_count'] = len(actual)
        result['nan_count'] = pd.isna(actual).sum()
        result['inf_count'] = np.isinf(actual).sum()
        
        # Check tail values (last 5 non-NaN)
        valid_tail = actual.dropna().iloc[-5:] if len(actual.dropna()) >= 5 else actual.dropna()
        result['has_nan_in_tail'] = pd.isna(valid_tail).any()
        result['has_inf_in_tail'] = np.isinf(valid_tail).any()
        
        result['result_sample'] = valid_tail.tolist()
        
        # Determine if result is acceptable
        if expected_behavior == 'should_be_nan':
            result['passed'] = pd.isna(actual).all()
        elif expected_behavior == 'should_be_finite':
            # Check that tail values are finite (NaN from rolling windows is expected)
            result['passed'] = not result['has_nan_in_tail'] and not result['has_inf_in_tail']
        elif expected_behavior == 'should_not_crash':
            result['passed'] = actual is not None
        elif expected_behavior == 'should_propagate_nan':
            # Should have NaN somewhere in the result
            result['passed'] = result['nan_count'] > 0
        
    except Exception as e:
        result['error'] = str(e)
        result['passed'] = expected_behavior == 'should_crash'
    
    return result


def safe_divide(a, b, fill_value=np.nan):
    """Safe divide implementation from core/utils"""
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
    """Compute Parkinson volatility"""
    hl_ratio = safe_divide(high, low)
    log_hl = np.log(hl_ratio) ** 2
    result = np.sqrt(log_hl.rolling(window=window).mean() / (4 * np.log(2))) * np.sqrt(252)
    return result


def compute_garman_klass_vol(high, low, close, open_val, window=20):
    """Compute Garman-Klass volatility"""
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
    """Compute Downside Risk"""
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
    """Compute VaR"""
    close_series = close if isinstance(close, pd.Series) else pd.Series(close)
    returns = safe_divide(close_series, close_series.shift(1))
    returns = returns.replace(0, np.nan)
    returns = np.log(returns)
    result = returns.rolling(window=window).quantile(0.05)
    return result


def run_all_tests():
    """Run all numerical tests"""
    print("=" * 80)
    print("NUMERICAL STABILITY AND PRECISION AUDIT")
    print("=" * 80)
    
    all_results = []
    
    # RSI Tests
    print("\n[1/7] Testing RSI...")
    n = 50
    
    normal = create_test_series('close', np.linspace(100, 110, n))
    all_results.append(test_case('RSI_normal', normal, rsi, 'should_be_finite', params={'window': 14}))
    
    zeros = create_test_series('close', np.zeros(n))
    all_results.append(test_case('RSI_all_zeros', zeros, rsi, 'should_not_crash', params={'window': 14}))
    
    constant = create_test_series('close', np.ones(n) * 100.0)
    all_results.append(test_case('RSI_constant', constant, rsi, 'should_not_crash', params={'window': 14}))
    
    near_zero = create_test_series('close', np.ones(n) * 1e-15)
    all_results.append(test_case('RSI_near_zero', near_zero, rsi, 'should_not_crash', params={'window': 14}))
    
    nan_input = create_test_series('close', np.array([np.nan] * 10 + list(range(100, 140))))
    all_results.append(test_case('RSI_nan_input', nan_input, rsi, 'should_propagate_nan', params={'window': 14}))
    
    inf_input = create_test_series('close', np.array([np.inf] * 10 + list(range(100, 140))))
    all_results.append(test_case('RSI_inf_input', inf_input, rsi, 'should_propagate_nan', params={'window': 14}))
    
    large = create_test_series('close', np.ones(n) * 1e308)
    all_results.append(test_case('RSI_large_overflow', large, rsi, 'should_not_crash', params={'window': 14}))
    
    small_diff = create_test_series('close', 100.0 + np.arange(n) * 1e-10)
    all_results.append(test_case('RSI_small_diff_precision', small_diff, rsi, 'should_be_finite', params={'window': 14}))
    
    # Volatility Tests
    print("[2/7] Testing Volatility...")
    
    normal = create_test_series('close', np.linspace(100, 110, n))
    all_results.append(test_case('Volatility_normal', normal, volatility, 'should_be_finite', params={'window': 20}))
    
    zeros = create_test_series('close', np.zeros(n))
    all_results.append(test_case('Volatility_all_zeros', zeros, volatility, 'should_not_crash', params={'window': 20}))
    
    constant = create_test_series('close', np.ones(n) * 100.0)
    all_results.append(test_case('Volatility_constant', constant, volatility, 'should_be_finite', params={'window': 20}))
    
    nan_input = create_test_series('close', np.array([np.nan] * 10 + list(range(100, 140))))
    all_results.append(test_case('Volatility_nan_input', nan_input, volatility, 'should_propagate_nan', params={'window': 20}))
    
    inf_input = create_test_series('close', np.array([np.inf] * 10 + list(range(100, 140))))
    all_results.append(test_case('Volatility_inf_input', inf_input, volatility, 'should_propagate_nan', params={'window': 20}))
    
    large = create_test_series('close', np.ones(n) * 1e308)
    all_results.append(test_case('Volatility_large_overflow', large, volatility, 'should_not_crash', params={'window': 20}))
    
    negative = create_test_series('close', np.linspace(100, 50, n))
    all_results.append(test_case('Volatility_negative', negative, volatility, 'should_be_finite', params={'window': 20}))
    
    # ATR Tests
    print("[3/7] Testing ATR...")
    n = 50
    
    normal_ohlcv = {
        'high': create_test_series('high', np.ones(n) * 101),
        'low': create_test_series('low', np.ones(n) * 99),
        'close': create_test_series('close', np.linspace(100, 110, n)),
        'open': create_test_series('open', np.linspace(99, 101, n))
    }
    all_results.append(test_case('ATR_normal', normal_ohlcv, atr, 'should_be_finite', params={}, input_type='ohlcv'))
    
    flat_ohlcv = {
        'high': create_test_series('high', np.ones(n) * 100),
        'low': create_test_series('low', np.ones(n) * 100),
        'close': create_test_series('close', np.ones(n) * 100),
        'open': create_test_series('open', np.ones(n) * 100)
    }
    all_results.append(test_case('ATR_flat', flat_ohlcv, atr, 'should_not_crash', params={}, input_type='ohlcv'))
    
    zero_ohlcv = {
        'high': create_test_series('high', np.zeros(n)),
        'low': create_test_series('low', np.zeros(n)),
        'close': create_test_series('close', np.zeros(n)),
        'open': create_test_series('open', np.zeros(n))
    }
    all_results.append(test_case('ATR_zeros', zero_ohlcv, atr, 'should_not_crash', params={}, input_type='ohlcv'))
    
    nan_ohlcv = {
        'high': create_test_series('high', np.array([np.nan] * 10 + [101] * (n-10))),
        'low': create_test_series('low', np.array([np.nan] * 10 + [99] * (n-10))),
        'close': create_test_series('close', np.array([np.nan] * 10 + list(range(100, 100+n-10)))),
        'open': create_test_series('open', np.array([np.nan] * 10 + list(range(99, 99+n-10))))
    }
    all_results.append(test_case('ATR_nan_input', nan_ohlcv, atr, 'should_propagate_nan', params={}, input_type='ohlcv'))
    
    inf_ohlcv = {
        'high': create_test_series('high', np.array([np.inf] * 10 + [101] * (n-10))),
        'low': create_test_series('low', np.array([np.inf] * 10 + [99] * (n-10))),
        'close': create_test_series('close', np.array([np.inf] * 10 + list(range(100, 100+n-10)))),
        'open': create_test_series('open', np.array([np.inf] * 10 + list(range(99, 99+n-10))))
    }
    all_results.append(test_case('ATR_inf_input', inf_ohlcv, atr, 'should_propagate_nan', params={}, input_type='ohlcv'))
    
    large_ohlcv = {
        'high': create_test_series('high', np.ones(n) * 1e308),
        'low': create_test_series('low', np.ones(n) * 1e100),
        'close': create_test_series('close', np.ones(n) * 1e200),
        'open': create_test_series('open', np.ones(n) * 1e150)
    }
    all_results.append(test_case('ATR_large_overflow', large_ohlcv, atr, 'should_not_crash', params={}, input_type='ohlcv'))
    
    # Parkinson Volatility Tests
    print("[4/7] Testing Parkinson Volatility...")
    n = 100
    
    normal_ohlcv = {
        'high': create_test_series('high', np.ones(n) * 101),
        'low': create_test_series('low', np.ones(n) * 99),
        'close': create_test_series('close', np.linspace(100, 110, n)),
        'open': create_test_series('open', np.linspace(99, 101, n))
    }
    all_results.append(test_case('Parkinson_normal', normal_ohlcv, compute_parkinson_vol, 'should_be_finite', params={'window': 20}, input_type='ohlcv'))
    
    flat_ohlcv = {
        'high': create_test_series('high', np.ones(n) * 100),
        'low': create_test_series('low', np.ones(n) * 100),
        'close': create_test_series('close', np.ones(n) * 100),
        'open': create_test_series('open', np.ones(n) * 100)
    }
    all_results.append(test_case('Parkinson_flat', flat_ohlcv, compute_parkinson_vol, 'should_be_finite', params={'window': 20}, input_type='ohlcv'))
    
    zero_ohlcv = {
        'high': create_test_series('high', np.zeros(n)),
        'low': create_test_series('low', np.zeros(n)),
        'close': create_test_series('close', np.zeros(n)),
        'open': create_test_series('open', np.zeros(n))
    }
    all_results.append(test_case('Parkinson_zeros', zero_ohlcv, compute_parkinson_vol, 'should_not_crash', params={'window': 20}, input_type='ohlcv'))
    
    tiny_ohlcv = {
        'high': create_test_series('high', np.ones(n) * 1e-15),
        'low': create_test_series('low', np.ones(n) * 1e-16),
        'close': create_test_series('close', np.ones(n) * 1e-15),
        'open': create_test_series('open', np.ones(n) * 1e-15)
    }
    all_results.append(test_case('Parkinson_tiny_values', tiny_ohlcv, compute_parkinson_vol, 'should_not_crash', params={'window': 20}, input_type='ohlcv'))
    
    large_ohlcv = {
        'high': create_test_series('high', np.ones(n) * 1e308),
        'low': create_test_series('low', np.ones(n) * 1e100),
        'close': create_test_series('close', np.ones(n) * 1e200),
        'open': create_test_series('open', np.ones(n) * 1e150)
    }
    all_results.append(test_case('Parkinson_large_overflow', large_ohlcv, compute_parkinson_vol, 'should_not_crash', params={'window': 20}, input_type='ohlcv'))
    
    # Garman-Klass Tests
    print("[5/7] Testing Garman-Klass Volatility...")
    
    all_results.append(test_case('GarmanKlass_normal', normal_ohlcv, compute_garman_klass_vol, 'should_be_finite', params={'window': 20}, input_type='ohlcv'))
    all_results.append(test_case('GarmanKlass_flat', flat_ohlcv, compute_garman_klass_vol, 'should_be_finite', params={'window': 20}, input_type='ohlcv'))
    all_results.append(test_case('GarmanKlass_zeros', zero_ohlcv, compute_garman_klass_vol, 'should_not_crash', params={'window': 20}, input_type='ohlcv'))
    
    large_ohlcv = {
        'high': create_test_series('high', np.ones(n) * 1e308),
        'low': create_test_series('low', np.ones(n) * 1e100),
        'close': create_test_series('close', np.ones(n) * 1e200),
        'open': create_test_series('open', np.ones(n) * 1e150)
    }
    all_results.append(test_case('GarmanKlass_large_overflow', large_ohlcv, compute_garman_klass_vol, 'should_not_crash', params={'window': 20}, input_type='ohlcv'))
    
    neg_ohlcv = {
        'high': create_test_series('high', np.ones(n) * 101),
        'low': create_test_series('low', np.ones(n) * 99),
        'close': create_test_series('close', np.ones(n) * 50),
        'open': create_test_series('open', np.ones(n) * 150)
    }
    all_results.append(test_case('GarmanKlass_neg_ratio', neg_ohlcv, compute_garman_klass_vol, 'should_not_crash', params={'window': 20}, input_type='ohlcv'))
    
    # MACD Tests
    print("[6/7] Testing MACD...")
    n = 100
    
    normal = create_test_series('close', np.linspace(100, 110, n))
    all_results.append(test_case('MACD_normal', normal, macd, 'should_be_finite', params={}))
    
    zeros = create_test_series('close', np.zeros(n))
    all_results.append(test_case('MACD_zeros', zeros, macd, 'should_not_crash', params={}))
    
    constant = create_test_series('close', np.ones(n) * 100.0)
    all_results.append(test_case('MACD_constant', constant, macd, 'should_be_finite', params={}))
    
    nan_input = create_test_series('close', np.array([np.nan] * 10 + list(range(100, 100+n-10))))
    all_results.append(test_case('MACD_nan_input', nan_input, macd, 'should_propagate_nan', params={}))
    
    inf_input = create_test_series('close', np.array([np.inf] * 10 + list(range(100, 100+n-10))))
    all_results.append(test_case('MACD_inf_input', inf_input, macd, 'should_propagate_nan', params={}))
    
    large = create_test_series('close', np.ones(n) * 1e308)
    all_results.append(test_case('MACD_large_overflow', large, macd, 'should_not_crash', params={}))
    
    small_diff = create_test_series('close', 100.0 + np.arange(n) * 1e-10)
    all_results.append(test_case('MACD_small_diff_precision', small_diff, macd, 'should_be_finite', params={}))
    
    negative = create_test_series('close', np.linspace(100, -50, n))
    all_results.append(test_case('MACD_negative', negative, macd, 'should_not_crash', params={}))
    
    # Downside Risk and VaR Tests
    print("[7/7] Testing Downside Risk and VaR...")
    n = 50
    
    normal = create_test_series('close', np.linspace(100, 110, n))
    all_results.append(test_case('DownsideRisk_normal', normal, compute_downside_risk, 'should_be_finite', params={'window': 20}))
    all_results.append(test_case('DownsideRisk_constant', pd.Series(np.ones(n) * 100.0), compute_downside_risk, 'should_be_finite', params={'window': 20}))
    all_results.append(test_case('DownsideRisk_zeros', pd.Series(np.zeros(n)), compute_downside_risk, 'should_not_crash', params={'window': 20}))
    all_results.append(test_case('DownsideRisk_nan', pd.Series(np.array([np.nan] * 10 + list(range(100, 140)))), compute_downside_risk, 'should_propagate_nan', params={'window': 20}))
    
    all_results.append(test_case('VaR_normal', normal, compute_var, 'should_be_finite', params={'window': 20}))
    all_results.append(test_case('VaR_constant', pd.Series(np.ones(n) * 100.0), compute_var, 'should_be_finite', params={'window': 20}))
    all_results.append(test_case('VaR_zeros', pd.Series(np.zeros(n)), compute_var, 'should_not_crash', params={'window': 20}))
    all_results.append(test_case('VaR_nan', pd.Series(np.array([np.nan] * 10 + list(range(100, 140)))), compute_var, 'should_propagate_nan', params={'window': 20}))
    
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
            print(f"  Function: {r['test_func']}")
            print(f"  Expected: {r['expected_behavior']}")
            if r['error']:
                print(f"  Error: {r['error']}")
            else:
                print(f"  NaN count: {r['nan_count']}, Inf count: {r['inf_count']}")
                print(f"  Has NaN in tail: {r['has_nan_in_tail']}")
                print(f"  Has Inf in tail: {r['has_inf_in_tail']}")
                print(f"  Result Sample: {r['result_sample']}")
    
    print("\n" + "-" * 80)
    print("DETAILED RESULTS:")
    print("-" * 80)
    
    for r in all_results:
        status = "PASS" if r['passed'] else "FAIL"
        print(f"  [{status}] {r['name']}: {r['test_func']} ({r['expected_behavior']})")
    
    return all_results


if __name__ == "__main__":
    results = run_all_tests()
    
    # Output JSON for report
    import json
    
    # Convert results to JSON-serializable format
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
    
    serializable_results = []
    for r in results:
        serializable_r = {k: convert_to_serializable(v) for k, v in r.items()}
        serializable_results.append(serializable_r)
    
    output = {
        'summary': {
            'total': len(results),
            'passed': sum(1 for r in results if r['passed']),
            'failed': sum(1 for r in results if not r['passed'])
        },
        'tests': serializable_results
    }
    
    with open('/sessions/gallant-practical-planck/mnt/analysis_v2/numerical_audit_results.json', 'w') as f:
        json.dump(output, f, indent=2)
    
    print("\n\nResults saved to numerical_audit_results.json")
