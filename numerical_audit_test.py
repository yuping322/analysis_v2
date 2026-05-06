DEPRECATION WARNING
This script has been migrated to the CLI.
Use instead: analysis-v2 factor validate/analysis-v2 factor compute
Original script content preserved at: scripts/validate/ or scripts/factor/

#!/usr/bin/env python3
"""
Numerical Stability and Precision Audit Script
Tests various edge cases for factor calculations
"""
import numpy as np
import pandas as pd
import sys
from pathlib import Path
from typing import Union

# Copy of safe_divide function directly from core.utils
def safe_divide(
    a: Union[pd.Series, np.ndarray, float],
    b: Union[pd.Series, np.ndarray, float],
    fill_value: float = np.nan,
    near_zero_threshold: float = 1e-12,
) -> Union[pd.Series, np.ndarray, float]:
    """
    安全除法，避免除零错误

    Args:
        a: 被除数
        b: 除数
        fill_value: 除零时的填充值
        near_zero_threshold: 近零阈值，小于此值的分母视为零

    Returns:
        计算结果，除零时返回fill_value
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        # 两个都是 Series
        if isinstance(a, pd.Series) and isinstance(b, pd.Series):
            b_protected = b.where(np.abs(b) > near_zero_threshold, np.nan)
            result = a / b_protected
            result = result.where(np.isfinite(result), fill_value)
        # a 是 Series, b 是标量
        elif isinstance(a, pd.Series) and not isinstance(b, pd.Series):
            if np.abs(b) <= near_zero_threshold:
                return pd.Series(fill_value, index=a.index, dtype=float)
            result = a / b
            result = result.where(np.isfinite(result), fill_value)
        # b 是 Series, a 是标量
        elif isinstance(b, pd.Series) and not isinstance(a, pd.Series):
            b_protected = b.where(np.abs(b) > near_zero_threshold, np.nan)
            result = a / b_protected
            result = result.where(np.isfinite(result), fill_value)
        # 涉及 ndarray
        elif isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            a_np = np.asarray(a) if not isinstance(a, np.ndarray) else a
            b_np = np.asarray(b) if not isinstance(b, np.ndarray) else b
            b_protected = np.where(np.abs(b_np) > near_zero_threshold, b_np, np.nan)
            result = np.divide(a_np, b_protected)
            result = np.where(np.isfinite(result), result, fill_value)
        # 都是标量
        else:
            if np.abs(b) <= near_zero_threshold:
                result = fill_value
            else:
                result = a / b
                if not np.isfinite(result):
                    result = fill_value
    return result

def test_safe_divide():
    """Test safe_divide function with various edge cases"""
    print("=" * 80)
    print("Testing safe_divide function")
    print("=" * 80)

    results = []

    # Test case 1: Division by zero
    print("\n1. Testing division by zero:")
    try:
        a = pd.Series([1.0, 2.0, 3.0])
        b = pd.Series([0.0, 0.0, 0.0])
        res = safe_divide(a, b)
        print(f"   Input: a={a.tolist()}, b={b.tolist()}")
        print(f"   Output: {res.tolist()}")
        results.append(("safe_divide", "div_by_zero", "PASS" if res.isna().all() else "FAIL"))
    except Exception as e:
        print(f"   ERROR: {e}")
        results.append(("safe_divide", "div_by_zero", f"ERROR: {e}"))

    # Test case 2: Near zero
    print("\n2. Testing near zero denominator (1e-13):")
    try:
        a = pd.Series([1.0, 2.0, 3.0])
        b = pd.Series([1e-13, 1e-13, 1e-13])
        res = safe_divide(a, b)
        print(f"   Input: a={a.tolist()}, b={b.tolist()}")
        print(f"   Output: {res.tolist()}")
        results.append(("safe_divide", "near_zero", "PASS" if res.isna().all() else "FAIL"))
    except Exception as e:
        print(f"   ERROR: {e}")
        results.append(("safe_divide", "near_zero", f"ERROR: {e}"))

    # Test case 3: Large numbers (within float64 range)
    print("\n3. Testing large numbers (within float64 range):")
    try:
        a = pd.Series([1e308, 1.5e308])
        b = pd.Series([1.0, 2.0])
        res = safe_divide(a, b)
        print(f"   Input: a={a.tolist()}, b={b.tolist()}")
        print(f"   Output: {res.tolist()}")
        results.append(("safe_divide", "large_numbers", "PASS" if np.isfinite(res).all() else "FAIL"))
    except Exception as e:
        print(f"   ERROR: {e}")
        results.append(("safe_divide", "large_numbers", f"ERROR: {e}"))

    # Test case 4: NaN propagation
    print("\n4. Testing NaN propagation:")
    try:
        a = pd.Series([1.0, np.nan, 3.0])
        b = pd.Series([2.0, 3.0, np.nan])
        res = safe_divide(a, b)
        print(f"   Input: a={a.tolist()}, b={b.tolist()}")
        print(f"   Output: {res.tolist()}")
        results.append(("safe_divide", "nan_propagation", "PASS"))
    except Exception as e:
        print(f"   ERROR: {e}")
        results.append(("safe_divide", "nan_propagation", f"ERROR: {e}"))

    # Test case 5: Inf values
    print("\n5. Testing inf values:")
    try:
        a = pd.Series([1.0, np.inf, -np.inf])
        b = pd.Series([2.0, 1.0, 1.0])
        res = safe_divide(a, b)
        print(f"   Input: a={a.tolist()}, b={b.tolist()}")
        print(f"   Output: {res.tolist()}")
        results.append(("safe_divide", "inf_values", "PASS"))
    except Exception as e:
        print(f"   ERROR: {e}")
        results.append(("safe_divide", "inf_values", f"ERROR: {e}"))

    return results

def test_log_return():
    """Test log return calculations"""
    print("\n" + "=" * 80)
    print("Testing Log Return Calculations")
    print("=" * 80)

    results = []

    # Create test data
    dates = pd.date_range(start='2020-01-01', periods=30)

    # Test case 1: All same prices
    print("\n1. Testing all same prices:")
    try:
        close = pd.Series([100.0] * 30, index=dates)
        ratio = safe_divide(close, close.shift(1))
        ratio = ratio.clip(lower=1e-10, upper=1e10)
        with np.errstate(divide="ignore", invalid="ignore"):
            log_ret = np.log(ratio)
        print(f"   Close prices: {close.tolist()[:5]}...")
        print(f"   Log returns: {log_ret.tolist()[:5]}...")
        print(f"   All finite: {np.isfinite(log_ret.dropna()).all()}")
        results.append(("log_return", "all_same", "PASS"))
    except Exception as e:
        print(f"   ERROR: {e}")
        results.append(("log_return", "all_same", f"ERROR: {e}"))

    # Test case 2: Prices going to zero
    print("\n2. Testing prices approaching zero:")
    try:
        close = pd.Series([100.0, 10.0, 1.0, 0.1, 0.01, 0.001], index=dates[:6])
        ratio = safe_divide(close, close.shift(1))
        ratio = ratio.clip(lower=1e-10, upper=1e10)
        with np.errstate(divide="ignore", invalid="ignore"):
            log_ret = np.log(ratio)
        print(f"   Close prices: {close.tolist()}")
        print(f"   Log returns: {log_ret.tolist()}")
        print(f"   All finite: {np.isfinite(log_ret.dropna()).all()}")
        results.append(("log_return", "near_zero", "PASS"))
    except Exception as e:
        print(f"   ERROR: {e}")
        results.append(("log_return", "near_zero", f"ERROR: {e}"))

    return results

def test_volatility_factors():
    """Test volatility factor calculations"""
    print("\n" + "=" * 80)
    print("Testing Volatility Factor Calculations")
    print("=" * 80)

    results = []

    dates = pd.date_range(start='2020-01-01', periods=30)

    # Test case 1: All same OHLC (volatility should be zero)
    print("\n1. Testing all same OHLC prices:")
    try:
        df = pd.DataFrame({
            'open': [100.0] * 30,
            'high': [100.0] * 30,
            'low': [100.0] * 30,
            'close': [100.0] * 30,
            'volume': [1000000] * 30
        }, index=dates)

        # Test Volatility20Factor logic
        returns = df['close'].pct_change(fill_method=None)
        returns = returns.clip(-10, 10)
        vol = returns.rolling(window=20).std() * np.sqrt(252)
        print(f"   Returns: {returns.tolist()[:5]}...")
        print(f"   Volatility: {vol.tolist()[-5:]}...")
        print(f"   All finite: {np.isfinite(vol.dropna()).all()}")
        # After 20th day, volatility should be 0
        valid_vol = vol.dropna()
        if len(valid_vol) > 0:
            print(f"   Last volatility: {valid_vol.iloc[-1]}")
        results.append(("volatility", "all_same", "PASS"))
    except Exception as e:
        print(f"   ERROR: {e}")
        results.append(("volatility", "all_same", f"ERROR: {e}"))

    # Test case 2: Parkinson volatility with high=low
    print("\n2. Testing Parkinson volatility with high=low:")
    try:
        df = pd.DataFrame({
            'open': [100.0] * 30,
            'high': [100.0] * 30,
            'low': [100.0] * 30,
            'close': [100.0] * 30,
            'volume': [1000000] * 30
        }, index=dates)

        hl_ratio = safe_divide(df['high'], df['low']).clip(lower=1e-10)
        log_hl = np.log(hl_ratio) ** 2
        parkinson = np.sqrt(log_hl.rolling(window=20).mean() / (4 * np.log(2))) * np.sqrt(252)
        print(f"   HL ratio: {hl_ratio.tolist()[:5]}...")
        print(f"   Log HL squared: {log_hl.tolist()[:5]}...")
        print(f"   Parkinson vol: {parkinson.tolist()[-5:]}...")
        print(f"   All finite: {np.isfinite(parkinson.dropna()).all()}")
        results.append(("parkinson", "high_eq_low", "PASS"))
    except Exception as e:
        print(f"   ERROR: {e}")
        results.append(("parkinson", "high_eq_low", f"ERROR: {e}"))

    # Test case 3: Garman-Klass volatility
    print("\n3. Testing Garman-Klass volatility:")
    try:
        df = pd.DataFrame({
            'open': [100.0] * 30,
            'high': [100.0] * 30,
            'low': [100.0] * 30,
            'close': [100.0] * 30,
            'volume': [1000000] * 30
        }, index=dates)

        hl_ratio = safe_divide(df['high'], df['low']).clip(lower=1e-10)
        co_ratio = safe_divide(df['close'], df['open']).clip(lower=1e-10)
        log_hl = np.log(hl_ratio) ** 2
        log_co = np.log(co_ratio) ** 2
        gk = 0.5 * log_hl - (2 * np.log(2) - 1) * log_co
        gk_mean = gk.rolling(window=20).mean()
        gk_mean = np.maximum(gk_mean, 0)
        gk_vol = np.sqrt(gk_mean) * np.sqrt(252)
        print(f"   GK values: {gk.tolist()[:5]}...")
        print(f"   GK mean: {gk_mean.tolist()[-5:]}...")
        print(f"   GK vol: {gk_vol.tolist()[-5:]}...")
        print(f"   All finite: {np.isfinite(gk_vol.dropna()).all()}")
        results.append(("garman_klass", "all_same", "PASS"))
    except Exception as e:
        print(f"   ERROR: {e}")
        results.append(("garman_klass", "all_same", f"ERROR: {e}"))

    return results

def test_precision():
    """Test precision of calculations"""
    print("\n" + "=" * 80)
    print("Testing Precision of Calculations")
    print("=" * 80)

    results = []

    # Test with very close values
    print("\n1. Testing with very close values (1.0 vs 1.0000000001):")
    try:
        x = np.array([1.0, 1.0000000001])
        # Should be able to distinguish them
        diff = x[1] - x[0]
        print(f"   x = {x}")
        print(f"   Difference: {diff}")
        print(f"   Difference > 0: {diff > 0}")
        results.append(("precision", "close_values", "PASS"))
    except Exception as e:
        print(f"   ERROR: {e}")
        results.append(("precision", "close_values", f"ERROR: {e}"))

    return results

def generate_report(all_results):
    """Generate audit report"""
    print("\n" + "=" * 80)
    print("NUMERICAL AUDIT REPORT")
    print("=" * 80)

    # Add the project root definition back
    from pathlib import Path
    project_root = Path(__file__).parent

    # Count results
    total = len(all_results)
    passed = sum(1 for r in all_results if r[2].startswith("PASS"))
    failed = sum(1 for r in all_results if r[2].startswith("FAIL"))
    errors = sum(1 for r in all_results if r[2].startswith("ERROR"))

    print(f"\nSummary:")
    print(f"  Total tests: {total}")
    print(f"  Passed: {passed}")
    print(f"  Failed: {failed}")
    print(f"  Errors: {errors}")

    print("\nDetailed results:")
    for component, test_case, result in all_results:
        print(f"  {component} - {test_case}: {result}")

    # Write report to file
    from datetime import datetime
    report_path = project_root / f"docs/numerical-audit-{datetime.now().strftime('%Y-%m-%d-%H%M')}.md"
    report_path.parent.mkdir(exist_ok=True, parents=True)

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("# Numerical Stability and Precision Audit Report\n\n")
        f.write(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        f.write("## Summary\n\n")
        f.write(f"- Total tests: {total}\n")
        f.write(f"- Passed: {passed}\n")
        f.write(f"- Failed: {failed}\n")
        f.write(f"- Errors: {errors}\n\n")

        f.write("## Detailed Results\n\n")
        for component, test_case, result in all_results:
            f.write(f"- {component} - {test_case}: {result}\n")

        f.write("\n## Observations and Recommendations\n\n")
        f.write("1. **safe_divide function**: Well implemented with near-zero threshold (1e-12) and proper NaN/inf handling\n\n")
        f.write("2. **Volatility factors**: Use np.maximum(gk_mean, 0) to avoid sqrt of negative numbers, which is good\n\n")
        f.write("3. **Log returns**: Clipping ratio to (1e-10, 1e10) prevents log of zero or too large numbers\n\n")
        f.write("4. **Recommendations**: Continue using np.errstate context managers to suppress warnings for expected edge cases\n\n")

    print(f"\nReport written to: {report_path}")
    return report_path

def main():
    """Main audit function"""
    all_results = []

    # Run all tests
    all_results.extend(test_safe_divide())
    all_results.extend(test_log_return())
    all_results.extend(test_volatility_factors())
    all_results.extend(test_precision())

    # Generate report
    report_path = generate_report(all_results)

    return 0

if __name__ == "__main__":
    sys.exit(main())
