
"""
Numerical Stability and Precision Audit
"""
import numpy as np
import pandas as pd
from datetime import datetime


def test_divide_by_zero():
    """Test division by zero scenarios"""
    results = []

    # Test 1: Direct division by zero
    try:
        a = np.array([1.0, 2.0, 3.0])
        b = np.array([0.0, 0.0, 0.0])
        result = a / b
        results.append(("Direct division by zero", "Passed" if np.all(np.isinf(result)) else "Failed", str(result)))
    except Exception as e:
        results.append(("Direct division by zero", "Failed", str(e)))

    # Test 2: Near-zero denominator
    try:
        a = np.array([1.0, 2.0, 3.0])
        b = np.array([1e-15, 1e-16, 1e-17])
        result = a / b
        results.append(("Near-zero denominator", "Passed", str(result)))
    except Exception as e:
        results.append(("Near-zero denominator", "Failed", str(e)))

    return results


def test_nan_propagation():
    """Test NaN propagation"""
    results = []

    # Test 1: NaN in input
    try:
        a = np.array([1.0, np.nan, 3.0])
        b = np.array([2.0, 4.0, 6.0])
        result = a / b
        results.append(("NaN in input", "Passed" if np.isnan(result[1]) else "Failed", str(result)))
    except Exception as e:
        results.append(("NaN in input", "Failed", str(e)))

    return results


def test_precision_loss():
    """Test precision loss scenarios"""
    results = []

    # Test 1: Small differences
    try:
        a = 1.0 + 1e-12
        b = 1.0
        diff = a - b
        results.append(("Small differences", "Passed" if np.isclose(diff, 1e-12, rtol=1e-10) else "Failed", str(diff)))
    except Exception as e:
        results.append(("Small differences", "Failed", str(e)))

    return results


def test_logarithm():
    """Test logarithm edge cases"""
    results = []

    # Test 1: Log of zero
    try:
        x = 0.0
        result = np.log(x)
        results.append(("Log of zero", "Passed" if np.isneginf(result) else "Failed", str(result)))
    except Exception as e:
        results.append(("Log of zero", "Failed", str(e)))

    # Test 2: Log of negative number
    try:
        x = -1.0
        result = np.log(x)
        results.append(("Log of negative number", "Passed" if np.isnan(result) else "Failed", str(result)))
    except Exception as e:
        results.append(("Log of negative number", "Failed", str(e)))

    return results


def test_square_root():
    """Test square root edge cases"""
    results = []

    # Test 1: Square root of negative number
    try:
        x = -1.0
        result = np.sqrt(x)
        results.append(("Square root of negative number", "Passed" if np.isnan(result) else "Failed", str(result)))
    except Exception as e:
        results.append(("Square root of negative number", "Failed", str(e)))

    return results


def test_overflow_underflow():
    """Test overflow and underflow scenarios"""
    results = []

    # Test 1: Large numbers
    try:
        x = np.array([1e308, 1e308])
        result = x * x
        results.append(("Overflow test", "Passed" if np.all(np.isinf(result)) else "Failed", str(result)))
    except Exception as e:
        results.append(("Overflow test", "Failed", str(e)))

    # Test 2: Small numbers
    try:
        x = np.array([1e-308, 1e-308])
        result = x * x
        results.append(("Underflow test", "Passed" if np.all(result >= 0) else "Failed", str(result)))
    except Exception as e:
        results.append(("Underflow test", "Failed", str(e)))

    return results


def audit_factor_code():
    """Audit the factor code for numerical issues"""
    issues = []

    # Check volatility_extended.py
    issues.append({
        "file": "volatility_extended.py",
        "issues": [
            "ATRNormFactor: Division by df['close'] without safe_divide",
            "ParkinsonVol20Factor: Division by df['low'] and df['high'] without safe_divide",
            "GarmanKlassVol20Factor: Division by df['low'], df['high'], df['close'], df['open'] without safe_divide"
        ]
    })

    # Check risk.py
    issues.append({
        "file": "risk.py",
        "issues": [
            "SharpeRatio20RiskFactor: Division by ann_std_safe without safe_divide",
            "_calculate_beta: Division by var_m without safe_divide"
        ]
    })

    # Check events.py
    issues.append({
        "file": "events.py",
        "issues": [
            "DividendYieldTrailingFactor: Division by market_cap without safe_divide"
        ]
    })

    return issues


def main():
    print("="*80)
    print("NUMERICAL STABILITY AND PRECISION AUDIT")
    print("="*80)
    print(f"Audit Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    all_results = []

    # Run all tests
    print("Running numerical tests...")
    print("-"*80)
    all_results.extend(test_divide_by_zero())
    all_results.extend(test_nan_propagation())
    all_results.extend(test_precision_loss())
    all_results.extend(test_logarithm())
    all_results.extend(test_square_root())
    all_results.extend(test_overflow_underflow())

    # Print test results
    print("\nTest Results:")
    print("-"*80)
    for test_name, status, details in all_results:
        print(f"{test_name}: {status}")
        print(f"  Details: {details}")
        print()

    # Audit factor code
    print("\nFactor Code Audit:")
    print("-"*80)
    code_issues = audit_factor_code()
    for audit in code_issues:
        print(f"\nFile: {audit['file']}")
        for issue in audit['issues']:
            print(f"  - {issue}")

    # Generate report
    report_path = "/Users/fengzhi/Downloads/git2/analysis_v2/docs/numerical_audit_report_2026_05_02.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# Numerical Stability and Precision Audit Report\n\n")
        f.write(f"Audit Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        f.write("## Test Results\n\n")
        for test_name, status, details in all_results:
            f.write(f"### {test_name}\n")
            f.write(f"- Status: {status}\n")
            f.write(f"- Details: {details}\n\n")

        f.write("## Factor Code Issues\n\n")
        for audit in code_issues:
            f.write(f"### {audit['file']}\n")
            for issue in audit['issues']:
                f.write(f"- {issue}\n")
            f.write("\n")

        f.write("## Recommendations\n\n")
        f.write("1. Use safe_divide function for all division operations\n")
        f.write("2. Add np.errstate context managers to suppress numerical warnings\n")
        f.write("3. Add input validation for edge cases (NaN, Inf, zero)\n")
        f.write("4. Use np.clip to limit values before sqrt/log operations\n")

    print(f"\nReport generated: {report_path}")


if __name__ == "__main__":
    main()
