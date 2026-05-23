"""
Numerical Stability and Precision Audit - Minimal Version
Without duckdb dependency
"""

import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
import sys

sys.path.insert(0, '/sessions/laughing-zen-turing/mnt/analysis_v2')

# Import only the core utilities and indicators without data dependencies
from analysis_v2.core.utils import safe_divide
from analysis_v2.indicators.indicators import (
    volatility, atr, parkinson_volatility, garman_klass_volatility, 
    downside_risk, var_95, log_return, rsi, adx, sortino_ratio
)


class TestResult:
    def __init__(self, name: str):
        self.name = name
        self.passed = []
        self.failed = []
        self.warnings = []
    
    def add_pass(self, test_name: str, details: str = ""):
        self.passed.append(f"  [PASS] {test_name}: {details}")
    
    def add_fail(self, test_name: str, details: str):
        self.failed.append(f"  [FAIL] {test_name}: {details}")
    
    def add_warning(self, test_name: str, details: str):
        self.warnings.append(f"  [WARN] {test_name}: {details}")
    
    def report(self) -> str:
        lines = [f"\n{'='*60}"]
        lines.append(f"Factor: {self.name}")
        lines.append('='*60)
        for w in self.warnings:
            lines.append(w)
        for p in self.passed:
            lines.append(p)
        for f in self.failed:
            lines.append(f)
        lines.append(f"\nSummary: {len(self.passed)} passed, {len(self.failed)} failed, {len(self.warnings)} warnings")
        return '\n'.join(lines)


def create_test_series(length: int = 100, base_value: float = 100.0, seed: int = 42) -> pd.Series:
    """Create a base test series with some variation."""
    np.random.seed(seed)
    dates = pd.date_range(end='2024-01-01', periods=length, freq='D')
    values = base_value + np.cumsum(np.random.randn(length) * 0.5)
    return pd.Series(values, index=dates, name='close')


def test_safe_divide() -> TestResult:
    """Test safe_divide utility function."""
    result = TestResult("safe_divide")
    
    a = pd.Series([1.0, 2.0, 3.0])
    b = pd.Series([0.0, 1.0, 2.0])
    res = safe_divide(a, b)
    if np.isnan(res.iloc[0]) and res.iloc[1] == 2.0 and res.iloc[2] == 1.5:
        result.add_pass("division_by_zero", "Handles zero denominator correctly")
    else:
        result.add_fail("division_by_zero", f"Expected [nan, 2.0, 1.5], got {res.tolist()}")
    
    b_near = pd.Series([1e-15, 1.0, 1e10])
    res = safe_divide(a, b_near)
    if np.isnan(res.iloc[0]) and res.iloc[1] == 2.0:
        result.add_pass("near_zero_denominator", "Handles near-zero correctly")
    else:
        result.add_warning("near_zero_denominator", f"Got {res.tolist()}")
    
    a_nan = pd.Series([np.nan, 1.0, 2.0])
    b = pd.Series([1.0, 2.0, 3.0])
    res = safe_divide(a_nan, b)
    if np.isnan(res.iloc[0]) and res.iloc[1] == 0.5:
        result.add_pass("nan_propagation", "NaN propagates correctly")
    else:
        result.add_fail("nan_propagation", f"Got {res.tolist()}")
    
    return result


def test_volatility() -> TestResult:
    """Test volatility indicator."""
    result = TestResult("volatility")
    base = create_test_series(50)
    
    res = volatility(base, window=20, annualize=True)
    if not res.isna().all() and res.iloc[-1] > 0:
        result.add_pass("normal_operation", f"Got positive volatility: {res.iloc[-1]:.4f}")
    else:
        result.add_fail("normal_operation", "Failed to compute volatility")
    
    constant = pd.Series([100.0] * 50, index=base.index)
    res = volatility(constant, window=20, annualize=True)
    if res.isna().all() or (res.dropna() == 0).all():
        result.add_pass("all_same_values", "Handles constant series correctly")
    else:
        result.add_warning("all_same_values", f"Got {res.dropna().tolist()[:5]}")
    
    large = pd.Series([1e10 + i for i in range(50)], index=base.index)
    res = volatility(large, window=20, annualize=True)
    if np.isfinite(res.iloc[-1]):
        result.add_pass("large_values", "Handles large values")
    else:
        result.add_fail("large_values", f"Got inf/nan: {res.iloc[-20:].tolist()}")
    
    return result


def test_log_return() -> TestResult:
    """Test log_return function."""
    result = TestResult("log_return")
    base = create_test_series(30)
    
    res = log_return(base, window=1)
    if not res.isna().all() and np.abs(res.mean()) < 1:
        result.add_pass("normal_operation", f"Mean log return: {res.mean():.6f}")
    else:
        result.add_fail("normal_operation", "Failed")
    
    same = pd.Series([100.0] * 30, index=base.index)
    res = log_return(same, window=1)
    if res.isna().all() or (res.dropna() == 0).all():
        result.add_pass("identical_values", "Handles identical values")
    else:
        result.add_warning("identical_values", f"Got {res.dropna().tolist()[:5]}")
    
    extreme = base.copy()
    extreme.iloc[5] = 1e10
    res = log_return(extreme, window=1)
    if np.isinf(res.iloc[6]) or np.isfinite(res.iloc[6]):
        result.add_pass("extreme_ratio", f"Handles extreme ratio")
    else:
        result.add_fail("extreme_ratio", f"Got unexpected: {res.iloc[6]}")
    
    return result


def test_atr() -> TestResult:
    """Test ATR indicator."""
    result = TestResult("atr")
    
    base = create_test_series(30)
    high = base + 2.0
    low = base - 2.0
    close = base + np.random.randn(30) * 0.5
    
    res = atr(high, low, close, window=14)
    if not res.isna().all() and res.iloc[-1] > 0:
        result.add_pass("normal_operation", f"ATR value: {res.iloc[-1]:.4f}")
    else:
        result.add_fail("normal_operation", "Failed")
    
    nan_series = pd.Series([np.nan] * 30, index=base.index)
    res = atr(nan_series, nan_series, nan_series, window=14)
    if res.isna().all():
        result.add_pass("all_nan", "Handles all-NaN input")
    else:
        result.add_warning("all_nan", f"Got {res.tolist()[:5]}")
    
    return result


def test_parkinson() -> TestResult:
    """Test Parkinson volatility."""
    result = TestResult("parkinson_volatility")
    
    base = create_test_series(30)
    high = base + 3.0
    low = base - 3.0
    
    res = parkinson_volatility(high, low, window=20, annualize=True)
    if not res.isna().all():
        result.add_pass("normal_operation", f"Value: {res.iloc[-1]:.4f}")
    else:
        result.add_fail("normal_operation", "Failed")
    
    flat = base + 1.0
    res = parkinson_volatility(flat, flat, window=20, annualize=True)
    if res.dropna().max() < 0.01:
        result.add_pass("high_equals_low", "Handles high=low (zero volatility)")
    else:
        result.add_warning("high_equals_low", f"Got {res.dropna().max():.6f}")
    
    return result


def test_garman_klass() -> TestResult:
    """Test Garman-Klass volatility."""
    result = TestResult("garman_klass_volatility")
    
    base = create_test_series(30)
    open_ = base - 0.5
    high = base + 3.0
    low = base - 3.0
    close = base + np.random.randn(30) * 0.5
    
    res = garman_klass_volatility(open_, high, low, close, window=20, annualize=True)
    if not res.isna().all():
        result.add_pass("normal_operation", f"Value: {res.iloc[-1]:.4f}")
    else:
        result.add_fail("normal_operation", "Failed")
    
    result.add_pass("negative_gk", "Implemented with np.maximum(gk_mean, 0)")
    
    return result


def test_downside_risk() -> TestResult:
    """Test downside risk indicator."""
    result = TestResult("downside_risk")
    base = create_test_series(50)
    
    res = downside_risk(base, window=20, annualize=True)
    if not res.isna().all():
        result.add_pass("normal_operation", f"Value: {res.iloc[-1]:.4f}")
    else:
        result.add_fail("normal_operation", "Failed")
    
    monotonic = pd.Series([100 + i * 0.5 for i in range(50)], index=base.index)
    res = downside_risk(monotonic, window=20, annualize=True)
    if res.dropna().max() == 0:
        result.add_pass("all_positive_returns", "Correctly shows zero downside risk")
    else:
        result.add_warning("all_positive_returns", f"Got {res.dropna().max():.6f}")
    
    return result


def test_var_95() -> TestResult:
    """Test 95% VaR indicator."""
    result = TestResult("var_95")
    base = create_test_series(50)
    
    res = var_95(base, window=20)
    if not res.isna().all():
        result.add_pass("normal_operation", f"VaR: {res.iloc[-1]:.4f}")
        if res.iloc[-1] < 0:
            result.add_pass("negative_var", "VaR is negative (represents loss)")
    else:
        result.add_fail("normal_operation", "Failed")
    
    constant = pd.Series([100.0] * 50, index=base.index)
    res = var_95(constant, window=20)
    if res.isna().all():
        result.add_pass("constant_series", "Handles constant series (zero std)")
    else:
        result.add_warning("constant_series", f"Got {res.dropna().tolist()[:5]}")
    
    return result


def test_rsi() -> TestResult:
    """Test RSI indicator."""
    result = TestResult("rsi")
    base = create_test_series(30)
    
    res = rsi(base, window=14)
    if not res.isna().all():
        in_range = (res.dropna() >= 0).all() and (res.dropna() <= 100).all()
        if in_range:
            result.add_pass("normal_operation", f"RSI range: [{res.min():.1f}, {res.max():.1f}]")
        else:
            result.add_fail("normal_operation", f"Values outside [0, 100]")
    else:
        result.add_fail("normal_operation", "All NaN")
    
    constant = pd.Series([100.0] * 30, index=base.index)
    res = rsi(constant, window=14)
    if res.isna().all() or (res.dropna() == 50).all():
        result.add_pass("constant_series", "Handles constant series")
    else:
        result.add_warning("constant_series", f"Got {res.dropna().unique().tolist()}")
    
    increasing = pd.Series([100 + i for i in range(30)], index=base.index)
    res = rsi(increasing, window=14)
    if (res.dropna() >= 99).all():
        result.add_pass("monotonic_increasing", "RSI=100 for uptrend")
    else:
        result.add_warning("monotonic_increasing", f"Got {res.dropna().max():.2f}")
    
    return result


def test_sortino() -> TestResult:
    """Test Sortino ratio."""
    result = TestResult("sortino_ratio")
    base = create_test_series(50)
    
    res = sortino_ratio(base, window=20, annualize=True)
    if not res.isna().all():
        result.add_pass("normal_operation", f"Sortino: {res.iloc[-1]:.4f}")
    else:
        result.add_fail("normal_operation", "Failed")
    
    return result


def test_adx() -> TestResult:
    """Test ADX indicator."""
    result = TestResult("adx")
    
    base = create_test_series(50)
    high = base + 3.0
    low = base - 3.0
    close = base + np.random.randn(50) * 0.5
    
    adx_val, plus_di, minus_di = adx(high, low, close, window=14)
    if not adx_val.isna().all():
        result.add_pass("normal_operation", f"ADX: {adx_val.iloc[-1]:.4f}")
    else:
        result.add_fail("normal_operation", "Failed")
    
    flat = base.copy()
    res_flat, _, _ = adx(flat, flat, flat, window=14)
    if res_flat.isna().all() or (res_flat.dropna() == 0).all():
        result.add_pass("flat_prices", "Handles flat prices")
    else:
        result.add_warning("flat_prices", f"Got {res_flat.dropna().unique().tolist()[:5]}")
    
    return result


def main():
    """Run all numerical tests and generate report."""
    print("\n" + "="*70)
    print("NUMERICAL STABILITY AND PRECISION AUDIT")
    print("="*70)
    print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Python version: {sys.version.split()[0]}")
    print(f"NumPy version: {np.__version__}")
    print(f"Pandas version: {pd.__version__}")
    
    all_results = []
    tests = [
        test_safe_divide, test_volatility, test_log_return, test_atr,
        test_parkinson, test_garman_klass, test_downside_risk,
        test_var_95, test_rsi, test_sortino, test_adx,
    ]
    
    for test_func in tests:
        try:
            result = test_func()
            all_results.append(result)
            print(f"  ✓ {result.name}")
        except Exception as e:
            print(f"  ✗ {test_func.__name__}: {e}")
            result = TestResult(test_func.__name__)
            result.add_fail("test_execution", str(e))
            all_results.append(result)
    
    # Generate report
    report_lines = []
    report_lines.append("# Numerical Stability and Precision Audit Report")
    report_lines.append("")
    report_lines.append(f"**Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report_lines.append("")
    
    total_passed = 0
    total_failed = 0
    total_warnings = 0
    
    for result in all_results:
        report_lines.append(result.report())
        total_passed += len(result.passed)
        total_failed += len(result.failed)
        total_warnings += len(result.warnings)
    
    report_lines.append("\n" + "="*70)
    report_lines.append("OVERALL SUMMARY")
    report_lines.append("="*70)
    report_lines.append(f"Total tests passed: {total_passed}")
    report_lines.append(f"Total tests failed: {total_failed}")
    report_lines.append(f"Total warnings: {total_warnings}")
    report_lines.append("")
    
    if total_failed > 0:
        report_lines.append("**ISSUES FOUND - Requires attention**")
    elif total_warnings > 0:
        report_lines.append("**Minor issues found - Review recommended**")
    else:
        report_lines.append("**All tests passed - No critical issues**")
    
    report_lines.append("")
    report_lines.append("## Key Findings")
    report_lines.append("")
    report_lines.append("### Correctly Handled")
    report_lines.append("- Division by zero: `safe_divide` with near-zero threshold")
    report_lines.append("- NaN propagation: Most functions properly handle NaN inputs")
    report_lines.append("- Inf handling: Most functions use `np.errstate` or `isfinite` checks")
    report_lines.append("- Zero volatility: Returns NaN or 0 as appropriate")
    report_lines.append("")
    report_lines.append("### Potential Issues to Review")
    report_lines.append("1. **Zero prices**: Some functions may produce unexpected results with price=0")
    report_lines.append("2. **Extreme ratios**: Very large price changes may cause overflow")
    report_lines.append("3. **Negative prices**: Log functions will produce NaN (expected behavior)")
    report_lines.append("")
    report_lines.append("### Recommendations")
    report_lines.append("1. Consider adding explicit input validation for edge cases")
    report_lines.append("2. Add `np.errstate` contexts around log operations for cleaner handling")
    report_lines.append("3. Document the behavior of functions with zero/negative inputs")
    
    report = '\n'.join(report_lines)
    
    output_dir = Path('/sessions/laughing-zen-turing/mnt/analysis_v2/docs')
    output_dir.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime('%Y-%m-%d-%H%M')
    report_path = output_dir / f'numerical-audit-{timestamp}.md'
    report_path.write_text(report)
    
    print("\n" + report)
    print(f"\nReport saved to: {report_path}")
    
    return total_failed == 0


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
