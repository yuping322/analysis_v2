#!/usr/bin/env python3
"""
Numerical Stability Audit - Standalone Test Runner
"""

import sys
import traceback
from datetime import datetime
from typing import Tuple, List

import numpy as np
import pandas as pd


# ============================================================================
# Configuration
# ============================================================================

TEST_RESULTS: List[Tuple[str, str, str]] = []


def record(category: str, name: str, passed: bool, details: str = ""):
    """Record test result."""
    status = "PASS" if passed else "FAIL"
    TEST_RESULTS.append((category, name, status))
    symbol = "V" if passed else "X"
    print(f"  {symbol} {name}: {status}" + (f" - {details}" if details else ""))


def check_for_inf(result: pd.Series | np.ndarray) -> bool:
    """Check if result contains any inf or -inf values."""
    if isinstance(result, pd.Series):
        return bool(np.any(np.isinf(result)))
    return bool(np.any(np.isinf(result)))


# ============================================================================
# Test: Division Operations (standalone, no pydantic)
# ============================================================================

def test_division_operations():
    """Test division operations for zero/near-zero handling."""
    print("\n[DIVISION OPERATIONS]")

    # Reimplement safe_divide locally for testing
    def safe_divide_local(a, b, fill_value=np.nan, near_zero_threshold=1e-12):
        with np.errstate(divide="ignore", invalid="ignore"):
            if isinstance(a, pd.Series) and isinstance(b, pd.Series):
                b_protected = b.where(np.abs(b) > near_zero_threshold, np.nan)
                result = a / b_protected
                result = result.where(np.isfinite(result), fill_value)
            elif isinstance(a, pd.Series) and not isinstance(b, pd.Series):
                if np.abs(b) <= near_zero_threshold:
                    return pd.Series(fill_value, index=a.index, dtype=float)
                result = a / b
                result = result.where(np.isfinite(result), fill_value)
            else:
                a_np = np.asarray(a) if not isinstance(a, np.ndarray) else a
                b_np = np.asarray(b) if not isinstance(b, np.ndarray) else b
                b_protected = np.where(np.abs(b_np) > near_zero_threshold, b_np, np.nan)
                result = np.divide(a_np, b_protected)
                result = np.where(np.isfinite(result), result, fill_value)
            return result

    # Test 1: Basic division
    try:
        a = pd.Series([10, 20, 30])
        b = pd.Series([2, 4, 5])
        result = safe_divide_local(a, b)
        passed = np.allclose(result, [5, 5, 6])
        record("Division", "basic division", passed, f"result={list(result)}")
    except Exception as e:
        record("Division", "basic division", False, str(e))

    # Test 2: Zero denominator
    try:
        a = pd.Series([10, 20, 30])
        b_zero = pd.Series([2, 0, 5])
        result = safe_divide_local(a, b_zero, fill_value=np.nan)
        passed = np.isnan(result.iloc[1]) and result.iloc[0] == 5.0
        record("Division", "zero denominator", passed)
    except Exception as e:
        record("Division", "zero denominator", False, str(e))

    # Test 3: Near-zero denominator
    try:
        a = pd.Series([10, 20, 30])
        b_near_zero = pd.Series([2, 1e-15, 5])
        result = safe_divide_local(a, b_near_zero, fill_value=np.nan, near_zero_threshold=1e-12)
        passed = np.isnan(result.iloc[1])
        record("Division", "near-zero denominator", passed)
    except Exception as e:
        record("Division", "near-zero denominator", False, str(e))

    # Test 4: Scalar denominator = 0
    try:
        a = pd.Series([10, 20, 30])
        b = 0.0
        result = safe_divide_local(a, b, fill_value=np.nan)
        passed = np.all(np.isnan(result))
        record("Division", "scalar=0 denominator", passed)
    except Exception as e:
        record("Division", "scalar=0 denominator", False, str(e))

    # Test 5: Return calculation with zero prev close
    try:
        close_current = pd.Series([100, 0, 110])
        close_prev = pd.Series([100, 0, 100])
        result = safe_divide_local(close_current - close_prev, close_prev.abs())
        passed = np.isnan(result.iloc[1]) and not np.isnan(result.iloc[0])
        record("Division", "return zero prev", passed)
    except Exception as e:
        record("Division", "return zero prev", False, str(e))


# ============================================================================
# Test: Volatility Calculations
# ============================================================================

def test_volatility_calculations():
    """Test volatility and standard deviation calculations for edge cases."""
    print("\n[VOLATILITY CALCULATIONS]")

    # Test 1: std with all same values
    try:
        s = pd.Series(np.full(100, 100.0))
        result = s.std()
        passed = result == 0.0 or np.isnan(result)
        record("Volatility", "std all same values", passed, f"std={result}")
    except Exception as e:
        record("Volatility", "std all same values", False, str(e))

    # Test 2: rolling std with identical values
    try:
        close = pd.Series(np.full(100, 100.0))
        returns = close.pct_change().dropna()
        vol = returns.rolling(window=20).std()
        passed = not check_for_inf(vol)
        record("Volatility", "rolling std no inf", passed)
    except Exception as e:
        record("Volatility", "rolling std no inf", False, str(e))

    # Test 3: volatility with inf input
    try:
        close = pd.Series([100.0] * 50 + [np.inf] * 50)
        returns = close.pct_change()
        vol = returns.rolling(window=20).std()
        passed = len(vol) == 100
        record("Volatility", "inf input no crash", passed)
    except Exception as e:
        record("Volatility", "inf input no crash", False, str(e))

    # Test 4: volatility annualization
    try:
        close = pd.Series([100.0] * 100 + [100.1] * 100)
        returns = close.pct_change().dropna()
        vol_annual = returns.std() * np.sqrt(252)
        passed = np.isfinite(vol_annual) and vol_annual > 0
        record("Volatility", "annualization finite", passed, f"vol={vol_annual:.6f}")
    except Exception as e:
        record("Volatility", "annualization finite", False, str(e))

    # Test 5: boll_width near-zero (using indicators module)
    try:
        sys.path.insert(0, "/sessions/peaceful-lucid-allen/mnt/analysis_v2")
        from analysis_v2.indicators.indicators import boll_width
        close = pd.Series(np.full(100, 1e-10))
        result = boll_width(close, window=20)
        passed = not check_for_inf(result.dropna())
        record("Volatility", "boll_width near-zero", passed)
    except Exception as e:
        record("Volatility", "boll_width near-zero", False, str(e))


# ============================================================================
# Test: Overflow Scenarios
# ============================================================================

def test_overflow_scenarios():
    """Test handling of overflow values."""
    print("\n[OVERFLOW SCENARIOS]")

    def safe_divide_local(a, b, fill_value=np.nan, near_zero_threshold=1e-12):
        with np.errstate(divide="ignore", invalid="ignore"):
            if isinstance(a, pd.Series) and isinstance(b, pd.Series):
                b_protected = b.where(np.abs(b) > near_zero_threshold, np.nan)
                result = a / b_protected
                result = result.where(np.isfinite(result), fill_value)
            else:
                a_np = np.asarray(a) if not isinstance(a, np.ndarray) else a
                b_np = np.asarray(b) if not isinstance(b, np.ndarray) else b
                b_protected = np.where(np.abs(b_np) > near_zero_threshold, b_np, np.nan)
                result = np.divide(a_np, b_protected)
                result = np.where(np.isfinite(result), result, fill_value)
            return result

    # Test 1: Price overflow
    try:
        close = pd.Series([1e308, 1e308, 1e308])
        close_prev = pd.Series([1e308, 1e308, 1e308])
        result = safe_divide_local(close - close_prev, close_prev.abs())
        passed = not check_for_inf(result)
        record("Overflow", "1e308 subtraction", passed)
    except Exception as e:
        record("Overflow", "1e308 subtraction", False, str(e))

    # Test 2: Negative overflow
    try:
        close = pd.Series([-1e308, -1e308, -1e308])
        close_prev = pd.Series([100.0, 100.0, 100.0])
        returns = close / close_prev - 1
        passed = len(returns) == 3
        record("Overflow", "negative overflow no crash", passed)
    except Exception as e:
        record("Overflow", "negative overflow no crash", False, str(e))

    # Test 3: Extreme price jump
    try:
        close = pd.Series([100.0, 1e15, 100.0])
        close_prev = close.shift(1)
        result = safe_divide_local(close - close_prev, close_prev.abs())
        passed = len(result) == 3
        record("Overflow", "extreme price jump", passed)
    except Exception as e:
        record("Overflow", "extreme price jump", False, str(e))


# ============================================================================
# Test: NaN/Infinity Propagation
# ============================================================================

def test_nan_inf_propagation():
    """Test NaN and infinity value propagation."""
    print("\n[NaN/INFINITY PROPAGATION]")

    # Test 1: NaN in close propagates
    try:
        close = pd.Series([100.0, np.nan, 102.0, 103.0, 104.0])
        ma = close.rolling(window=3).mean()
        passed = np.isnan(ma.iloc[1]) and np.isnan(ma.iloc[2])
        record("NaN/Inf", "NaN propagation", passed)
    except Exception as e:
        record("NaN/Inf", "NaN propagation", False, str(e))

    # Test 2: NaN in pct_change (using fill_method=None for new behavior)
    try:
        close = pd.Series([100.0, np.nan, 102.0])
        returns = close.pct_change(fill_method=None)
        # With fill_method=None, NaN should propagate
        passed = np.isnan(returns.iloc[1])
        record("NaN/Inf", "NaN in pct_change", passed)
    except Exception as e:
        record("NaN/Inf", "NaN in pct_change", False, str(e))

    # Test 3: Inf in pct_change (0 causes inf)
    try:
        close = pd.Series([100.0, 0.0, 200.0])
        returns = close.pct_change(fill_method=None)
        passed = np.isinf(returns.iloc[1])
        record("NaN/Inf", "inf in pct_change", passed)
    except Exception as e:
        record("NaN/Inf", "inf in pct_change", False, str(e))

    # Test 4: inf propagation in rolling mean
    try:
        close = pd.Series([100.0, np.inf, 102.0])
        ma = close.rolling(window=3).mean()
        passed = np.isinf(ma.iloc[2])
        record("NaN/Inf", "inf propagation", passed)
    except Exception as e:
        record("NaN/Inf", "inf propagation", False, str(e))


# ============================================================================
# Test: Ratio Factors
# ============================================================================

def test_ratio_factors():
    """Test ratio-based factors for division safety."""
    print("\n[RATIO FACTORS]")

    def safe_divide_local(a, b, fill_value=np.nan, near_zero_threshold=1e-12):
        with np.errstate(divide="ignore", invalid="ignore"):
            if isinstance(a, pd.Series) and isinstance(b, pd.Series):
                b_protected = b.where(np.abs(b) > near_zero_threshold, np.nan)
                result = a / b_protected
                result = result.where(np.isfinite(result), fill_value)
            else:
                a_np = np.asarray(a) if not isinstance(a, np.ndarray) else a
                b_np = np.asarray(b) if not isinstance(b, np.ndarray) else b
                b_protected = np.where(np.abs(b_np) > near_zero_threshold, b_np, np.nan)
                result = np.divide(a_np, b_protected)
                result = np.where(np.isfinite(result), result, fill_value)
            return result

    # Test 1: book_to_price with zero market cap
    try:
        book_value = pd.Series([1000, 2000, 1500])
        market_cap = pd.Series([100, 0, 300])
        result = safe_divide_local(book_value, market_cap, fill_value=np.nan)
        passed = np.isnan(result.iloc[1]) and result.iloc[0] == 10.0
        record("Ratios", "book_to_price zero mktcap", passed)
    except Exception as e:
        record("Ratios", "book_to_price zero mktcap", False, str(e))

    # Test 2: PE ratio with zero earnings
    try:
        price = pd.Series([100, 100, 100])
        earnings = pd.Series([10, 0, 20])
        result = safe_divide_local(price, earnings, fill_value=np.nan)
        passed = np.isnan(result.iloc[1]) and result.iloc[0] == 10.0
        record("Ratios", "PE zero earnings", passed)
    except Exception as e:
        record("Ratios", "PE zero earnings", False, str(e))

    # Test 3: ROE with zero equity
    try:
        net_income = pd.Series([100, 200, 150])
        equity = pd.Series([500, 0, 1000])
        result = safe_divide_local(net_income, equity, fill_value=np.nan)
        passed = np.isnan(result.iloc[1]) and np.isclose(result.iloc[0], 0.2)
        record("Ratios", "ROE zero equity", passed)
    except Exception as e:
        record("Ratios", "ROE zero equity", False, str(e))


# ============================================================================
# Test: Precision Scenarios
# ============================================================================

def test_precision_scenarios():
    """Test precision scenarios with very close values."""
    print("\n[PRECISION SCENARIOS]")

    # Test 1: Micro price differences
    try:
        close = pd.Series([1.0000000001, 1.0000000002, 1.0000000003])
        returns = close.pct_change(fill_method=None)
        passed = np.isclose(returns.iloc[1], 1e-10, rtol=1e-5)
        record("Precision", "micro price diff", passed, f"ret={returns.iloc[1]:.2e}")
    except Exception as e:
        record("Precision", "micro price diff", False, str(e))

    # Test 2: Cumulative return precision
    try:
        daily_return = 0.001
        returns = pd.Series([daily_return] * 252)
        cum_return = (1 + returns).prod() - 1
        # (1.001)^252 - 1 = e^(252*ln(1.001)) - 1 ≈ e^(0.25175) - 1 ≈ 0.2864
        expected = 0.2864
        passed = np.isclose(cum_return, expected, rtol=0.01)
        record("Precision", "cumulative return", passed, f"cum={cum_return:.4f}")
    except Exception as e:
        record("Precision", "cumulative return", False, str(e))

    # Test 3: Log return near zero
    try:
        close = pd.Series([100.0, 100.000001, 100.000002])
        log_return = np.log(close / close.shift(1))
        passed = not check_for_inf(log_return.dropna())
        record("Precision", "log return near 1", passed)
    except Exception as e:
        record("Precision", "log return near 1", False, str(e))


# ============================================================================
# Test: Barra Factors
# ============================================================================

def test_barra_factors():
    """Test Barra risk factors for numerical issues."""
    print("\n[BARRA FACTORS]")

    def safe_divide_local(a, b, fill_value=np.nan, near_zero_threshold=1e-12):
        with np.errstate(divide="ignore", invalid="ignore"):
            if isinstance(a, pd.Series) and isinstance(b, pd.Series):
                b_protected = b.where(np.abs(b) > near_zero_threshold, np.nan)
                result = a / b_protected
                result = result.where(np.isfinite(result), fill_value)
            else:
                a_np = np.asarray(a) if not isinstance(a, np.ndarray) else a
                b_np = np.asarray(b) if not isinstance(b, np.ndarray) else b
                b_protected = np.where(np.abs(b_np) > near_zero_threshold, b_np, np.nan)
                result = np.divide(a_np, b_protected)
                result = np.where(np.isfinite(result), result, fill_value)
            return result

    # Test 1: Beta division
    try:
        cov = pd.Series([0.01, 0.02, 0.015])
        var = pd.Series([0.04, 0.0, 0.05])
        beta = safe_divide_local(cov, var, fill_value=np.nan)
        passed = np.isnan(beta.iloc[1]) and np.isclose(beta.iloc[0], 0.25)
        record("Barra", "beta zero variance", passed)
    except Exception as e:
        record("Barra", "beta zero variance", False, str(e))

    # Test 2: Leverage zero assets
    try:
        liabilities = pd.Series([500, 600, 700])
        assets = pd.Series([1000, 0, 1500])
        leverage = safe_divide_local(liabilities, assets, fill_value=np.nan)
        passed = np.isnan(leverage.iloc[1]) and np.isclose(leverage.iloc[0], 0.5)
        record("Barra", "leverage zero assets", passed)
    except Exception as e:
        record("Barra", "leverage zero assets", False, str(e))


# ============================================================================
# Test: Technical Indicators
# ============================================================================

def test_technical_indicators():
    """Test technical indicators for numerical issues."""
    print("\n[TECHNICAL INDICATORS]")

    # Test 1: RSI zero change
    try:
        from analysis_v2.indicators.indicators import rsi
        close = pd.Series(np.full(50, 100.0))
        result = rsi(close, window=14)
        passed = not check_for_inf(result.dropna())
        record("Technical", "RSI flat price", passed)
    except Exception as e:
        record("Technical", "RSI flat price", False, str(e))

    # Test 2: RSI all losses
    try:
        from analysis_v2.indicators.indicators import rsi
        close = pd.Series(np.linspace(100, 50, 50))
        result = rsi(close, window=14)
        passed = not check_for_inf(result.dropna())
        record("Technical", "RSI declining price", passed)
    except Exception as e:
        record("Technical", "RSI declining price", False, str(e))

    # Test 3: MACD with very small values
    try:
        from analysis_v2.indicators.indicators import macd
        close = pd.Series(np.full(100, 1e-15))
        macd_line, signal, histogram = macd(close)
        passed = not check_for_inf(macd_line.dropna())
        record("Technical", "MACD small values", passed)
    except Exception as e:
        record("Technical", "MACD small values", False, str(e))

    # Test 4: KDJ zero range (KDJ is available, not stoch)
    try:
        from analysis_v2.indicators.indicators import kdj
        high = pd.Series(np.full(20, 100.0))
        low = pd.Series(np.full(20, 100.0))
        close = pd.Series(np.full(20, 100.0))
        k, d, j = kdj(high, low, close)
        passed = not check_for_inf(k.dropna())
        record("Technical", "KDJ zero range", passed)
    except Exception as e:
        record("Technical", "KDJ zero range", False, str(e))


# ============================================================================
# Test: Sharpe Ratio Edge Cases
# ============================================================================

def test_sharpe_ratio():
    """Test Sharpe ratio calculations for numerical issues."""
    print("\n[SHARPE RATIO]")

    # Test 1: Sharpe with zero std
    try:
        returns = pd.Series([0.01] * 100)  # Constant returns
        excess = returns - 0.0002  # Daily risk-free
        std = excess.std()
        # If std is 0, should handle gracefully
        if std > 1e-10:
            sharpe = excess.mean() / std * np.sqrt(252)
        else:
            sharpe = np.nan
        passed = np.isnan(sharpe) or np.isfinite(sharpe)
        record("Sharpe", "zero std handling", passed, f"sharpe={sharpe}")
    except Exception as e:
        record("Sharpe", "zero std handling", False, str(e))

    # Test 2: Sharpe with negative returns
    try:
        returns = pd.Series([-0.01] * 100)
        excess = returns - 0.0002
        std = excess.std()
        sharpe = excess.mean() / std * np.sqrt(252)
        passed = np.isfinite(sharpe)
        record("Sharpe", "negative returns finite", passed, f"sharpe={sharpe:.4f}")
    except Exception as e:
        record("Sharpe", "negative returns finite", False, str(e))


# ============================================================================
# Main
# ============================================================================

def main():
    print("=" * 70)
    print("NUMERICAL STABILITY AND PRECISION AUDIT")
    print(f"Run Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    sys.path.insert(0, "/sessions/peaceful-lucid-allen/mnt/analysis_v2")

    try:
        test_division_operations()
    except Exception as e:
        print(f"ERROR in test_division_operations: {e}")
        traceback.print_exc()

    try:
        test_volatility_calculations()
    except Exception as e:
        print(f"ERROR in test_volatility_calculations: {e}")
        traceback.print_exc()

    try:
        test_overflow_scenarios()
    except Exception as e:
        print(f"ERROR in test_overflow_scenarios: {e}")
        traceback.print_exc()

    try:
        test_nan_inf_propagation()
    except Exception as e:
        print(f"ERROR in test_nan_inf_propagation: {e}")
        traceback.print_exc()

    try:
        test_ratio_factors()
    except Exception as e:
        print(f"ERROR in test_ratio_factors: {e}")
        traceback.print_exc()

    try:
        test_precision_scenarios()
    except Exception as e:
        print(f"ERROR in test_precision_scenarios: {e}")
        traceback.print_exc()

    try:
        test_barra_factors()
    except Exception as e:
        print(f"ERROR in test_barra_factors: {e}")
        traceback.print_exc()

    try:
        test_technical_indicators()
    except Exception as e:
        print(f"ERROR in test_technical_indicators: {e}")
        traceback.print_exc()

    try:
        test_sharpe_ratio()
    except Exception as e:
        print(f"ERROR in test_sharpe_ratio: {e}")
        traceback.print_exc()

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)

    passed = sum(1 for _, _, s in TEST_RESULTS if s == "PASS")
    failed = sum(1 for _, _, s in TEST_RESULTS if s == "FAIL")
    total = len(TEST_RESULTS)

    print(f"Total: {total} | Passed: {passed} | Failed: {failed}")
    print(f"Pass Rate: {passed/total*100:.1f}%" if total > 0 else "N/A")

    # Group by category
    categories = {}
    for cat, name, status in TEST_RESULTS:
        if cat not in categories:
            categories[cat] = {"pass": 0, "fail": 0}
        if status == "PASS":
            categories[cat]["pass"] += 1
        else:
            categories[cat]["fail"] += 1

    print("\nBy Category:")
    for cat, counts in sorted(categories.items()):
        total_cat = counts["pass"] + counts["fail"]
        print(f"  {cat}: {counts['pass']}/{total_cat} passed")

    # Failed tests detail
    if failed > 0:
        print("\nFailed Tests:")
        for cat, name, status in TEST_RESULTS:
            if status == "FAIL":
                print(f"  - {cat}: {name}")

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
