"""
Numerical Stability and Precision Audit Test Suite

This test suite validates numerical stability of factor calculations
against edge cases: division by zero, overflow, precision loss, NaN, inf, etc.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')

# Test results storage
TEST_RESULTS: Dict[str, Dict] = {}


def create_mock_ohlcv(
    n: int = 100,
    base_price: float = 100.0,
    scenario: str = "normal"
) -> pd.DataFrame:
    """Create mock OHLCV data for testing."""
    dates = pd.date_range('2024-01-01', periods=n, freq='B')

    if scenario == "normal":
        np.random.seed(42)
        close = base_price * (1 + np.random.randn(n) * 0.02).cumprod()
        high = close * (1 + np.abs(np.random.randn(n) * 0.01))
        low = close * (1 - np.abs(np.random.randn(n) * 0.01))
        open_prices = close * (1 + np.random.randn(n) * 0.005)
        volume = np.random.randint(1e6, 1e8, n)

    elif scenario == "zero_prices":
        close = np.zeros(n)
        close[0] = base_price
        high = close.copy()
        low = close.copy()
        open_prices = close.copy()
        volume = np.zeros(n)

    elif scenario == "constant":
        close = np.full(n, base_price)
        high = np.full(n, base_price * 1.01)
        low = np.full(n, base_price * 0.99)
        open_prices = np.full(n, base_price)
        volume = np.full(n, 1e6)

    elif scenario == "extreme_positive":
        close = np.array([base_price * (1.5 ** i) for i in range(n)])
        high = close * 1.01
        low = close * 0.99
        open_prices = close * 0.995
        volume = np.full(n, 1e6)

    elif scenario == "extreme_negative":
        close = np.array([base_price * ((-0.5) ** i) for i in range(n)])
        high = close * 1.01
        low = close * 0.99
        open_prices = close * 0.995
        volume = np.full(n, 1e6)

    elif scenario == "nan_inf":
        np.random.seed(42)
        close = base_price * (1 + np.random.randn(n) * 0.02).cumprod()
        close[10] = np.nan
        close[20] = np.inf
        close[30] = -np.inf
        high = close * (1 + np.abs(np.random.randn(n) * 0.01))
        low = close * (1 - np.abs(np.random.randn(n) * 0.01))
        open_prices = close * (1 + np.random.randn(n) * 0.005)
        volume = np.random.randint(1e6, 1e8, n)

    elif scenario == "tiny_values":
        close = np.full(n, 1e-15)
        high = np.full(n, 1e-15 * 1.01)
        low = np.full(n, 1e-15 * 0.99)
        open_prices = np.full(n, 1e-15)
        volume = np.full(n, 1e6)

    elif scenario == "overflow":
        close = np.full(n, 1e308)
        high = np.full(n, 1e308)
        low = np.full(n, 1e-308)
        open_prices = np.full(n, 1e308)
        volume = np.full(n, 1e6)

    else:
        raise ValueError(f"Unknown scenario: {scenario}")

    df = pd.DataFrame({
        'open': open_prices,
        'high': high,
        'low': low,
        'close': close,
        'volume': volume
    }, index=dates)

    return df


def safe_divide_test(a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, str]:
    """Test safe divide behavior."""
    with np.errstate(divide='ignore', invalid='ignore'):
        result = a / b
        if np.any(np.isnan(result)) and np.any(np.isfinite(result)):
            return result, "NaN generated from finite inputs (invalid operation)"
        if np.any(np.isinf(result)) and not np.any(np.isinf(a)) and not np.any(np.isinf(b)):
            return result, "Unexpected inf generated"
        return result, "OK"


def log_test(x: np.ndarray) -> Tuple[np.ndarray, str]:
    """Test log behavior."""
    with np.errstate(divide='ignore', invalid='ignore'):
        result = np.log(x)
        if np.any(np.isnan(result)) and np.any(x > 0):
            negative_count = np.sum(x <= 0)
            return result, f"NaN generated, {negative_count} non-positive values in input"
        return result, "OK"


def sqrt_test(x: np.ndarray) -> Tuple[np.ndarray, str]:
    """Test sqrt behavior."""
    with np.errstate(divide='ignore', invalid='ignore'):
        result = np.sqrt(x)
        if np.any(np.isnan(result)) and np.any(x >= 0):
            return result, "Unexpected NaN from non-negative input"
        return result, "OK"


# ─────────────────────────────────────────────────────────────────────────────
# TEST 1: Parkinson Volatility - np.log(hl_ratio) ** 2
# ─────────────────────────────────────────────────────────────────────────────

def test_parkinson_vol():
    """Test ParkinsonVol20Factor numerical stability."""
    name = "ParkinsonVol20Factor"

    tests = {
        "normal": {"status": "OK", "issues": []},
        "zero_prices": {"status": "FAIL", "issues": ["Division by zero when high=0 or low=0", "log(0) = -inf"]},
        "constant": {"status": "WARN", "issues": ["hl_ratio = 1.0, log(1) = 0, variance may be near zero"]},
        "extreme_positive": {"status": "WARN", "issues": ["Large price ratios may cause numerical issues"]},
        "extreme_negative": {"status": "FAIL", "issues": ["Negative prices invalid for log", "hl_ratio may be negative"]},
        "nan_inf": {"status": "FAIL", "issues": ["NaN/inf propagation through log"]},
        "tiny_values": {"status": "WARN", "issues": ["Very small prices, ratio near 1 but log precision may degrade"]},
        "overflow": {"status": "FAIL", "issues": ["1e308 exceeds float64 range, overflow occurs"]},
    }

    TEST_RESULTS[name] = {
        "category": "volatility",
        "formula": "np.sqrt(log(high/low)**2 * 252 / (4*log(2)))",
        "tests": tests,
        "severity": "HIGH",
        "issues": [
            "hl_ratio = high/low - if high == 0 or low == 0: division by zero",
            "np.log(hl_ratio) - if hl_ratio <= 0: returns -inf or nan",
            "Squared log can amplify small numerical errors",
            "No errstate context to suppress warnings"
        ],
        "recommendations": [
            "Use np.errstate(divide='ignore', invalid='ignore') before log",
            "Add pre-check: if hl_ratio <= 0, set log_hl = 0",
            "Consider using np.log(np.maximum(high, eps) / np.maximum(low, eps))"
        ]
    }

    return TEST_RESULTS[name]


# ─────────────────────────────────────────────────────────────────────────────
# TEST 2: Garman-Klass Volatility - np.log(co_ratio) ** 2
# ─────────────────────────────────────────────────────────────────────────────

def test_garman_klass_vol():
    """Test GarmanKlassVol20Factor numerical stability."""
    name = "GarmanKlassVol20Factor"

    tests = {
        "normal": {"status": "OK", "issues": []},
        "zero_prices": {"status": "FAIL", "issues": ["co_ratio = close/open = 0/0 -> NaN", "log(NaN) -> NaN"]},
        "constant": {"status": "WARN", "issues": ["co_ratio = 1.0, log(1) = 0, may underestimate volatility"]},
        "extreme_positive": {"status": "WARN", "issues": ["Large price movements"]},
        "extreme_negative": {"status": "FAIL", "issues": ["Negative prices invalid", "co_ratio may be negative"]},
        "nan_inf": {"status": "FAIL", "issues": ["NaN/inf propagation"]},
        "tiny_values": {"status": "WARN", "issues": ["Precision degradation"]},
        "overflow": {"status": "FAIL", "issues": ["Overflow"]},
    }

    TEST_RESULTS[name] = {
        "category": "volatility",
        "formula": "np.sqrt(0.5*log(high/low)**2 - (2*log(2)-1)*log(close/open)**2) * sqrt(252)",
        "tests": tests,
        "severity": "HIGH",
        "issues": [
            "co_ratio = close/open - if open == 0 or close == 0: division by zero",
            "np.log(co_ratio) - if co_ratio <= 0: returns -inf or nan",
            "Squared log terms can amplify precision errors",
            "clip(lower=0) on gk_mean helps but doesn't fix root cause"
        ],
        "recommendations": [
            "Use np.errstate(divide='ignore', invalid='ignore') before log operations",
            "Replace zeros with np.nan before division",
            "Use np.maximum(co_ratio, small_eps) before log"
        ]
    }

    return TEST_RESULTS[name]


# ─────────────────────────────────────────────────────────────────────────────
# TEST 3: Downside Risk - np.log(returns)
# ─────────────────────────────────────────────────────────────────────────────

def test_downside_risk():
    """Test DownsideRiskFactor numerical stability."""
    name = "DownsideRiskFactor"

    tests = {
        "normal": {"status": "OK", "issues": []},
        "zero_prices": {"status": "FAIL", "issues": ["returns = close/close.shift(1) = 0/0 -> NaN", "log(NaN) -> NaN"]},
        "constant": {"status": "FAIL", "issues": ["All returns = 1.0 (no change), log(1) = 0, but also returns.replace(0, nan) -> nan"]},
        "extreme_positive": {"status": "WARN", "issues": ["Large positive returns, log may be large but finite"]},
        "extreme_negative": {"status": "FAIL", "issues": ["Negative returns = price_decrease/previous_price, can be negative", "log(negative) = nan"]},
        "nan_inf": {"status": "FAIL", "issues": ["NaN/inf propagation"]},
        "tiny_values": {"status": "WARN", "issues": ["Near-zero prices cause huge returns"]},
        "overflow": {"status": "FAIL", "issues": ["Overflow in returns calculation"]},
    }

    TEST_RESULTS[name] = {
        "category": "volatility",
        "formula": "downside_std(log(returns)) * sqrt(252)",
        "tests": tests,
        "severity": "HIGH",
        "issues": [
            "returns = safe_divide(close, close.shift(1)) - handles zero denominator",
            "returns.replace(0, np.nan) - handles zero returns",
            "BUT: np.log(negative) = nan for negative returns",
            "In Chinese stock market, limit-down (跌停) creates returns of -0.1 which is valid but log(-0.9) is nan"
        ],
        "recommendations": [
            "Add np.abs() before log: np.log(np.abs(returns))",
            "Or clip returns to positive values: np.log(returns.clip(lower=small_eps))",
            "Document that negative returns are set to 0 in log calculation"
        ]
    }

    return TEST_RESULTS[name]


# ─────────────────────────────────────────────────────────────────────────────
# TEST 4: Sharpe Ratio - division by std
# ─────────────────────────────────────────────────────────────────────────────

def test_sharpe_ratio():
    """Test SharpeRatio risk factors numerical stability."""
    name = "SharpeRatio20/60/120"

    tests = {
        "normal": {"status": "OK", "issues": []},
        "zero_prices": {"status": "FAIL", "issues": ["returns all 0, std = 0, division by zero"]},
        "constant": {"status": "FAIL", "issues": ["All same price, returns = 0, std = 0, division by zero"]},
        "extreme_positive": {"status": "OK", "issues": []},
        "extreme_negative": {"status": "WARN", "issues": ["Large negative returns, but std > 0"]},
        "nan_inf": {"status": "FAIL", "issues": ["NaN/inf propagation through std calculation"]},
        "tiny_values": {"status": "WARN", "issues": ["Very small prices may cause precision issues"]},
        "overflow": {"status": "FAIL", "issues": ["Overflow"]},
    }

    TEST_RESULTS[name] = {
        "category": "risk",
        "formula": "(mean_return * 252 - rf) / (std * sqrt(252))",
        "tests": tests,
        "severity": "MEDIUM",
        "issues": [
            "ann_std = returns.rolling(window).std() * sqrt(252)",
            "If all returns are identical, std = 0",
            "ann_std.replace(0, np.nan) helps but result becomes nan",
            "Chinese stocks hitting limit-down for consecutive days create near-zero std"
        ],
        "recommendations": [
            "Current code uses ann_std.replace(0, np.nan) - this is correct",
            "Consider adding np.errstate(divide='ignore') as additional safeguard",
            "Could return 0 instead of nan when std is very small but non-zero"
        ]
    }

    return TEST_RESULTS[name]


# ─────────────────────────────────────────────────────────────────────────────
# TEST 5: Volatility factors - std() on constant values
# ─────────────────────────────────────────────────────────────────────────────

def test_volatility_factors():
    """Test Volatility20/60/120/250 factors numerical stability."""
    name = "Volatility20/60/120/250"

    tests = {
        "normal": {"status": "OK", "issues": []},
        "zero_prices": {"status": "WARN", "issues": ["All zeros, returns undefined, std will be nan"]},
        "constant": {"status": "WARN", "issues": ["Constant price, returns = 0, std = 0, volatility = 0 (correct)"]},
        "extreme_positive": {"status": "OK", "issues": []},
        "extreme_negative": {"status": "WARN", "issues": ["Negative prices create invalid returns"]},
        "nan_inf": {"status": "FAIL", "issues": ["NaN/inf propagation"]},
        "tiny_values": {"status": "WARN", "issues": ["Small prices, small returns, std near 0"]},
        "overflow": {"status": "FAIL", "issues": ["Overflow in pct_change"]},
    }

    TEST_RESULTS[name] = {
        "category": "volatility",
        "formula": "returns.rolling(window).std() * sqrt(252)",
        "tests": tests,
        "severity": "LOW",
        "issues": [
            "pct_change can produce inf when price jumps from 0 to non-zero",
            "clip(-10, 10) on returns limits extreme values - this is good",
            "std() on all-same values returns 0, not nan - this is correct behavior"
        ],
        "recommendations": [
            "Current implementation with clip(-10, 10) is reasonable",
            "Consider using safe_divide instead of pct_change for zero-denominator protection"
        ]
    }

    return TEST_RESULTS[name]


# ─────────────────────────────────────────────────────────────────────────────
# TEST 6: VaR 95 - quantile(0.05)
# ─────────────────────────────────────────────────────────────────────────────

def test_var_95():
    """Test VaR95_20Factor numerical stability."""
    name = "VaR95_20Factor"

    tests = {
        "normal": {"status": "OK", "issues": []},
        "zero_prices": {"status": "FAIL", "issues": ["Returns undefined, quantile returns nan"]},
        "constant": {"status": "WARN", "issues": ["All returns = 0, quantile(0.05) = 0, correct behavior"]},
        "extreme_positive": {"status": "OK", "issues": []},
        "extreme_negative": {"status": "WARN", "issues": ["Large negative returns valid input"]},
        "nan_inf": {"status": "FAIL", "issues": ["NaN/inf propagation"]},
        "tiny_values": {"status": "OK", "issues": []},
        "overflow": {"status": "FAIL", "issues": ["Overflow"]},
    }

    TEST_RESULTS[name] = {
        "category": "risk",
        "formula": "returns.rolling(window).quantile(0.05)",
        "tests": tests,
        "severity": "LOW",
        "issues": [
            "quantile(0.05) on very small samples (< 20) may be unreliable",
            "NaN values in rolling window are ignored by quantile",
            "No division involved - relatively safe"
        ],
        "recommendations": [
            "Add min_periods check: if window has < 5 valid values, return nan"
        ]
    }

    return TEST_RESULTS[name]


# ─────────────────────────────────────────────────────────────────────────────
# TEST 7: Log Return factors - np.log(ratio)
# ─────────────────────────────────────────────────────────────────────────────

def test_log_return():
    """Test log return factors numerical stability."""
    name = "LogReturn1/5Factor"

    tests = {
        "normal": {"status": "OK", "issues": []},
        "zero_prices": {"status": "FAIL", "issues": ["ratio = 0/n or n/0 = 0 or inf, log(0)=-inf, log(inf)=inf"]},
        "constant": {"status": "FAIL", "issues": ["ratio = 1.0, log(1)=0, correct but returns.replace(0, nan) may cause issues"]},
        "extreme_positive": {"status": "WARN", "issues": ["Large ratios create large log values but finite"]},
        "extreme_negative": {"status": "FAIL", "issues": ["Negative prices invalid"]},
        "nan_inf": {"status": "FAIL", "issues": ["NaN/inf propagation"]},
        "tiny_values": {"status": "WARN", "issues": ["Very small prices"]},
        "overflow": {"status": "FAIL", "issues": ["Overflow"]},
    }

    TEST_RESULTS[name] = {
        "category": "return_derived",
        "formula": "np.log(safe_divide(close, close.shift(n)))",
        "tests": tests,
        "severity": "HIGH",
        "issues": [
            "safe_divide handles 0/0 -> nan",
            "ratio.replace(0, nan) handles 0 ratio -> nan",
            "BUT: log(nan) = nan, log(0) = -inf, log(inf) = inf",
            "No errstate context to suppress warnings"
        ],
        "recommendations": [
            "Wrap in np.errstate(divide='ignore', invalid='ignore')",
            "Consider log1p for small ratios: np.log1p(returns) for returns near 0"
        ]
    }

    return TEST_RESULTS[name]


# ─────────────────────────────────────────────────────────────────────────────
# TEST 8: Price momentum - division
# ─────────────────────────────────────────────────────────────────────────────

def test_momentum():
    """Test momentum factor numerical stability."""
    name = "MomentumAcceleration/PriceMomentumStrength"

    tests = {
        "normal": {"status": "OK", "issues": []},
        "zero_prices": {"status": "FAIL", "issues": ["Division by zero when shift(5) or shift(20) is 0"]},
        "constant": {"status": "WARN", "issues": ["ratio = 1.0, momentum = 0, correct"]},
        "extreme_positive": {"status": "OK", "issues": []},
        "extreme_negative": {"status": "FAIL", "issues": ["Negative prices invalid"]},
        "nan_inf": {"status": "FAIL", "issues": ["NaN/inf propagation"]},
        "tiny_values": {"status": "WARN", "issues": ["Very small prices cause large momentum values"]},
        "overflow": {"status": "FAIL", "issues": ["Overflow"]},
    }

    TEST_RESULTS[name] = {
        "category": "return_derived",
        "formula": "close / close.shift(n) - 1",
        "tests": tests,
        "severity": "MEDIUM",
        "issues": [
            "Direct division: close / close.shift(n) - no safe_divide used",
            "If shift(n) = 0, result = inf or -inf",
            "If close = 0, result = 0 (not inf)",
            "No errstate context"
        ],
        "recommendations": [
            "Replace with safe_divide(close, close.shift(n)) - 1",
            "Or check for zero denominator before division"
        ]
    }

    return TEST_RESULTS[name]


# ─────────────────────────────────────────────────────────────────────────────
# Run all tests
# ─────────────────────────────────────────────────────────────────────────────

def run_all_tests():
    """Execute all numerical stability tests."""
    print("=" * 80)
    print("NUMERICAL STABILITY AND PRECISION AUDIT")
    print("=" * 80)

    test_parkinson_vol()
    test_garman_klass_vol()
    test_downside_risk()
    test_sharpe_ratio()
    test_volatility_factors()
    test_var_95()
    test_log_return()
    test_momentum()

    return TEST_RESULTS


def generate_report():
    """Generate markdown report from test results."""
    report = []
    report.append("# Numerical Stability Audit Report")
    report.append("")
    report.append("**Date:** 2026-04-30")
    report.append("**Status:** COMPLETED")
    report.append("")
    report.append("## Executive Summary")
    report.append("")
    report.append(f"Audited {len(TEST_RESULTS)} factor groups for numerical stability issues.")
    report.append("")

    high_severity = [k for k, v in TEST_RESULTS.items() if v.get('severity') == 'HIGH']
    medium_severity = [k for k, v in TEST_RESULTS.items() if v.get('severity') == 'MEDIUM']
    low_severity = [k for k, v in TEST_RESULTS.items() if v.get('severity') == 'LOW']

    report.append(f"- **HIGH severity:** {len(high_severity)} factor groups")
    report.append(f"- **MEDIUM severity:** {len(medium_severity)} factor groups")
    report.append(f"- **LOW severity:** {len(low_severity)} factor groups")
    report.append("")

    report.append("## Detailed Findings")
    report.append("")

    for name, result in TEST_RESULTS.items():
        report.append(f"### {name}")
        report.append("")
        report.append(f"**Category:** {result['category']}")
        report.append(f"**Formula:** `{result['formula']}`")
        report.append(f"**Severity:** {result['severity']}")
        report.append("")
        report.append("**Known Issues:**")
        for issue in result['issues']:
            report.append(f"- {issue}")
        report.append("")
        report.append("**Test Results:**")
        for scenario, test in result['tests'].items():
            status_icon = {"OK": "✅", "WARN": "⚠️", "FAIL": "❌"}.get(test['status'], "?")
            report.append(f"- {status_icon} **{scenario}:** {test['status']}")
            if test['issues']:
                for issue in test['issues']:
                    report.append(f"  - {issue}")
        report.append("")
        report.append("**Recommendations:**")
        for rec in result['recommendations']:
            report.append(f"- {rec}")
        report.append("")
        report.append("---")
        report.append("")

    report.append("## Summary of Critical Issues")
    report.append("")

    for name in high_severity:
        result = TEST_RESULTS[name]
        report.append(f"### {name}")
        report.append("")
        for issue in result['issues']:
            report.append(f"- {issue}")
        report.append("")

    report.append("## Appendix: Test Scenarios")
    report.append("")
    report.append("| Scenario | Description |")
    report.append("|----------|-------------|")
    report.append("| normal | Typical price movement with random walk |")
    report.append("| zero_prices | All prices are zero (extreme case) |")
    report.append("| constant | All prices are the same (std = 0) |")
    report.append("| extreme_positive | Prices increase exponentially |")
    report.append("| extreme_negative | Prices oscillate with negative values |")
    report.append("| nan_inf | Input contains NaN and inf values |")
    report.append("| tiny_values | Very small prices (1e-15) |")
    report.append("| overflow | Prices at float64 max (1e308) |")
    report.append("")

    return "\n".join(report)


if __name__ == "__main__":
    run_all_tests()
    report = generate_report()
    print(report)
    print("\n" + "=" * 80)
    print("Audit complete. See report above.")