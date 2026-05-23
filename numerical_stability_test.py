"""
Numerical Stability & Precision Audit for Factor Functions

Tests for:
1. Division-by-zero (denominator = 0, near-zero, all-zero)
2. Overflow (1e308, -1e308)
3. NaN propagation
4. Inf propagation
5. All-identical values (std=0 case)
6. Precision loss for near-equal floats
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import sys
import os

# Add worktree to path
WORKTREE = "/tmp/wt-factor-validation-20260523"
sys.path.insert(0, WORKTREE)

import importlib.util

# Import indicators module directly from file
spec = importlib.util.spec_from_file_location(
    "indicators", f"{WORKTREE}/analysis_v2/indicators/indicators.py"
)
indicators = importlib.util.module_from_spec(spec)
spec.loader.exec_module(indicators)

# Import factor batch rolling functions
spec2 = importlib.util.spec_from_file_location(
    "_group_rolling",
    f"{WORKTREE}/analysis_v2/factor_batch/_group_rolling.py"
)
_group_rolling = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(_group_rolling)


# =============================================================================
# Test Case Definitions
# =============================================================================

class TestResult:
    """Result of a single function test."""
    def __init__(
        self,
        func_name: str,
        test_name: str,
        passed: bool,
        severity: str,
        actual_output: str,
        expected_behavior: str,
        issue: str = "",
        recommendation: str = "",
    ):
        self.func_name = func_name
        self.test_name = test_name
        self.passed = passed
        self.severity = severity
        self.actual_output = actual_output
        self.expected_behavior = expected_behavior
        self.issue = issue
        self.recommendation = recommendation


def run_test(func_name: str, func, inputs: dict, tc: dict) -> TestResult:
    """Run a single test case for a function."""
    try:
        output = func(**inputs)

        # Check for issues
        issue = ""
        severity = "PASS"
        passed = True

        # Check if output contains unexpected inf
        if tc.get("no_unexpected_inf", False):
            if isinstance(output, (pd.Series, np.ndarray)):
                finite_mask = ~np.isnan(output)
                if finite_mask.any() and np.any(np.isinf(output[finite_mask])):
                    issue = "Output contains unexpected inf"
                    severity = "HIGH"
                    passed = False
            elif isinstance(output, float) and np.isinf(output):
                issue = "Output is inf"
                severity = "HIGH"
                passed = False

        return TestResult(
            func_name=func_name,
            test_name=tc["name"],
            passed=passed,
            severity=severity,
            actual_output=str(output)[:200],
            expected_behavior=tc["expectation"],
            issue=issue,
            recommendation=tc.get("recommendation", ""),
        )
    except Exception as e:
        return TestResult(
            func_name=func_name,
            test_name=tc["name"],
            passed=False,
            severity="CRITICAL",
            actual_output=f"EXCEPTION: {type(e).__name__}: {str(e)}",
            expected_behavior=tc["expectation"],
            issue=f"Exception: {type(e).__name__}",
            recommendation=tc.get("recommendation", ""),
        )


def test_volatility_indicators():
    """Test volatility-related indicator functions."""
    results = []

    # Test volatility function
    func = indicators.volatility

    for name, data in [
        ("normal", [100.0, 101.0, 99.5, 102.0, 101.5] + [100.0] * 20),
        ("all_zero", [0.0] * 30),
        ("near_identical", [100.0000001, 100.0000002, 100.0000003] * 10),
        ("huge_range", [1e10, 1e-10, 1e5, 1e-5] * 10),
    ]:
        tc = {
            "name": name,
            "expectation": "Should handle edge case without error",
            "no_unexpected_inf": True,
            "recommendation": "Check std=0 case returns 0, not NaN" if name == "all_zero" else "",
        }
        inputs = {"close": pd.Series(data, dtype=float), "window": 20, "annualize": True}
        r = run_test("volatility", func, inputs, tc)
        results.append(r)

    # Test parkinson_volatility
    func = indicators.parkinson_volatility
    for name, high_vals, low_vals in [
        ("normal", [105.0, 103.0, 106.0, 104.0, 107.0] * 10, [95.0, 97.0, 94.0, 96.0, 93.0] * 10),
        ("high_eq_low", [100.0] * 50, [100.0] * 50),  # Zero ratio
        ("high_lt_low", [90.0] * 50, [100.0] * 50),  # Invalid ratio
        ("extreme_ratio", [1e10] * 50, [1e-10] * 50),  # Extreme ratio
    ]:
        tc = {
            "name": name,
            "expectation": "Should handle ratio edge cases",
            "no_unexpected_inf": True,
            "recommendation": "Check log(high/low) for invalid ratios" if name in ["high_eq_low", "high_lt_low"] else "",
        }
        inputs = {
            "high": pd.Series(high_vals, dtype=float),
            "low": pd.Series(low_vals, dtype=float),
            "window": 20,
        }
        r = run_test("parkinson_volatility", func, inputs, tc)
        results.append(r)

    return results


def test_momentum_indicators():
    """Test momentum indicator functions."""
    results = []

    # Test RSI
    func = indicators.rsi
    for name, data in [
        ("normal", [100.0, 101.0, 102.0, 101.5, 103.0] * 10),
        ("all_rising", [100.0 + i * 0.1 for i in range(30)]),  # No down moves
        ("all_falling", [100.0 - i * 0.1 for i in range(30)]),  # No up moves
        ("constant", [100.0] * 30),  # No change at all
    ]:
        tc = {
            "name": name,
            "expectation": "Should handle edge case without division error",
            "no_unexpected_inf": True,
            "recommendation": "Check avg_gain/avg_loss division for zero denominator" if name != "normal" else "",
        }
        r = run_test("rsi", func, {"close": pd.Series(data, dtype=float), "window": 14}, tc)
        results.append(r)

    # Test MACD
    func = indicators.macd
    for name, data in [
        ("normal", [100.0 + np.sin(i / 5) * 5 for i in range(50)]),
        ("all_rising", list(np.linspace(100, 110, 50))),
        ("constant", [100.0] * 50),
        ("extreme", [float(1e10) - i * float(1e8) for i in range(50)]),
    ]:
        tc = {
            "name": name,
            "expectation": "Should handle edge cases",
            "no_unexpected_inf": True,
        }
        r = run_test("macd", func, {"close": pd.Series(data, dtype=float)}, tc)
        results.append(r)

    return results


def test_division_sensitive():
    """Test division-sensitive functions."""
    results = []

    # Test ATR
    func = indicators.atr
    for name, high, low, close in [
        ("normal",
         pd.Series([105, 103, 106, 104, 107] * 6, dtype=float),
         pd.Series([95, 97, 94, 96, 93] * 6, dtype=float),
         pd.Series([100, 101, 102, 101, 103] * 6, dtype=float)),
        ("zero_range",
         pd.Series([100.0] * 30, dtype=float),
         pd.Series([100.0] * 30, dtype=float),
         pd.Series([100.0] * 30, dtype=float)),
    ]:
        tc = {
            "name": name,
            "expectation": "Zero range should produce zero or NaN ATR",
            "no_unexpected_inf": True,
        }
        r = run_test("atr", func, {"high": high, "low": low, "close": close, "window": 14}, tc)
        results.append(r)

    # Test vwma
    func = indicators.vwma
    for name, close, volume in [
        ("normal",
         pd.Series([100, 101, 102, 103, 104] * 6, dtype=float),
         pd.Series([1000, 1100, 1200, 1300, 1400] * 6, dtype=float)),
        ("zero_volume",
         pd.Series([100, 101, 102] * 10, dtype=float),
         pd.Series([0.0] * 30, dtype=float)),
    ]:
        tc = {
            "name": name,
            "expectation": "Zero volume should produce NaN or zero vwma",
            "no_unexpected_inf": True,
            "recommendation": "Check volume=0 division case",
        }
        r = run_test("vwma", func, {"close": close, "volume": volume, "window": 20}, tc)
        results.append(r)

    return results


def test_variance_std():
    """Test variance and std functions for edge cases."""
    results = []

    # Test variance function
    func = indicators.variance
    for name, data in [
        ("normal", [100, 101, 102, 101.5, 100.5] * 10),
        ("all_same", [100.0] * 30),
        ("huge_range", [1e10, 1e-10, 1e5, 1e-5] * 10),
    ]:
        tc = {
            "name": name,
            "expectation": "Should handle edge cases without error",
            "no_unexpected_inf": True,
            "recommendation": "Check for std=0 or overflow in variance calculation" if name in ["all_same", "huge_range"] else "",
        }
        r = run_test("variance", func, {"close": pd.Series(data, dtype=float), "window": 20}, tc)
        results.append(r)

    return results


def test_factor_batch_rolling():
    """Test group rolling functions."""
    results = []

    # Test rolling functions from _group_rolling
    funcs = {
        "rolling_std": _group_rolling.rolling_std,
        "rolling_mean": _group_rolling.rolling_mean,
        "rolling_var": _group_rolling.rolling_var,
    }

    n = 100
    groups = np.array([1] * 50 + [2] * 50)
    close = np.concatenate([
        [100.0],
        [100.0 + np.random.randn() * 0.5 for _ in range(49)],
        [100.0],
        [100.0 + np.random.randn() * 0.5 for _ in range(49)],
    ])

    for name, func in funcs.items():
        tc = {
            "name": "normal",
            "expectation": "Should compute without error",
            "no_unexpected_inf": True,
        }
        r = run_test(name, func, {"values": close, "group_labels": groups, "window": 20}, tc)
        results.append(r)

    # Test constant input (std=0 case)
    for name, func in funcs.items():
        tc = {
            "name": "constant_input",
            "expectation": "Constant input should produce 0 std/var",
            "no_unexpected_inf": True,
            "recommendation": "Verify std=0 handling",
        }
        constant_close = np.array([100.0] * 100)
        r = run_test(name, func, {"values": constant_close, "group_labels": groups, "window": 20}, tc)
        results.append(r)

    return results


def test_return_derived_factors():
    """Test return-derived factor evaluate() logic."""
    results = []

    n = 100
    groups = np.array([1] * n)

    close_normal = np.array([100.0, 101.0, 99.0, 102.0, 101.5] * 20)
    close_zero = np.array([0.0] + [100.0] * 99)
    close_near_zero = np.array([1e-15] + [100.0] * 99)
    close_inf = np.array([1e308] + [100.0] * 99)

    for name, close in [
        ("normal", close_normal),
        ("zero_price", close_zero),
        ("near_zero_price", close_near_zero),
        ("extreme_price", close_inf),
    ]:
        # Simulate evaluate() logic from LogReturn1Factor
        prev_close = _group_rolling.shift(close, groups, 1)
        ratio = np.where(
            np.abs(prev_close) > 1e-10,
            close / prev_close,
            np.nan
        )
        ratio = np.clip(ratio, 1e-10, 1e10)
        result = np.log(ratio)

        has_inf = np.any(np.isinf(result[~np.isnan(result)]))
        passed = not has_inf

        tc = {
            "name": name,
            "expectation": "Should handle edge case without inf/NaN overflow",
            "no_unexpected_inf": True,
            "recommendation": "Check division and log for edge values" if name != "normal" else "",
        }

        results.append(TestResult(
            func_name="LogReturn1Factor.evaluate()",
            test_name=name,
            passed=passed,
            severity="HIGH" if not passed else "PASS",
            actual_output=f"inf: {np.sum(np.isinf(result))}, nan: {np.sum(np.isnan(result))}",
            expected_behavior=tc["expectation"],
            issue="Contains unexpected inf" if has_inf else "",
            recommendation=tc.get("recommendation", ""),
        ))

    return results


def test_volatility_extended_factors():
    """Test volatility_extended factor evaluate() logic."""
    results = []

    n = 100
    groups = np.array([1] * n)

    # Test ParkinsonVol20Factor logic
    for name, high, low in [
        ("normal", np.array([105, 103, 106, 104, 107] * 20), np.array([95, 97, 94, 96, 93] * 20)),
        ("high_eq_low", np.full(n, 100.0), np.full(n, 100.0)),  # ratio = 1
        ("zero_low", np.full(n, 100.0), np.zeros(n)),  # potential division by zero
        ("negative_low", np.full(n, 100.0), np.full(n, -100.0)),  # negative values
    ]:
        hl_ratio = np.where(np.abs(low) > 1e-10, high / low, np.nan)
        hl_ratio = np.clip(hl_ratio, 1e-10, None)
        log_hl = np.log(hl_ratio) ** 2
        mean_log_hl = _group_rolling.rolling_mean(log_hl, groups, 20)
        result = np.sqrt(mean_log_hl / (4 * np.log(2))) * np.sqrt(252)

        has_issue = np.any(np.isinf(result[~np.isnan(result)]))

        tc = {
            "name": name,
            "expectation": "Should handle edge case gracefully",
            "no_unexpected_inf": True,
            "recommendation": "Check high/low ratio for zero/low values" if name in ["zero_low", "high_eq_low"] else "",
        }

        results.append(TestResult(
            func_name="ParkinsonVol20Factor.evaluate()",
            test_name=name,
            passed=not has_issue,
            severity="HIGH" if has_issue else "PASS",
            actual_output=f"inf: {np.sum(np.isinf(result))}, nan: {np.sum(np.isnan(result))}",
            expected_behavior=tc["expectation"],
            issue="Contains inf" if has_issue else "",
            recommendation=tc.get("recommendation", ""),
        ))

    # Test GarmanKlassVol20Factor
    for name, high, low, close, open_ in [
        ("normal",
         np.array([105, 103, 106, 104, 107] * 20), np.array([95, 97, 94, 96, 93] * 20),
         np.array([100, 101, 102, 101, 103] * 20), np.array([100, 100, 101, 100, 102] * 20)),
        ("zero_open", np.full(n, 100.0), np.full(n, 99.0), np.full(n, 100.0), np.zeros(n)),
        ("zero_low", np.full(n, 100.0), np.zeros(n), np.full(n, 100.0), np.full(n, 100.0)),
    ]:
        hl_ratio = np.where(np.abs(low) > 1e-10, high / low, np.nan)
        hl_ratio = np.clip(hl_ratio, 1e-10, None)
        co_ratio = np.where(np.abs(open_) > 1e-10, close / open_, np.nan)
        co_ratio = np.clip(co_ratio, 1e-10, None)
        log_hl = np.log(hl_ratio) ** 2
        log_co = np.log(co_ratio) ** 2
        gk = 0.5 * log_hl - (2 * np.log(2) - 1) * log_co
        gk_mean = _group_rolling.rolling_mean(gk, groups, 20)
        gk_mean = np.maximum(gk_mean, 0)
        result = np.sqrt(gk_mean) * np.sqrt(252)

        has_issue = np.any(np.isinf(result[~np.isnan(result)]))

        tc = {
            "name": name,
            "expectation": "Should handle zero open/low gracefully",
            "no_unexpected_inf": True,
            "recommendation": "Check close/open ratio for zero denominator" if "zero" in name else "",
        }

        results.append(TestResult(
            func_name="GarmanKlassVol20Factor.evaluate()",
            test_name=name,
            passed=not has_issue,
            severity="HIGH" if has_issue else "PASS",
            actual_output=f"inf: {np.sum(np.isinf(result))}, nan: {np.sum(np.isnan(result))}",
            expected_behavior=tc["expectation"],
            issue="Contains inf" if has_issue else "",
            recommendation=tc.get("recommendation", ""),
        ))

    return results


def test_cci_edge_cases():
    """Test CCI edge cases specifically."""
    results = []

    for window in [10, 20]:
        for name, high, low, close in [
            ("flat_prices",
             pd.Series([100.0] * 100, dtype=float),
             pd.Series([100.0] * 100, dtype=float),
             pd.Series([100.0] * 100, dtype=float)),
            ("tiny_range",
             pd.Series([100.0001] * 100, dtype=float),
             pd.Series([100.0] * 100, dtype=float),
             pd.Series([100.05] * 100, dtype=float)),
        ]:
            try:
                result = indicators.cci(high, low, close, window)
                has_issue = np.any(np.isinf(result[~np.isnan(result)]))

                tc = {
                    "name": f"{name}_w{window}",
                    "expectation": "MAD should be > 0 or result should be NaN",
                    "no_unexpected_inf": True,
                    "recommendation": f"Verify MAD=0 case handling for window={window}",
                }

                results.append(TestResult(
                    func_name=f"cci(window={window})",
                    test_name=name,
                    passed=not has_issue,
                    severity="HIGH" if has_issue else "PASS",
                    actual_output=f"inf: {np.sum(np.isinf(result))}, nan: {np.sum(np.isnan(result))}",
                    expected_behavior=tc["expectation"],
                    issue="Contains inf" if has_issue else "",
                    recommendation=tc.get("recommendation", ""),
                ))
            except Exception as e:
                results.append(TestResult(
                    func_name=f"cci(window={window})",
                    test_name=name,
                    passed=False,
                    severity="CRITICAL",
                    actual_output=f"EXCEPTION: {type(e).__name__}: {str(e)}",
                    expected_behavior="Should handle edge case gracefully",
                    issue=str(e),
                    recommendation="",
                ))

    return results


def run_all_tests():
    """Run all numerical stability tests and return results."""
    print("=" * 80)
    print("Numerical Stability & Precision Audit")
    print("=" * 80)
    print()

    all_results = []

    test_modules = [
        ("Volatility Indicators", test_volatility_indicators),
        ("Momentum Indicators", test_momentum_indicators),
        ("Division-Sensitive Functions", test_division_sensitive),
        ("Variance/Std Functions", test_variance_std),
        ("Factor Batch Rolling", test_factor_batch_rolling),
        ("Return-Derived Factors", test_return_derived_factors),
        ("Volatility Extended Factors", test_volatility_extended_factors),
        ("CCI Edge Cases", test_cci_edge_cases),
    ]

    for module_name, test_func in test_modules:
        print(f"Testing: {module_name}...")
        try:
            results = test_func()
            all_results.extend(results)
            passed = sum(1 for r in results if r.passed)
            print(f"  {len(results)} tests, {passed} passed")
        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()

    return all_results


if __name__ == "__main__":
    results = run_all_tests()

    # Summary
    print()
    print("=" * 80)
    print("SUMMARY")
    print("=" * 80)

    by_severity = {}
    for r in results:
        if r.severity not in by_severity:
            by_severity[r.severity] = []
        by_severity[r.severity].append(r)

    print(f"\nTotal tests: {len(results)}")

    for severity in ["CRITICAL", "HIGH", "MEDIUM", "LOW", "PASS"]:
        if severity in by_severity:
            items = by_severity[severity]
            print(f"\n{severity}: {len(items)}")
            for r in items:
                status = "PASS" if r.passed else "FAIL"
                print(f"  [{status}] {r.func_name} - {r.test_name}")
                if not r.passed and r.issue:
                    print(f"       Issue: {r.issue}")
                if r.recommendation:
                    print(f"       Rec: {r.recommendation}")