
#!/usr/bin/env python3
"""Numerical stability and precision audit script for selected factors."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


import os
import sys
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional

import numpy as np
import pandas as pd

# Add repository root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from analysis_v2.factors.base import FactorRegistry
from analysis_v2.data.mock_adapter import MockDataSource


class MockFactorTester:
    """Test factor compute methods with various edge cases using mock data."""

    def __init__(self):
        self.data_source = MockDataSource()
        self.factors_to_test = [
            "volatility_20", "parkinson_vol_20", "garman_klass_vol_20",
            "sharpe_ratio_20", "atr_norm", "downside_risk", "var_95_20"
        ]
        self.test_results = []

    def create_mock_data(self, scenario: str) -> pd.DataFrame:
        """Create mock OHLCV data for testing specific scenarios."""
        dates = pd.date_range(start="2024-01-01", periods=250, freq="D")
        np.random.seed(42)

        if scenario == "zeros":
            # All values are zero
            close = np.zeros(len(dates)) + 10.0  # Avoid zero for returns
            open_ = close
            high = close
            low = close
            volume = np.zeros(len(dates))
        elif scenario == "constant":
            # Constant price
            base_price = 100.0
            close = np.full(len(dates), base_price)
            open_ = close
            high = close
            low = close
            volume = np.full(len(dates), 1e6)
        elif scenario == "small_values":
            # Prices very close to each other
            base_price = 100.0
            noise = np.random.normal(0, 1e-10, len(dates))
            close = base_price + np.cumsum(noise)
            open_ = close
            high = close
            low = close
            volume = np.full(len(dates), 1e6)
        elif scenario == "large_values":
            # Very large values
            base_price = 1e10
            returns = np.random.normal(0, 0.01, len(dates))
            close = base_price * (1 + returns).cumprod()
            open_ = close * 0.99
            high = close * 1.01
            low = close * 0.99
            volume = np.full(len(dates), 1e12)
        elif scenario == "nan_inject":
            # With NaNs
            base_price = 100.0
            returns = np.random.normal(0, 0.01, len(dates))
            close = base_price * (1 + returns).cumprod()
            # Inject NaNs
            inject_idx = np.random.choice(len(dates), 20, replace=False)
            close[inject_idx] = np.nan
            open_ = close
            high = close
            low = close
            volume = np.full(len(dates), 1e6)
        elif scenario == "inf_inject":
            # With infinite values
            base_price = 100.0
            returns = np.random.normal(0, 0.01, len(dates))
            close = base_price * (1 + returns).cumprod()
            close[50] = np.inf
            close[100] = -np.inf
            open_ = close
            high = close
            low = close
            volume = np.full(len(dates), 1e6)
        else:  # normal
            # Normal random prices
            base_price = 100.0
            returns = np.random.normal(0, 0.01, len(dates))
            close = base_price * (1 + returns).cumprod()
            open_ = close * 0.99
            high = close * 1.01
            low = close * 0.99
            volume = np.random.randint(1e5, 1e6, len(dates))

        df = pd.DataFrame({
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume
        }, index=dates)

        return df

    def test_factor(self, factor_name: str, scenario: str) -> Dict[str, Any]:
        """Test a single factor against a specific scenario."""
        factor_cls = FactorRegistry.get(factor_name)
        if not factor_cls:
            return {"factor": factor_name, "scenario": scenario, "error": "Factor not registered"}

        factor = factor_cls(data_source=self.data_source)

        # Override data source for the factor temporarily
        original_get_stock_daily = self.data_source.get_stock_daily

        def mock_get_stock_daily(symbol, end_date=None, count=None, adjust=None):
            return self.create_mock_data(scenario).head(count) if count else self.create_mock_data(scenario)

        self.data_source.get_stock_daily = mock_get_stock_daily

        try:
            # Compute factor values
            result = factor.compute("TEST", count=100)

            # Check result properties
            has_nan = result.isna().any()
            has_inf = np.isinf(result).any()
            has_error = False
            error_msg = None

            # Check if any invalid values are present
            if has_inf:
                has_error = True
                error_msg = "Infinite values present in result"

            return {
                "factor": factor_name,
                "scenario": scenario,
                "success": True,
                "has_nan": has_nan,
                "has_inf": has_inf,
                "has_error": has_error,
                "error_msg": error_msg,
                "result_length": len(result),
                "min": result.min() if not result.empty else None,
                "max": result.max() if not result.empty else None
            }

        except Exception as e:
            return {
                "factor": factor_name,
                "scenario": scenario,
                "success": False,
                "exception": str(type(e).__name__),
                "exception_msg": str(e)
            }

        finally:
            # Restore original method
            self.data_source.get_stock_daily = original_get_stock_daily

    def run_all_tests(self) -> None:
        """Run all tests on all selected factors against all scenarios."""
        scenarios = ["normal", "zeros", "constant", "small_values", "large_values", "nan_inject", "inf_inject"]

        for factor_name in self.factors_to_test:
            for scenario in scenarios:
                print(f"Testing {factor_name} against {scenario}...")
                test_result = self.test_factor(factor_name, scenario)
                self.test_results.append(test_result)
                print(f"  Result: {'Pass' if test_result.get('success') else 'Fail'} - {test_result.get('exception_msg', test_result.get('error_msg', ''))}")

        # Also add momentum
        print("Testing momentum...")
        momentum_result = self.test_momentum()
        self.test_results.append(momentum_result)
        print(f"  Result: {'Pass' if momentum_result.get('success') else 'Fail'}")


    def test_momentum(self) -> Dict[str, Any]:
        """Test momentum factor separately."""
        from analysis_v2.factors.momentum import Momentum121Factor
        factor = Momentum121Factor(data_source=self.data_source)

        original_get_stock_daily = self.data_source.get_stock_daily

        def mock_get_stock_daily(symbol, end_date=None, count=None, adjust=None, start_date=None):
            return self.create_mock_data("normal").head(count) if count else self.create_mock_data("normal")

        self.data_source.get_stock_daily = mock_get_stock_daily

        try:
            result = factor.compute("TEST", count=100)
            has_nan = result.isna().any()
            has_inf = np.isinf(result).any()
            return {
                "factor": "momentum",
                "scenario": "normal",
                "success": True,
                "has_nan": has_nan,
                "has_inf": has_inf,
                "result_length": len(result)
            }
        except Exception as e:
            return {
                "factor": "momentum",
                "scenario": "normal",
                "success": False,
                "exception": str(type(e).__name__),
                "exception_msg": str(e)
            }
        finally:
            self.data_source.get_stock_daily = original_get_stock_daily


def generate_report(results: List[Dict[str, Any]]) -> str:
    """Generate a markdown report from the test results."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    report_lines = [
        "# Numerical Stability and Precision Audit Report",
        f"**Date & Time**: {timestamp}",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "|--------|-------|",
        f"| Total Tests | {len(results)} |",
        f"| Passed Tests | {sum(1 for r in results if r.get('success'))} |",
        f"| Failed Tests | {sum(1 for r in results if not r.get('success'))} |",
        "",
        "## Detailed Test Results",
        "",
    ]

    for result in results:
        report_lines.append(f"### {result.get('factor')} - {result.get('scenario')}")
        report_lines.append("")
        if result.get("success"):
            report_lines.append("- Status: Pass")
            report_lines.append(f"- Contains NaN: {'Yes' if result.get('has_nan') else 'No'}")
            report_lines.append(f"- Contains Infinite: {'Yes' if result.get('has_inf') else 'No'}")
            if result.get("has_error"):
                report_lines.append(f"- Error: {result.get('error_msg')}")
            if "min" in result:
                report_lines.append(f"- Min value: {result.get('min'):.6f}")
                report_lines.append(f"- Max value: {result.get('max'):.6f}")
        else:
            report_lines.append("- Status: Fail")
            report_lines.append(f"- Exception: {result.get('exception')}")
            report_lines.append(f"- Message: {result.get('exception_msg')}")
        report_lines.append("")

    # Add findings summary
    report_lines.append("## Key Findings")
    report_lines.append("")
    failures = [r for r in results if not r.get('success')]
    if failures:
        report_lines.append("### Failures")
        for f in failures:
            report_lines.append(f"- **{f.get('factor')}** ({f.get('scenario')}): {f.get('exception')}")
    else:
        report_lines.append("All tests passed!")

    return "\n".join(report_lines)


def main():
    print("Starting numerical audit...")
    tester = MockFactorTester()
    tester.run_all_tests()
    print("\nGenerating report...")
    report = generate_report(tester.test_results)

    # Save to docs folder
    docs_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "docs")
    os.makedirs(docs_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d-%H%M")
    report_path = os.path.join(docs_dir, f"numerical-audit-{timestamp}.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"Report saved to {report_path}")
    print("\nReport preview:\n")
    print(report)


if __name__ == "__main__":
    main()

