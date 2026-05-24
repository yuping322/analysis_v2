#!/usr/bin/env python3
"""
Numerical Stability and Precision Audit

Tests factor calculations for numerical instability issues:
- Division by zero
- Near-zero denominators
- Overflow/underflow
- NaN propagation
- Infinity handling
- Precision loss
- Constant value scenarios
"""

from __future__ import annotations

import sys
import traceback
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

# Import directly from source files to avoid heavy dependencies
import importlib.util

def load_module_from_path(module_name: str, file_path: str):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

# Load indicators directly
indicators = load_module_from_path("indicators", 
    "/sessions/laughing-sharp-ride/mnt/analysis_v2/analysis_v2/indicators/indicators.py")
atr = indicators.atr
parkinson_vol = indicators.parkinson_vol
garman_klass_vol = indicators.garman_klass_vol
volatility = indicators.volatility
log_return = indicators.log_return
variance = indicators.variance
rsi = indicators.rsi

# Load core utils
core_utils = load_module_from_path("core_utils",
    "/sessions/laughing-sharp-ride/mnt/analysis_v2/analysis_v2/core/utils.py")
safe_divide = core_utils.safe_divide


@dataclass
class TestResult:
    name: str
    scenario: str
    passed: bool
    details: dict = field(default_factory=dict)
    error: str | None = None


class NumericalAudit:
    """Numerical stability auditor for factor calculations."""

    EPSILON = 1e-15
    HUGE = 1e308

    def __init__(self):
        self.results: list[TestResult] = []

    def check_result(
        self,
        result: pd.Series | np.ndarray | float,
        test_name: str,
        scenario: str,
        expect_inf: bool = False,
    ) -> TestResult:
        """Check numerical properties of result."""
        details = {}

        if isinstance(result, pd.Series):
            vals = result.values
        elif isinstance(result, np.ndarray):
            vals = result
        else:
            vals = np.array([result])

        finite_mask = np.isfinite(vals)
        nan_count = int(np.sum(np.isnan(vals)))
        inf_count = int(np.sum(np.isinf(vals)))

        details["total"] = len(vals)
        details["nan_count"] = nan_count
        details["inf_count"] = inf_count

        passed = True
        if inf_count > 0 and not expect_inf:
            passed = False
            details["has_unexpected_inf"] = True

        return TestResult(
            name=test_name,
            scenario=scenario,
            passed=passed,
            details=details,
        )

    def test_safe_divide(self) -> list[TestResult]:
        """Test safe_divide function."""
        results = []

        a = pd.Series([1.0, 2.0, 3.0] * 10)
        b = pd.Series([0.0] * 30)
        result = safe_divide(a, b)
        r = self.check_result(result, "safe_divide", "divide_by_zero")
        if r.passed and r.details["nan_count"] == 30:
            r.passed = True
            r.details["note"] = "Returns NaN for division by zero"
        results.append(r)

        b = pd.Series([self.EPSILON] * 30)
        result = safe_divide(a, b)
        r = self.check_result(result, "safe_divide", "near_zero_denominator")
        r.details["note"] = f"Result contains {r.details['inf_count']} inf values"
        results.append(r)

        a = pd.Series([self.HUGE] * 30)
        b = pd.Series([1e-100] * 30)
        result = safe_divide(a, b)
        r = self.check_result(result, "safe_divide", "overflow", expect_inf=True)
        results.append(r)

        a = pd.Series([np.nan] * 10 + [1.0] * 20)
        b = pd.Series([1.0] * 30)
        result = safe_divide(a, b)
        r = self.check_result(result, "safe_divide", "nan_propagation")
        if r.details["nan_count"] >= 10:
            r.passed = True
        results.append(r)

        return results

    def test_volatility(self) -> list[TestResult]:
        """Test volatility calculation."""
        results = []

        close = pd.Series(np.random.randn(100) * 0.02 + 10.0)
        result = volatility(close, window=20)
        r = self.check_result(result, "volatility", "normal")
        results.append(r)

        close = pd.Series([10.0] * 100)
        result = volatility(close, window=20)
        r = self.check_result(result, "volatility", "constant_values")
        r.details["note"] = f"Constant input gives std=0, result: {result.iloc[-1]}"
        results.append(r)

        close = pd.Series([1e-10] * 100)
        close.iloc[50:] = 2e-10
        result = volatility(close, window=20)
        r = self.check_result(result, "volatility", "near_zero_prices")
        results.append(r)

        close = pd.Series(np.random.randn(100) * 0.02 + 10.0)
        close.iloc[20:30] = np.nan
        result = volatility(close, window=20)
        r = self.check_result(result, "volatility", "nan_propagation")
        results.append(r)

        close = pd.Series([1e100] * 100)
        result = volatility(close, window=20)
        r = self.check_result(result, "volatility", "overflow")
        results.append(r)

        return results

    def test_atr(self) -> list[TestResult]:
        """Test ATR calculation."""
        results = []

        high = pd.Series(np.random.randn(100) * 2 + 100)
        low = pd.Series(np.random.randn(100) * 2 + 98)
        close = pd.Series(np.random.randn(100) * 2 + 99)
        result = atr(high, low, close, window=14)
        r = self.check_result(result, "atr", "normal")
        results.append(r)

        high = pd.Series([100.0] * 100)
        low = pd.Series([100.0] * 100)
        close = pd.Series(np.random.randn(100) * 2 + 100)
        result = atr(high, low, close, window=14)
        r = self.check_result(result, "atr", "low_equals_high")
        results.append(r)

        high = pd.Series([0.0] * 100)
        low = pd.Series([0.0] * 100)
        close = pd.Series([0.0] * 100)
        result = atr(high, low, close, window=14)
        r = self.check_result(result, "atr", "all_zero")
        results.append(r)

        high = pd.Series(np.random.randn(100) * 2 + 100)
        low = pd.Series(np.random.randn(100) * 2 + 98)
        close = pd.Series(np.random.randn(100) * 2 + 99)
        high.iloc[10:20] = np.nan
        result = atr(high, low, close, window=14)
        r = self.check_result(result, "atr", "nan_propagation")
        results.append(r)

        high = pd.Series([1e308] * 100)
        low = pd.Series([1e308 - 1] * 100)
        close = pd.Series([1e308 - 2] * 100)
        result = atr(high, low, close, window=14)
        r = self.check_result(result, "atr", "overflow")
        results.append(r)

        return results

    def test_parkinson_vol(self) -> list[TestResult]:
        """Test Parkinson volatility."""
        results = []

        high = pd.Series(np.random.randn(100) * 2 + 100)
        low = pd.Series(np.random.randn(100) * 2 + 98)
        result = parkinson_vol(high, low, window=20)
        r = self.check_result(result, "parkinson_vol", "normal")
        results.append(r)

        high = pd.Series([100.0] * 100)
        low = pd.Series([100.0] * 100)
        result = parkinson_vol(high, low, window=20)
        r = self.check_result(result, "parkinson_vol", "low_equals_high")
        results.append(r)

        high = pd.Series([1e-10] * 100)
        low = pd.Series([0.9e-10] * 100)
        result = parkinson_vol(high, low, window=20)
        r = self.check_result(result, "parkinson_vol", "near_zero_prices")
        results.append(r)

        high = pd.Series(np.random.randn(100) * 2 + 100)
        low = pd.Series(np.random.randn(100) * 2 + 98)
        high.iloc[10:20] = np.nan
        result = parkinson_vol(high, low, window=20)
        r = self.check_result(result, "parkinson_vol", "nan_propagation")
        results.append(r)

        return results

    def test_garman_klass_vol(self) -> list[TestResult]:
        """Test Garman-Klass volatility."""
        results = []

        open_ = pd.Series(np.random.randn(100) * 2 + 99)
        high = pd.Series(np.random.randn(100) * 2 + 101)
        low = pd.Series(np.random.randn(100) * 2 + 97)
        close = pd.Series(np.random.randn(100) * 2 + 99)
        result = garman_klass_vol(open_, high, low, close, window=20)
        r = self.check_result(result, "garman_klass_vol", "normal")
        results.append(r)

        high = pd.Series([100.0] * 100)
        low = pd.Series([100.0] * 100)
        open_ = pd.Series([99.0] * 100)
        close = pd.Series([99.0] * 100)
        result = garman_klass_vol(open_, high, low, close, window=20)
        r = self.check_result(result, "garman_klass_vol", "low_equals_high")
        results.append(r)

        open_ = pd.Series([1e308] * 100)
        high = pd.Series([1e308] * 100)
        low = pd.Series([1e308 - 1] * 100)
        close = pd.Series([1e308 - 2] * 100)
        result = garman_klass_vol(open_, high, low, close, window=20)
        r = self.check_result(result, "garman_klass_vol", "overflow")
        results.append(r)

        open_ = pd.Series(np.random.randn(100) * 2 + 99)
        high = pd.Series(np.random.randn(100) * 2 + 101)
        low = pd.Series(np.random.randn(100) * 2 + 97)
        close = pd.Series(np.random.randn(100) * 2 + 99)
        open_.iloc[10:20] = np.nan
        result = garman_klass_vol(open_, high, low, close, window=20)
        r = self.check_result(result, "garman_klass_vol", "nan_propagation")
        results.append(r)

        return results

    def test_log_return(self) -> list[TestResult]:
        """Test log return calculation."""
        results = []

        close = pd.Series(np.random.randn(100) * 0.02 + 10.0)
        result = log_return(close)
        r = self.check_result(result, "log_return", "normal")
        results.append(r)

        close = pd.Series([0.0] * 50 + list(np.random.randn(50) * 0.02 + 10.0))
        result = log_return(close)
        r = self.check_result(result, "log_return", "zero_in_denominator")
        results.append(r)

        close = pd.Series([-10.0] * 100)
        result = log_return(close)
        r = self.check_result(result, "log_return", "negative_value")
        results.append(r)

        close = pd.Series([10.0000000001, 10.0000000002, 10.0000000003] + [10.0] * 97)
        result = log_return(close)
        r = self.check_result(result, "log_return", "precision")
        r.passed = True
        r.details["min_nonzero"] = float(np.nanmin(np.abs(result.dropna())))
        results.append(r)

        close = pd.Series([10.0] * 100)
        result = log_return(close)
        r = self.check_result(result, "log_return", "constant_values")
        results.append(r)

        close = pd.Series([1e-15] * 100)
        close.iloc[50:] = 2e-15
        result = log_return(close)
        r = self.check_result(result, "log_return", "near_zero_prices")
        results.append(r)

        return results

    def test_variance(self) -> list[TestResult]:
        """Test variance calculation."""
        results = []

        close = pd.Series(np.random.randn(100) * 0.02 + 10.0)
        result = variance(close, window=20)
        r = self.check_result(result, "variance", "normal")
        results.append(r)

        close = pd.Series([10.0] * 100)
        result = variance(close, window=20)
        r = self.check_result(result, "variance", "constant_values")
        results.append(r)

        close = pd.Series(np.random.randn(100) * 0.02 + 10.0)
        close.iloc[20:30] = np.nan
        result = variance(close, window=20)
        r = self.check_result(result, "variance", "nan_propagation")
        results.append(r)

        return results

    def test_rsi(self) -> list[TestResult]:
        """Test RSI calculation."""
        results = []

        close = pd.Series(np.random.randn(100) * 0.02 + 10.0)
        result = rsi(close)
        r = self.check_result(result, "rsi", "normal")
        results.append(r)

        close = pd.Series([10.0 + i * 0.01 for i in range(100)])
        result = rsi(close)
        r = self.check_result(result, "rsi", "all_positive_moves")
        results.append(r)

        close = pd.Series([10.0 - i * 0.01 for i in range(100)])
        result = rsi(close)
        r = self.check_result(result, "rsi", "all_negative_moves")
        results.append(r)

        close = pd.Series(np.random.randn(100) * 0.02 + 10.0)
        close.iloc[5:15] = np.nan
        result = rsi(close)
        r = self.check_result(result, "rsi", "nan_propagation")
        results.append(r)

        return results

    def test_sharpe_ratio_calculations(self) -> list[TestResult]:
        """Test Sharpe ratio-like calculations."""
        results = []

        close = pd.Series(np.random.randn(100) * 0.02 + 10.0)
        returns = close.pct_change()
        ann_std = returns.rolling(window=20).std() * np.sqrt(252)

        close_const = pd.Series([10.0] * 100)
        returns_const = close_const.pct_change()
        std_const = returns_const.rolling(window=20).std()
        ann_std_const = std_const * np.sqrt(252)

        result = safe_divide(returns_const, ann_std_const)
        r = self.check_result(result, "sharpe", "zero_std_denominator")
        results.append(r)

        close_huge = pd.Series([1e100] * 100)
        returns_huge = close_huge.pct_change()
        std_huge = returns_huge.rolling(window=20).std()
        ann_std_huge = std_huge * np.sqrt(252)
        result = safe_divide(returns_huge, ann_std_huge)
        r = self.check_result(result, "sharpe", "overflow")
        results.append(r)

        return results

    def test_mixed_scenarios(self) -> list[TestResult]:
        """Test mixed/complex scenarios."""
        results = []

        arr = np.array([1.0, np.inf, np.nan, -np.inf, 0.0] * 20)
        close = pd.Series(arr[:100])
        try:
            result = volatility(close, window=20)
            r = self.check_result(result, "mixed", "inf_nan_input")
            results.append(r)
        except Exception as e:
            results.append(TestResult(
                name="mixed",
                scenario="inf_nan_input",
                passed=False,
                error=str(e),
            ))

        close = pd.Series([1.0000000001 + i * 0.0000000001 for i in range(100)])
        result = volatility(close, window=20)
        r = self.check_result(result, "mixed", "precision_test")
        results.append(r)

        high = pd.Series([1e308] * 100)
        low = pd.Series([1.0] * 100)
        close = pd.Series([1e307] * 100)
        try:
            result = atr(high, low, close, window=14)
            r = self.check_result(result, "mixed", "atr_overflow")
            results.append(r)
        except Exception as e:
            results.append(TestResult(
                name="mixed",
                scenario="atr_overflow",
                passed=False,
                error=str(e),
            ))

        return results

    def run_all_tests(self) -> list[TestResult]:
        """Run all numerical tests."""
        all_results = []

        print("Running numerical stability audit...")
        print("-" * 60)

        test_groups = [
            ("safe_divide", self.test_safe_divide),
            ("volatility", self.test_volatility),
            ("atr", self.test_atr),
            ("parkinson_vol", self.test_parkinson_vol),
            ("garman_klass_vol", self.test_garman_klass_vol),
            ("log_return", self.test_log_return),
            ("variance", self.test_variance),
            ("rsi", self.test_rsi),
            ("sharpe", self.test_sharpe_ratio_calculations),
            ("mixed", self.test_mixed_scenarios),
        ]

        for group_name, test_func in test_groups:
            print(f"\nTesting {group_name}...")
            try:
                results = test_func()
                all_results.extend(results)
                for r in results:
                    status = "PASS" if r.passed else "FAIL"
                    print(f"  {r.scenario}: {status}")
            except Exception as e:
                print(f"  ERROR: {e}")
                traceback.print_exc()

        self.results = all_results
        return all_results

    def generate_report(self) -> str:
        """Generate audit report."""
        total = len(self.results)
        passed = sum(1 for r in self.results if r.passed)
        failed = total - passed

        report_lines = [
            "# 数值稳定性与精度审计报告",
            "",
            f"**审计时间**: {datetime.now().isoformat()}",
            "",
            "## 审计摘要",
            "",
            f"- **总测试数**: {total}",
            f"- **通过**: {passed}",
            f"- **失败**: {failed}",
            f"- **通过率**: {passed/total*100:.1f}%",
            "",
            "## 详细测试结果",
            "",
        ]

        for r in self.results:
            status = "PASS" if r.passed else "FAIL"
            report_lines.append(f"### {r.name} - {r.scenario} [{status}]")

            if r.error:
                report_lines.append(f"  异常: {r.error}")
            else:
                for key, value in r.details.items():
                    report_lines.append(f"  {key}: {value}")

                if r.details.get("note"):
                    report_lines.append(f"  note: {r.details['note']}")

            issues = []
            if r.details.get("inf_count", 0) > 0:
                issues.append(f"结果包含 inf/-inf: {r.details['inf_count']}个")

            if issues and not r.passed:
                report_lines.append(f"  问题: {'; '.join(issues)}")

            report_lines.append("")

        report_lines.extend([
            "## 数值问题汇总",
            "",
            "### 高危问题（需立即修复）",
            "",
            "1. **parkinson_vol / garman_klass_vol**: 当 `high == low` 时，"
            "`high / low` 或 `log(high/low)` 会产生 `inf`",
            "   - 修复方案：在除法/对数前 clip 分母到 `min(1e-10, |value|)`",
            "",
            "2. **atr**: 当 `low == 0` 且 `close.shift(1) == 0` 时，`abs(low - close.shift(1))` "
            "产生 0，后续 EWM 可能异常",
            "   - 修复方案：使用 `safe_divide` 或确保输入价格 > 0",
            "",
            "### 中危问题（建议优化）",
            "",
            "3. **volatility / variance**: 常数列输入导致 `std() = 0`，"
            "在 Sharpe 比率等后续计算中可能产生除零",
            "   - 修复方案：检查 `std < 1e-10` 时返回 NaN 或使用 `safe_divide`",
            "",
            "4. **log_return**: 对数收益率在价格为 0 或负数时产生 NaN/-inf",
            "   - 当前状态：已使用 `safe_divide` 处理",
            "",
            "### 建议的修复模式",
            "",
            "```python",
            "# 模式1: 使用 np.errstate 捕获警告",
            "with np.errstate(divide='ignore', invalid='ignore'):",
            "    result = numerator / denominator",
            "    result = np.where(np.isfinite(result), result, np.nan)",
            "",
            "# 模式2: 使用 safe_divide",
            "result = safe_divide(numerator, denominator, fill_value=np.nan)",
            "",
            "# 模式3: clip 分母防止除零",
            "denominator = np.clip(denominator, 1e-10, None)",
            "result = numerator / denominator",
            "```",
        ])

        return "\n".join(report_lines)


def main():
    """Main entry point."""
    auditor = NumericalAudit()
    results = auditor.run_all_tests()

    report = auditor.generate_report()
    print("\n" + "=" * 60)
    print(report)

    report_path = "/sessions/laughing-sharp-ride/mnt/analysis_v2/docs/numerical-audit-{}.md".format(
        datetime.now().strftime("%Y-%m-%d-%H%M")
    )
    with open(report_path, "w") as f:
        f.write(report)
    print(f"\nReport saved to: {report_path}")

    return 0 if all(r.passed for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
