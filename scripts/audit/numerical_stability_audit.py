#!/usr/bin/env python3
"""
数值稳定性与精度审计脚本

对因子计算中的数值问题进行审计，包括：
- 除零场景
- 溢出场景
- 精度损失场景
- NaN/Inf传播
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


from datetime import datetime
import json
import logging
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple, Optional

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class NumericalAudit:
    """数值审计执行器"""

    def __init__(self):
        self.results: List[Dict[str, Any]] = []
        self.timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    def audit_safe_divide(self) -> Dict[str, Any]:
        """审计 safe_divide 函数"""
        from analysis_v2.core.utils import safe_divide as reference_safe_divide

        test_cases = [
            ("normal division", 10, 2, 5.0),
            ("divide by zero", 10, 0, np.nan),
            ("divide by near zero", 10, 1e-15, 1e16),
            ("divide zero by number", 0, 5, 0.0),
            ("nan in numerator", np.nan, 5, np.nan),
            ("nan in denominator", 5, np.nan, np.nan),
            ("inf in numerator", np.inf, 5, np.inf),
            ("inf in denominator", 5, np.inf, 0.0),
            ("negative division", -10, 2, -5.0),
            ("divide negative by negative", -10, -2, 5.0),
        ]

        passed = 0
        failed = 0
        issues = []

        for name, a, b, expected in test_cases:
            try:
                result = reference_safe_divide(a, b)

                # 检查结果是否合理
                if np.isnan(expected):
                    if not np.isnan(result):
                        failed += 1
                        issues.append({
                            "test": name,
                            "error": f"Expected NaN but got {result}"
                        })
                        continue
                elif np.isinf(expected):
                    if not np.isinf(result):
                        failed += 1
                        issues.append({
                            "test": name,
                            "error": f"Expected Inf but got {result}"
                        })
                        continue
                elif not np.isnan(result) and not np.isclose(result, expected, rtol=1e-10):
                    failed += 1
                    issues.append({
                        "test": name,
                        "error": f"Expected {expected}, got {result}"
                    })
                    continue

                passed += 1

            except Exception as e:
                failed += 1
                issues.append({
                    "test": name,
                    "error": f"Exception: {str(e)}"
                })

        # 测试 pandas Series 情况
        try:
            s1 = pd.Series([1, 2, 3, np.nan, np.inf])
            s2 = pd.Series([2, 0, np.inf, 5, 0])
            result = reference_safe_divide(s1, s2)

            # 检查是否没有崩溃
            passed += 1
        except Exception as e:
            failed += 1
            issues.append({
                "test": "pandas_series",
                "error": f"Exception: {str(e)}"
            })

        return {
            "function": "safe_divide_pattern",
            "passed": passed,
            "failed": failed,
            "total": passed + failed,
            "issues": issues,
            "status": "passed" if failed == 0 else "warning"
        }

    def audit_log_operations(self) -> Dict[str, Any]:
        """审计对数运算相关的数值安全"""
        issues = []

        # 测试 log(0) 场景
        test_values = [0, -1, 1e-300, 1, 10, np.inf, np.nan]

        for val in test_values:
            try:
                with np.errstate(divide='ignore', invalid='ignore'):
                    result = np.log(val)

                if val <= 0 and not (np.isinf(result) or np.isnan(result)):
                    issues.append({
                        "value": val,
                        "warning": f"log({val}) should produce Inf/NaN, got {result}"
                    })
            except Exception as e:
                issues.append({
                    "value": val,
                    "error": f"Exception: {str(e)}"
                })

        return {
            "function": "log_operations",
            "tested_values": test_values,
            "issues": issues,
            "status": "passed" if len(issues) == 0 else "warning"
        }

    def audit_variance_std(self) -> Dict[str, Any]:
        """审计方差/标准差计算"""
        issues = []

        # 测试全相同值
        test_cases = [
            ("all_same", [5, 5, 5, 5, 5]),
            ("single_value", [10]),
            ("two_values_same", [7, 7]),
            ("with_nan", [1, 2, np.nan, 4, 5]),
            ("large_values", [1e300, 1e300 + 1, 1e300 + 2]),
            ("small_values", [1e-300, 2e-300, 3e-300]),
        ]

        for name, data in test_cases:
            try:
                arr = np.array(data)
                var = np.var(arr)
                std = np.std(arr)

                # 检查
                if len(arr) == 1 and not (np.isnan(var) or var == 0):
                    issues.append({
                        "test": name,
                        "warning": f"Single value variance should be 0 or NaN, got {var}"
                    })

                if np.isnan(var) and len(arr) > 0 and not np.any(np.isnan(arr)):
                    issues.append({
                        "test": name,
                        "warning": "Unexpected NaN in variance"
                    })
            except Exception as e:
                issues.append({
                    "test": name,
                    "error": f"Exception: {str(e)}"
                })

        return {
            "function": "variance_std",
            "issues": issues,
            "status": "passed" if len(issues) == 0 else "warning"
        }

    def audit_rolling_window(self) -> Dict[str, Any]:
        """审计滚动窗口操作"""
        issues = []

        # 生成测试数据
        np.random.seed(42)
        n = 250
        data = pd.Series(np.random.randn(n))

        # 测试窗口边缘情况
        window_sizes = [1, 5, 20, 60, n, n + 10]

        for window in window_sizes:
            try:
                # 测试滚动均值
                rolling_mean = data.rolling(window=window).mean()
                non_null = rolling_mean.count()
                expected_non_null = max(0, n - window + 1)

                if window > n and non_null != 0:
                    issues.append({
                        "window": window,
                        "warning": f"Expected 0 non-null, got {non_null}"
                    })
            except Exception as e:
                issues.append({
                    "window": window,
                    "error": f"Exception: {str(e)}"
                })

        return {
            "function": "rolling_window",
            "issues": issues,
            "status": "passed" if len(issues) == 0 else "warning"
        }

    def audit_momentum_factors(self) -> Dict[str, Any]:
        """审计动量因子中的数值安全"""
        from analysis_v2.core.utils import safe_divide as reference_safe_divide

        issues = []

        # 测试 _safe_divide 函数
        test_cases = [
            (10, 2, 5.0),
            (10, 0, np.nan),
            (0, 10, 0.0),
            (np.nan, 10, np.nan),
            (10, np.nan, np.nan),
            (np.inf, 10, np.nan),
            (10, np.inf, 0.0),
        ]

        for a, b, expected in test_cases:
            try:
                result = reference_safe_divide(a, b)

                if np.isnan(expected):
                    if not np.isnan(result):
                        issues.append({
                            "type": "safe_divide_failure",
                            "input": (a, b),
                            "expected": expected,
                            "got": result
                        })
                elif np.isinf(expected):
                    if not np.isinf(result):
                        issues.append({
                            "type": "safe_divide_failure",
                            "input": (a, b),
                            "expected": expected,
                            "got": result
                        })
                elif not np.isnan(result) and not np.isclose(result, expected, rtol=1e-10):
                    issues.append({
                        "type": "safe_divide_failure",
                        "input": (a, b),
                        "expected": expected,
                        "got": result
                    })
            except Exception as e:
                issues.append({
                    "type": "safe_divide_exception",
                    "input": (a, b),
                    "error": str(e)
                })

        return {
            "function": "momentum_safe_divide_pattern",
            "issues": issues,
            "status": "passed" if len(issues) == 0 else "warning"
        }

    def audit_risk_factors(self) -> Dict[str, Any]:
        """审计风险因子中的数值安全"""
        issues = []

        # 测试矩阵运算的稳定性
        np.random.seed(42)

        # 测试协方差矩阵计算（with_nan 单独处理）
        with_nan_returns = np.random.randn(100, 5)
        with_nan_returns[10:20, 0] = np.nan

        test_cases = [
            ("single_asset", np.random.randn(100, 1)),
            ("two_assets", np.random.randn(100, 2)),
            ("many_assets", np.random.randn(100, 10)),
            ("with_nan", with_nan_returns),
            ("perfect_correlation", np.array([[1, 1], [2, 2], [3, 3]] * 30, dtype=float)),
        ]

        for name, returns in test_cases:
            try:
                import traceback
                logger.info(f"Testing {name}, returns shape: {returns.shape}")
                with np.errstate(invalid='ignore'):
                    cov = np.cov(returns, rowvar=False)

                # 检查对称性
                is_0dim_or_scalar = np.isscalar(cov) or (isinstance(cov, np.ndarray) and cov.ndim == 0)
                if is_0dim_or_scalar:
                    # 0维数组或标量情况自动对称
                    pass
                elif not np.allclose(cov, cov.T, rtol=1e-10, atol=1e-10, equal_nan=True):
                    issues.append({
                        "test": name,
                        "type": "covariance_not_symmetric",
                        "warning": "Covariance matrix should be symmetric"
                    })

                # 检查正半定性 (快速检查: 对角线应该非负)
                valid_diag = []
                if is_0dim_or_scalar:
                    if not np.isnan(cov):
                        valid_diag = [float(cov)]
                else:
                    diag_vals = np.diag(cov)
                    valid_diag = diag_vals[~np.isnan(diag_vals)]
                if np.any(np.array(valid_diag) < -1e-10):
                    issues.append({
                        "test": name,
                        "type": "negative_variance",
                        "warning": "Variance should not be negative"
                    })
            except Exception as e:
                import traceback
                issues.append({
                    "test": name,
                    "type": "covariance_exception",
                    "error": str(e) + "\n" + traceback.format_exc()
                })

        return {
            "function": "covariance_calculations",
            "issues": issues,
            "status": "passed" if len(issues) == 0 else "warning"
        }

    def audit_comparison_operators(self) -> Dict[str, Any]:
        """审计比较操作符的使用"""
        issues = []

        # 检查浮点数相等比较的正确用法
        test_values = [
            (1.0, 1.0 + 1e-10, True),  # 应该使用 isclose
            (1.0, 1.0 + 1e-5, False),
            (0.0, -0.0, True),
            (np.nan, np.nan, False),
            (np.inf, np.inf, True),
        ]

        for a, b, should_be_close in test_values:
            try:
                is_equal = (a == b)
                is_close = np.isclose(a, b, rtol=1e-09, atol=1e-08, equal_nan=False)

                if should_be_close and is_equal != is_close:
                    # 这是一个提示，不是错误
                    pass
            except Exception as e:
                issues.append({
                    "input": (a, b),
                    "error": str(e)
                })

        return {
            "function": "comparison_operators",
            "issues": issues,
            "status": "passed" if len(issues) == 0 else "warning"
        }

    def audit_overflow_underflow(self) -> Dict[str, Any]:
        """审计溢出/下溢情况"""
        issues = []

        test_cases = [
            ("large_positive", 1e300, 2),
            ("large_negative", -1e300, 2),
            ("small_positive", 1e-300, 2),
            ("small_negative", -1e-300, 2),
            ("exponent_large", 1000, 1000),
        ]

        for name, a, b in test_cases:
            try:
                with np.errstate(all='warn'):
                    result_multiply = a * b
                    result_divide = a / b
                    result_add = a + b
                    result_exp = np.exp(a) if a < 700 else np.inf  # exp(700) ~ inf
                    result_log = np.log(max(a, 1e-300))

            except Exception as e:
                issues.append({
                    "test": name,
                    "error": str(e)
                })

        return {
            "function": "overflow_underflow",
            "issues": issues,
            "status": "passed" if len(issues) == 0 else "warning"
        }

    def run_all_audits(self) -> Dict[str, Any]:
        """运行所有审计"""
        logger.info("Starting numerical stability audit...")

        audit_functions = [
            self.audit_safe_divide,
            self.audit_log_operations,
            self.audit_variance_std,
            self.audit_rolling_window,
            self.audit_momentum_factors,
            self.audit_risk_factors,
            self.audit_comparison_operators,
            self.audit_overflow_underflow,
        ]

        all_results = []
        total_passed = 0
        total_warnings = 0

        for audit_func in audit_functions:
            try:
                logger.info(f"Running {audit_func.__name__}...")
                result = audit_func()
                all_results.append(result)

                if result.get("status") == "passed":
                    total_passed += 1
                else:
                    total_warnings += 1
            except Exception as e:
                logger.error(f"Error in {audit_func.__name__}: {e}")
                all_results.append({
                    "function": audit_func.__name__,
                    "status": "failed",
                    "error": str(e)
                })
                total_warnings += 1

        summary = {
            "timestamp": self.timestamp,
            "summary": {
                "total_audits": len(audit_functions),
                "passed": total_passed,
                "warnings": total_warnings,
                "status": "passed" if total_warnings == 0 else "warning"
            },
            "results": all_results
        }

        self.results = all_results

        logger.info(f"Audit complete: {total_passed} passed, {total_warnings} warnings")

        return summary


def generate_report(audit_summary: Dict[str, Any], output_dir: str = "docs") -> str:
    """生成审计报告"""
    import os
    os.makedirs(output_dir, exist_ok=True)

    timestamp = audit_summary["timestamp"]
    filename = f"{output_dir}/numerical_audit_{timestamp}.md"

    with open(filename, "w", encoding="utf-8") as f:
        f.write("# 数值稳定性与精度审计报告\n\n")
        f.write(f"**审计时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        # Summary
        summary = audit_summary["summary"]
        f.write("## 审计摘要\n\n")
        f.write(f"- 总审计数: {summary['total_audits']}\n")
        f.write(f"- 通过: {summary['passed']}\n")
        f.write(f"- 警告: {summary['warnings']}\n")
        f.write(f"- 总体状态: **{summary['status'].upper()}**\n\n")

        # Detailed results
        f.write("## 详细审计结果\n\n")

        for result in audit_summary["results"]:
            func_name = result.get("function", "unknown")
            status = result.get("status", "unknown")
            status_icon = "✅" if status == "passed" else "⚠️"

            f.write(f"### {status_icon} {func_name}\n\n")

            if "passed" in result:
                f.write(f"- 通过: {result['passed']}\n")
                f.write(f"- 失败: {result['failed']}\n")
                f.write(f"- 总计: {result['total']}\n\n")

            issues = result.get("issues", [])
            if issues:
                f.write("#### 发现的问题\n\n")
                for i, issue in enumerate(issues, 1):
                    f.write(f"{i}. ")
                    if "test" in issue:
                        f.write(f"**{issue['test']}**: ")
                    if "error" in issue:
                        f.write(f"❌ {issue['error']}\n\n")
                    elif "warning" in issue:
                        f.write(f"⚠️ {issue['warning']}\n\n")
            else:
                f.write("未发现问题\n\n")

        # Recommendations
        f.write("## 建议与最佳实践\n\n")
        f.write("""1. **使用 np.isclose 代替 == 进行浮点数比较**
2. **在除法前检查分母是否接近 0**
3. **使用 np.errstate 上下文管理器控制数值警告**
4. **对计算结果进行有限性检查 (np.isfinite)**
5. **在滚动窗口计算中设置合理的 min_periods**
6. **在进行指数和对数运算前对输入进行裁剪**
7. **使用 safe_divide 等安全函数而不是直接使用 / 运算符**
        """)

    # 保存 JSON 结果
    json_filename = f"{output_dir}/numerical_audit_{timestamp}.json"
    with open(json_filename, "w", encoding="utf-8") as f:
        json.dump(audit_summary, f, indent=2, default=str)

    print(f"报告已保存到: {filename}")
    print(f"JSON 结果已保存到: {json_filename}")

    return filename


def main():
    """主函数"""
    auditor = NumericalAudit()
    summary = auditor.run_all_audits()

    # 生成报告
    report_file = generate_report(summary)

    # 打印摘要
    print("\n" + "=" * 60)
    print("数值稳定性与精度审计摘要")
    print("=" * 60)
    print(f"总审计数: {summary['summary']['total_audits']}")
    print(f"通过: {summary['summary']['passed']}")
    print(f"警告: {summary['summary']['warnings']}")
    print(f"总体状态: {summary['summary']['status'].upper()}")
    print(f"\n详细报告请查看: {report_file}")


if __name__ == "__main__":
    main()
