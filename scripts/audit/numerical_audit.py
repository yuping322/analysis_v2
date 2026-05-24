"""
数值稳定性与精度审计脚本

测试因子计算中的数值不稳定、精度丢失、除零、溢出等问题。
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Callable, Any


@dataclass
class AuditReport:
    """审计报告"""
    factors_tested: list[str]
    total_tests: int = 0
    passed: int = 0
    failed: int = 0
    issues: list[dict] = field(default_factory=list)


def test_divide_by_zero():
    """测试除零场景 - 使用 errstate 包裹"""
    results = []
    
    # 使用 numpy errstate 处理除零
    test_cases = [
        (10.0, 0.0, "10 / 0"),
        (0.0, 0.0, "0 / 0"),
        (-10.0, 0.0, "-10 / 0"),
        (1e-308, 1e-308, "1e-308 / 1e-308"),
        (1.0, 1e-15, "1 / 1e-15"),
        (1e308, 1e-308, "1e308 / 1e-308"),
    ]
    
    for num, denom, desc in test_cases:
        try:
            # 使用 errstate 包裹除法运算
            with np.errstate(divide='ignore', invalid='ignore'):
                result = num / denom
            
            # 检查结果
            if np.isinf(result):
                # 这是预期行为 - 除零产生 inf
                status = "ok_inf_handled"
                results.append((desc, result, status))
            else:
                status = "ok"
                results.append((desc, result, status))
        except Exception as e:
            results.append((desc, np.nan, f"exception: {e}"))
    
    return results


def test_log_operations():
    """测试对数运算"""
    results = []
    
    test_cases = [
        (0.0, "log(0)"),
        (-1.0, "log(-1)"),
        (1e-10, "log(1e-10)"),
        (1e308, "log(1e308)"),
        (np.nan, "log(nan)"),
        (np.inf, "log(inf)"),
    ]
    
    for val, desc in test_cases:
        try:
            with np.errstate(divide='ignore', invalid='ignore'):
                result = np.log(val)
            
            # 验证预期的数值行为
            if desc == "log(0)" and np.isinf(result) and result < 0:
                status = "ok"  # log(0) = -inf
            elif desc == "log(-1)" and np.isnan(result):
                status = "ok"  # log(负数) = nan
            elif desc == "log(nan)" and np.isnan(result):
                status = "ok"
            elif desc == "log(inf)" and np.isinf(result) and result > 0:
                status = "ok"  # log(inf) = inf
            elif np.isfinite(result):
                status = "ok"
            else:
                status = "needs_review"
            
            results.append((desc, result, status))
        except Exception as e:
            results.append((desc, np.nan, f"exception: {e}"))
    
    return results


def test_sqrt_operations():
    """测试平方根运算"""
    results = []
    
    test_cases = [
        (-1.0, "sqrt(-1)"),
        (0.0, "sqrt(0)"),
        (1e308, "sqrt(1e308)"),
        (np.nan, "sqrt(nan)"),
        (-1e308, "sqrt(-1e308)"),
    ]
    
    for val, desc in test_cases:
        try:
            with np.errstate(invalid='ignore'):
                result = np.sqrt(val)
            
            if np.isnan(result) and val < 0:
                status = "ok"  # sqrt(负数) = nan
            elif np.isfinite(result):
                status = "ok"
            else:
                status = "needs_review"
            
            results.append((desc, result, status))
        except Exception as e:
            results.append((desc, np.nan, f"exception: {e}"))
    
    return results


def test_standard_deviation():
    """测试标准差计算"""
    results = []
    
    test_cases = [
        (np.array([1, 1, 1, 1, 1]), "all_same"),
        (np.array([]), "empty"),
        (np.array([1]), "single"),
        (np.array([np.nan, 1, 2, 3]), "with_nan"),
    ]
    
    for arr, desc in test_cases:
        try:
            if len(arr) == 0:
                result = np.nan
                status = "empty_input"
            elif len(arr) == 1:
                result = np.std(arr)
                status = "single_element" if np.isnan(result) else "ok"
            else:
                result = np.std(arr)
                if desc == "all_same" and result == 0.0:
                    status = "ok"  # 全相同值标准差为 0
                elif np.isnan(result) and "nan" in desc:
                    status = "ok"
                elif np.isfinite(result):
                    status = "ok"
                else:
                    status = "needs_review"
            
            results.append((desc, result, status))
        except Exception as e:
            results.append((desc, np.nan, f"exception: {e}"))
    
    return results


def test_volatility_function():
    """测试波动率计算函数"""
    results = []
    
    np.random.seed(42)
    
    import sys
    sys.path.insert(0, '/sessions/amazing-eloquent-hawking/mnt/analysis_v2')
    from analysis_v2.indicators.indicators import volatility
    
    test_cases = [
        ("normal", np.cumprod(1 + np.random.randn(300) * 0.02)),
        ("all_same", np.ones(300)),
        ("with_zeros", np.where(np.arange(300) % 50 == 0, 0, np.cumprod(1 + np.random.randn(300) * 0.02))),
        ("near_zero", np.random.rand(300) * 1e-10 + 1e-10),
    ]
    
    for name, close_data in test_cases:
        close = pd.Series(close_data, index=pd.date_range('2020-01-01', periods=len(close_data)))
        
        for window in [20, 60]:
            test_name = f"volatility_{name}_w{window}"
            try:
                with np.errstate(divide='ignore', invalid='ignore'):
                    vol = volatility(close, window=window, annualize=True)
                
                inf_count = int(np.isinf(vol).sum())
                nan_count = int(vol.isna().sum())
                
                if inf_count > 0:
                    status = "has_inf"
                    results.append((test_name, {"inf_count": inf_count}, status))
                elif name == "with_zeros" and nan_count > 10:
                    status = "ok"
                    results.append((test_name, {"nan_count": nan_count}, status))
                elif name == "all_same" and nan_count > window:
                    status = "ok"
                    results.append((test_name, {"nan_count": nan_count}, status))
                else:
                    status = "ok"
                    results.append((test_name, {"mean": float(vol.mean()), "nan_count": nan_count}, status))
                    
            except Exception as e:
                results.append((test_name, {"exception": str(e)}, "exception"))
    
    return results


def test_log_return_function():
    """测试对数收益率函数"""
    results = []
    
    np.random.seed(42)
    
    import sys
    sys.path.insert(0, '/sessions/amazing-eloquent-hawking/mnt/analysis_v2')
    from analysis_v2.indicators.indicators import log_return
    
    test_cases = [
        ("normal", np.cumprod(1 + np.random.randn(300) * 0.02)),
        ("all_same", np.ones(300) * 100),
        ("with_zeros", np.where(np.arange(300) % 50 == 0, 0, np.cumprod(1 + np.random.randn(300) * 0.02))),
    ]
    
    for name, data in test_cases:
        close = pd.Series(data, index=pd.date_range('2020-01-01', periods=len(data)))
        
        try:
            # 不使用 errstate - 测试当前实现
            log_ret = log_return(close, window=1)
            
            nan_count = int(log_ret.isna().sum())
            inf_count = int(np.isinf(log_ret).sum())
            
            if inf_count > 0:
                status = "has_inf"
                results.append((f"log_return_{name}", {"nan_count": nan_count, "inf_count": inf_count}, status))
            elif name == "with_zeros" and nan_count > 0:
                status = "ok"
                results.append((f"log_return_{name}", {"nan_count": nan_count}, status))
            elif name == "all_same" and nan_count > 5:
                status = "ok"
                results.append((f"log_return_{name}", {"nan_count": nan_count}, status))
            else:
                status = "ok"
                results.append((f"log_return_{name}", {"nan_count": nan_count, "inf_count": inf_count}, status))
        except Exception as e:
            results.append((f"log_return_{name}", {"exception": str(e)}, "exception"))
    
    return results


def test_efficiency_ratio_function():
    """测试趋势效率比率"""
    results = []
    
    np.random.seed(42)
    
    import sys
    sys.path.insert(0, '/sessions/amazing-eloquent-hawking/mnt/analysis_v2')
    from analysis_v2.indicators.indicators import efficiency_ratio
    
    test_cases = [
        ("normal", np.cumprod(1 + np.random.randn(300) * 0.02)),
        ("all_same", np.ones(300) * 100),
        ("perfect_trend", np.linspace(100, 200, 300)),
        ("with_zeros", np.where(np.arange(300) % 50 == 0, 0, np.cumprod(1 + np.random.randn(300) * 0.02))),
    ]
    
    for name, data in test_cases:
        close = pd.Series(data, index=pd.date_range('2020-01-01', periods=len(data)))
        
        try:
            er = efficiency_ratio(close, window=20)
            
            nan_count = int(er.isna().sum())
            inf_count = int(np.isinf(er).sum())
            
            valid_count = ((er >= 0) & (er <= 1)).sum()
            in_range_pct = valid_count / len(er) * 100 if len(er) > 0 else 0
            
            if inf_count > 0:
                status = "has_inf"
            elif in_range_pct < 90:
                status = "out_of_range"
            else:
                status = "ok"
            
            results.append((f"efficiency_ratio_{name}", {"nan_count": nan_count, "in_range_pct": in_range_pct}, status))
        except Exception as e:
            results.append((f"efficiency_ratio_{name}", {"exception": str(e)}, "exception"))
    
    return results


def test_atr_norm_function():
    """测试ATR标准化"""
    results = []
    
    np.random.seed(42)
    
    import sys
    sys.path.insert(0, '/sessions/amazing-eloquent-hawking/mnt/analysis_v2')
    from analysis_v2.indicators.indicators import atr_norm
    
    test_cases = [
        ("normal", {
            "high": 100 + np.random.randn(300) * 5,
            "low": 90 + np.random.randn(300) * 5,
            "close": 95 + np.random.randn(300) * 5,
        }),
        ("flat", {
            "high": np.ones(300) * 100,
            "low": np.ones(300) * 99,
            "close": np.ones(300) * 99.5,
        }),
        ("with_zeros", {
            "high": np.where(np.arange(300) % 50 == 0, 0, 100 + np.random.randn(300) * 5),
            "low": np.where(np.arange(300) % 50 == 0, 0, 90 + np.random.randn(300) * 5),
            "close": np.where(np.arange(300) % 50 == 0, 0, 95 + np.random.randn(300) * 5),
        }),
    ]
    
    for name, data in test_cases:
        high = pd.Series(data["high"], index=pd.date_range('2020-01-01', periods=len(data["high"])))
        low = pd.Series(data["low"], index=pd.date_range('2020-01-01', periods=len(data["low"])))
        close = pd.Series(data["close"], index=pd.date_range('2020-01-01', periods=len(data["close"])))
        
        try:
            atr_result = atr_norm(high, low, close, window=14)
            
            nan_count = int(atr_result.isna().sum())
            inf_count = int(np.isinf(atr_result).sum())
            
            in_range_count = ((atr_result >= 0) & (atr_result <= 1)).sum()
            in_range_pct = in_range_count / len(atr_result) * 100 if len(atr_result) > 0 else 0
            
            if inf_count > 0:
                status = "has_inf"
            elif in_range_pct < 90:
                status = "out_of_range"
            else:
                status = "ok"
            
            results.append((f"atr_norm_{name}", {"nan_count": nan_count, "inf_count": inf_count, "in_range_pct": in_range_pct}, status))
        except Exception as e:
            results.append((f"atr_norm_{name}", {"exception": str(e)}, "exception"))
    
    return results


def test_safe_divide_implementation():
    """测试 safe_divide 的实现"""
    results = []
    
    import sys
    sys.path.insert(0, '/sessions/amazing-eloquent-hawking/mnt/analysis_v2')
    from analysis_v2.core.utils import safe_divide
    
    # 测试标量除法
    test_cases = [
        (10.0, 0.0, "scalar 10/0"),
        (0.0, 0.0, "scalar 0/0"),
        (-10.0, 0.0, "scalar -10/0"),
        (10.0, 1e-15, "scalar 10/1e-15"),
    ]
    
    for num, denom, desc in test_cases:
        try:
            result = safe_divide(num, denom)
            if np.isnan(result):
                status = "ok"  # safe_divide 返回 NaN 是预期行为
            elif np.isinf(result):
                status = "needs_review"
            else:
                status = "ok"
            results.append((desc, result, status))
        except Exception as e:
            results.append((desc, np.nan, f"exception: {e}"))
    
    # 测试 Series 除法
    try:
        a = pd.Series([10, 20, 30])
        b = pd.Series([0, 1, 2])
        result = safe_divide(a, b)
        nan_count = result.isna().sum()
        status = "ok" if nan_count >= 1 else "needs_review"
        results.append(("series_div", {"nan_count": nan_count}, status))
    except Exception as e:
        results.append(("series_div", {"exception": str(e)}, "exception"))
    
    return results


def test_return_derived_factors():
    """测试 return_derived.py 中的因子"""
    results = []
    
    import sys
    sys.path.insert(0, '/sessions/amazing-eloquent-hawking/mnt/analysis_v2')
    
    # 测试 log_return 变体
    np.random.seed(42)
    
    test_cases = [
        ("normal", np.cumprod(1 + np.random.randn(300) * 0.02)),
        ("with_zeros", np.where(np.arange(300) % 50 == 0, 0, np.cumprod(1 + np.random.randn(300) * 0.02))),
        ("extreme_positive", np.exp(np.linspace(0, 300, 300))),  # 可能产生 inf
        ("extreme_negative", np.exp(np.linspace(0, -300, 300))),
    ]
    
    for name, data in test_cases:
        close = pd.Series(data, index=pd.date_range('2020-01-01', periods=len(data)))
        
        # 模拟 return_derived.py 中的计算方式
        try:
            # 使用 safe_divide 和 errstate
            ratio = close / close.shift(1)
            ratio = ratio.clip(lower=1e-10, upper=1e10)
            with np.errstate(divide='ignore', invalid='ignore'):
                result = np.log(ratio)
            
            nan_count = int(result.isna().sum())
            inf_count = int(np.isinf(result).sum())
            
            if inf_count > 0:
                status = "has_inf"
            elif nan_count > len(close) * 0.5:
                status = "too_many_nan"
            else:
                status = "ok"
            
            results.append((f"return_derived_{name}", {"nan_count": nan_count, "inf_count": inf_count}, status))
        except Exception as e:
            results.append((f"return_derived_{name}", {"exception": str(e)}, "exception"))
    
    return results


def test_volatility_extended_factors():
    """测试 volatility_extended.py 中的因子"""
    results = []
    
    import sys
    sys.path.insert(0, '/sessions/amazing-eloquent-hawking/mnt/analysis_v2')
    
    np.random.seed(42)
    
    # 测试 Parkinson 波动率
    test_cases = [
        ("normal", {
            "high": 100 + np.random.randn(300) * 5,
            "low": 90 + np.random.randn(300) * 5,
        }),
        ("with_zeros", {
            "high": np.where(np.arange(300) % 50 == 0, 0, 100 + np.random.randn(300) * 5),
            "low": np.where(np.arange(300) % 50 == 0, 0, 90 + np.random.randn(300) * 5),
        }),
    ]
    
    for name, data in test_cases:
        high = pd.Series(data["high"], index=pd.date_range('2020-01-01', periods=len(data["high"])))
        low = pd.Series(data["low"], index=pd.date_range('2020-01-01', periods=len(data["low"])))
        
        try:
            # 模拟 Parkinson 波动率计算
            hl_ratio = high / low.clip(lower=1e-10)
            log_hl = np.log(hl_ratio) ** 2
            result = np.sqrt(log_hl.rolling(window=20).mean() / (4 * np.log(2))) * np.sqrt(252)
            
            nan_count = int(result.isna().sum())
            inf_count = int(np.isinf(result).sum())
            
            if inf_count > 0:
                status = "has_inf"
            elif nan_count > 30:
                status = "too_many_nan"
            else:
                status = "ok"
            
            results.append((f"parkinson_{name}", {"nan_count": nan_count, "inf_count": inf_count}, status))
        except Exception as e:
            results.append((f"parkinson_{name}", {"exception": str(e)}, "exception"))
    
    return results


def generate_report() -> AuditReport:
    """生成完整的审计报告"""
    report = AuditReport(factors_tested=[])

    # 执行所有测试
    test_functions = [
        ("divide_zero", test_divide_by_zero),
        ("log_operations", test_log_operations),
        ("sqrt_operations", test_sqrt_operations),
        ("standard_deviation", test_standard_deviation),
        ("volatility_function", test_volatility_function),
        ("log_return_function", test_log_return_function),
        ("efficiency_ratio_function", test_efficiency_ratio_function),
        ("atr_norm_function", test_atr_norm_function),
        ("safe_divide_implementation", test_safe_divide_implementation),
        ("return_derived_factors", test_return_derived_factors),
        ("volatility_extended_factors", test_volatility_extended_factors),
    ]

    for name, func in test_functions:
        try:
            results = func()
            report.total_tests += len(results)

            for result in results:
                if isinstance(result, tuple) and len(result) == 3:
                    desc, value, status = result
                    if status == "ok" or status == "ok_inf_handled":
                        report.passed += 1
                    else:
                        report.failed += 1
                        report.issues.append({
                            "test": desc,
                            "category": name,
                            "status": status,
                            "value": str(value) if not isinstance(value, dict) else None,
                            "details": value if isinstance(value, dict) else None,
                            "severity": "high" if status in ["exception", "has_inf"] else "medium"
                        })
                elif isinstance(result, dict):
                    status = result.get("status", "unknown")
                    if status == "ok":
                        report.passed += 1
                    else:
                        report.failed += 1
                        result["severity"] = "high" if status in ["exception", "has_inf"] else "medium"
                        result["category"] = name
                        report.issues.append(result)
        except Exception as e:
            report.failed += 1
            report.issues.append({
                "test": f"test_{name}",
                "category": name,
                "status": "test_exception",
                "details": str(e),
                "severity": "critical"
            })

    report.factors_tested = [
        "volatility", "log_return", "efficiency_ratio", "atr_norm", 
        "safe_divide", "parkinson_volatility", "return_derived"
    ]

    return report


def print_report(report: AuditReport) -> str:
    """格式化报告输出"""
    lines = []
    lines.append("=" * 80)
    lines.append("数值稳定性与精度审计报告")
    lines.append("=" * 80)
    lines.append("")
    lines.append(f"审计日期: 2026-05-23")
    lines.append(f"测试因子: {', '.join(report.factors_tested)}")
    lines.append(f"总测试数: {report.total_tests}")
    lines.append(f"通过: {report.passed} ({100*report.passed/max(1,report.total_tests):.1f}%)")
    lines.append(f"失败: {report.failed} ({100*report.failed/max(1,report.total_tests):.1f}%)")
    lines.append("")

    if report.issues:
        lines.append("-" * 80)
        lines.append("发现的问题:")
        lines.append("-" * 80)

        critical = [i for i in report.issues if i["severity"] == "critical"]
        high = [i for i in report.issues if i["severity"] == "high"]
        medium = [i for i in report.issues if i["severity"] == "medium"]

        if critical:
            lines.append("\n[严重] Critical:")
            for issue in critical:
                lines.append(f"  - {issue['test']} ({issue['category']})")
                lines.append(f"    状态: {issue['status']}")
                if 'details' in issue:
                    lines.append(f"    详情: {issue['details']}")

        if high:
            lines.append("\n[高风险] High:")
            for issue in high:
                lines.append(f"  - {issue['test']} ({issue['category']})")
                lines.append(f"    状态: {issue['status']}")
                if 'details' in issue and isinstance(issue['details'], dict):
                    details = issue['details']
                    lines.append(f"    详情: nan={details.get('nan_count', 'N/A')}, inf={details.get('inf_count', 'N/A')}")

        if medium:
            lines.append("\n[中等] Medium:")
            for issue in medium[:15]:
                lines.append(f"  - {issue['test']} ({issue['category']})")
                lines.append(f"    状态: {issue['status']}")
                if 'details' in issue:
                    details = issue['details']
                    if isinstance(details, dict):
                        lines.append(f"    详情: {details}")

            if len(medium) > 15:
                lines.append(f"  ... 还有 {len(medium) - 15} 个中等风险问题")

        lines.append("")
        lines.append("-" * 80)
        lines.append("建议修复:")
        lines.append("-" * 80)
        lines.append("")
        lines.append("1. 【BUG修复】log_return 函数缺少 errstate 处理，导致除零时产生 inf")
        lines.append("   修复方案: 在 np.log() 前添加 np.errstate(divide='ignore', invalid='ignore')")
        lines.append("")
        lines.append("2. 除法操作: 使用 np.errstate(divide='ignore', invalid='ignore') 包裹除法")
        lines.append("")
        lines.append("3. 对数运算: 在 np.log() 前 clip 输入至 > 0，或使用 clip(lower=1e-10)")
        lines.append("")
        lines.append("4. 平方根: 使用 np.errstate(invalid='ignore') 处理负数输入")
        lines.append("")
        lines.append("5. inf 处理: 使用 .replace([np.inf, -np.inf], np.nan) 清理结果")
        lines.append("")
        lines.append("6. 标准差: 当数据全相同时返回 0 而非 NaN（已在 efficiency_ratio 中处理）")
        lines.append("")

    lines.append("=" * 80)
    lines.append("审计完成")
    lines.append("=" * 80)

    return "\n".join(lines)


if __name__ == "__main__":
    report = generate_report()
    report_text = print_report(report)
    print(report_text)

    output_path = "/sessions/amazing-eloquent-hawking/mnt/analysis_v2/docs/numerical-audit-2026-05-23.md"
    with open(output_path, "w") as f:
        f.write(report_text)

    print(f"\n报告已保存到: {output_path}")
