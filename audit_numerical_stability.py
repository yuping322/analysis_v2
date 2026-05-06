DEPRECATION WARNING
This script has been migrated to the CLI.
Use instead: analysis-v2 factor validate/analysis-v2 factor compute
Original script content preserved at: scripts/validate/ or scripts/factor/

#!/usr/bin/env python3
"""
数值稳定性与精度审计 - 简化版本
不需要额外依赖
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Any
from datetime import datetime
import os


def safe_divide(a, b):
    """简单的安全除法实现"""
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        result = np.divide(a, b, out=np.full_like(a, np.nan), where=(b != 0))
        result[(np.abs(b) < 1e-12) & (np.isfinite(b))] = np.nan
        return result
    else:
        if b == 0 or abs(b) < 1e-12:
            return np.nan
        return a / b


def test_safe_divide() -> Dict[str, Any]:
    """测试 safe_divide 函数"""
    results = {
        "name": "safe_divide",
        "status": "pass",
        "issues": [],
        "details": []
    }

    # 测试除零
    try:
        a = np.array([1.0, 2.0, 3.0])
        b = np.array([0.0, 1e-13, 2.0])
        res = safe_divide(a, b)
        results["details"].append(f"除零测试: {res}")
        if np.isnan(res[0]) and np.isnan(res[1]):
            results["details"].append("  ✓ 近零值正确处理为 NaN")
        else:
            results["status"] = "fail"
            results["issues"].append("除零/近零值未正确处理")
    except Exception as e:
        results["status"] = "fail"
        results["issues"].append(f"除零测试抛出异常: {e}")

    # 测试无穷值
    try:
        a = np.array([np.inf, -np.inf, 1.0])
        b = np.array([1.0, 1.0, np.inf])
        res = safe_divide(a, b)
        results["details"].append(f"无穷值测试: {res}")
    except Exception as e:
        results["status"] = "fail"
        results["issues"].append(f"无穷值测试抛出异常: {e}")

    return results


def test_volatility_functions() -> List[Dict[str, Any]]:
    """测试波动率相关的计算逻辑"""
    all_results = []

    # 测试场景：全相同值（标准差为 0）
    test_name = "全相同值（标准差为0）"
    results = {"name": test_name, "status": "pass", "issues": [], "details": []}
    try:
        prices = pd.Series([100.0]*100)
        returns = prices.pct_change(fill_method=None).dropna()
        std = returns.rolling(20).std()
        results["details"].append(f"滚动标准差: {std.unique()}")
    except Exception as e:
        results["status"] = "fail"
        results["issues"].append(f"测试抛出异常: {e}")
    all_results.append(results)

    # 测试场景：NaN 传播
    test_name = "NaN 传播"
    results = {"name": test_name, "status": "pass", "issues": [], "details": []}
    try:
        prices = pd.Series([100.0, 101.0, np.nan, 103.0, 102.0, 105.0] * 20)
        returns = prices.pct_change(fill_method=None)
        std = returns.rolling(20).std()
        results["details"].append(f"含 NaN 的滚动标准差: {std.isna().sum()} 个 NaN")
    except Exception as e:
        results["status"] = "fail"
        results["issues"].append(f"测试抛出异常: {e}")
    all_results.append(results)

    # 测试场景：大值溢出
    test_name = "大值溢出"
    results = {"name": test_name, "status": "pass", "issues": [], "details": []}
    try:
        prices = pd.Series([1e300, 1.1e300, 1.05e300, 0.95e300] * 30)
        returns = prices.pct_change(fill_method=None).dropna()
        # 检查是否有 inf/-inf
        if np.isfinite(returns).all():
            results["details"].append("  ✓ 大值收益率计算保持有限值")
        else:
            results["status"] = "warn"
            results["issues"].append("大值计算产生无穷值")
        # 测试波动率计算
        vol = returns.rolling(20).std() * np.sqrt(252)
        results["details"].append(f"大值波动率计算: {vol.tail()}")
    except Exception as e:
        results["status"] = "fail"
        results["issues"].append(f"测试抛出异常: {e}")
    all_results.append(results)

    # 测试 Garman-Klass 场景（对数计算）
    test_name = "Garman-Klass 对数计算"
    results = {"name": test_name, "status": "pass", "issues": [], "details": []}
    try:
        high = pd.Series([100.0]*50)
        low = pd.Series([100.0]*50)  # 等于 high，测试 log(1)=0
        hl_ratio = safe_divide(high, low)
        # 确保不会出现 log(0)
        hl_ratio = hl_ratio.clip(lower=1e-10)
        log_hl = np.log(hl_ratio) ** 2
        results["details"].append(f"log(1)^2: {log_hl.unique()}")
    except Exception as e:
        results["status"] = "fail"
        results["issues"].append(f"测试抛出异常: {e}")
    all_results.append(results)

    return all_results


def test_sharpe_ratio() -> List[Dict[str, Any]]:
    """测试夏普比率的数值稳定性"""
    all_results = []

    # 测试场景：标准差为 0
    test_name = "标准差为 0"
    results = {"name": test_name, "status": "pass", "issues": [], "details": []}
    try:
        returns = pd.Series([0.0]*100)
        ann_mean = returns.rolling(20).mean() * 252
        ann_std = returns.rolling(20).std() * np.sqrt(252)
        ann_std_safe = ann_std.replace(0, np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            sharpe = (ann_mean - 0.03) / ann_std_safe
        results["details"].append(f"标准差为 0 时夏普比率: {sharpe.unique()}")
        if all(pd.isna(sharpe)):
            results["details"].append("  ✓ 标准差为0时正确返回 NaN")
        else:
            results["status"] = "warn"
            results["issues"].append("标准差为0时夏普比率未正确处理")
    except Exception as e:
        results["status"] = "fail"
        results["issues"].append(f"测试抛出异常: {e}")
    all_results.append(results)

    return all_results


def test_precision() -> List[Dict[str, Any]]:
    """测试精度相关问题"""
    all_results = []

    # 测试微小差异
    test_name = "微小差异比较"
    results = {"name": test_name, "status": "pass", "issues": [], "details": []}
    try:
        a = np.array([1.0 + 1e-16, 2.0, 3.0])
        b = np.array([1.0, 2.0 + 1e-16, 3.0])
        # 使用 isclose 而不是 ==
        close = np.isclose(a, b, rtol=1e-10, atol=1e-12)
        equal = a == b
        results["details"].append(f"isclose: {close}, ==: {equal}")
        if all(close):
            results["details"].append("  ✓ isclose 正确识别精度范围内相等")
        if any(equal == False):
            results["details"].append("  ✓ == 在精度问题上正确返回 False")
    except Exception as e:
        results["status"] = "fail"
        results["issues"].append(f"测试抛出异常: {e}")
    all_results.append(results)

    # 测试累积精度损失
    test_name = "累积精度损失"
    results = {"name": test_name, "status": "pass", "issues": [], "details": []}
    try:
        x = 0.1
        sum_manual = 0.0
        for _ in range(1000000):
            sum_manual += x
        sum_np = np.sum(np.full(1000000, x))
        diff = abs(sum_manual - 100000.0)
        results["details"].append(f"手动求和结果: {sum_manual}, 误差: {diff}")
        results["details"].append(f"NumPy求和结果: {sum_np}, 误差: {abs(sum_np - 100000.0)}")
        if diff < 1e-6:
            results["details"].append("  ✓ 累积误差在可接受范围内")
        else:
            results["status"] = "warn"
            results["issues"].append("累积精度损失较大")
    except Exception as e:
        results["status"] = "fail"
        results["issues"].append(f"测试抛出异常: {e}")
    all_results.append(results)

    return all_results


def test_logarithm() -> List[Dict[str, Any]]:
    """测试对数计算的数值稳定性"""
    all_results = []

    # 测试接近0的值
    test_name = "对数计算 - 接近0的值"
    results = {"name": test_name, "status": "pass", "issues": [], "details": []}
    try:
        values = np.array([0.0, 1e-20, 1e-10, 0.5, 1.0, 2.0])
        # 先确保值安全
        safe_values = np.clip(values, 1e-15, np.inf)
        log_values = np.log(safe_values)
        results["details"].append(f"原始值: {values}")
        results["details"].append(f"裁剪后: {safe_values}")
        results["details"].append(f"对数值: {log_values}")
        if np.isfinite(log_values).all():
            results["details"].append("  ✓ 对数计算结果全部有限")
        else:
            results["status"] = "warn"
            results["issues"].append("对数计算产生无穷/NaN值")
    except Exception as e:
        results["status"] = "fail"
        results["issues"].append(f"测试抛出异常: {e}")
    all_results.append(results)

    return all_results


def test_overflow_underflow() -> List[Dict[str, Any]]:
    """测试溢出和下溢"""
    all_results = []

    # 测试大值乘法
    test_name = "大值乘法 - 溢出检查"
    results = {"name": test_name, "status": "pass", "issues": [], "details": []}
    try:
        a = np.array([1e200, 1e250, 1e300])
        b = np.array([1e100, 1e50, 1e10])
        product = a * b
        results["details"].append(f"乘积结果: {product}")
        if np.isinf(product).any():
            results["status"] = "warn"
            results["issues"].append("大值乘法产生溢出")
    except Exception as e:
        results["status"] = "fail"
        results["issues"].append(f"测试抛出异常: {e}")
    all_results.append(results)

    # 测试小值乘法
    test_name = "小值乘法 - 下溢检查"
    results = {"name": test_name, "status": "pass", "issues": [], "details": []}
    try:
        a = np.array([1e-200, 1e-250, 1e-300])
        b = np.array([1e-100, 1e-50, 1e-10])
        product = a * b
        results["details"].append(f"乘积结果: {product}")
    except Exception as e:
        results["status"] = "fail"
        results["issues"].append(f"测试抛出异常: {e}")
    all_results.append(results)

    return all_results


def generate_audit_report(all_results: List[Dict[str, Any]]) -> str:
    """生成审计报告"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    report = []

    report.append("# 数值稳定性与精度审计报告")
    report.append(f"审计时间: {timestamp}")
    report.append("")
    report.append("## 执行摘要")

    total_tests = 0
    pass_tests = 0
    fail_tests = 0
    warn_tests = 0
    all_issues = []

    for res in all_results:
        if isinstance(res, list):
            for r in res:
                total_tests +=1
                if r["status"] == "pass": pass_tests +=1
                if r["status"] == "fail": fail_tests +=1
                if r["status"] == "warn": warn_tests +=1
                all_issues.extend(r["issues"])
        else:
            total_tests +=1
            if res["status"] == "pass": pass_tests +=1
            if res["status"] == "fail": fail_tests +=1
            if res["status"] == "warn": warn_tests +=1
            all_issues.extend(res["issues"])

    report.append(f"- 总测试数: {total_tests}")
    report.append(f"- 通过: {pass_tests}")
    report.append(f"- 警告: {warn_tests}")
    report.append(f"- 失败: {fail_tests}")
    report.append("")

    if all_issues:
        report.append("## 发现的问题")
        for issue in all_issues:
            report.append(f"- {issue}")
        report.append("")

    report.append("## 详细测试结果")

    for res in all_results:
        if isinstance(res, list):
            for r in res:
                report.append(f"### {r['name']}")
                report.append(f"状态: {r['status']}")
                for detail in r["details"]:
                    report.append(f"- {detail}")
                report.append("")
        else:
            report.append(f"### {res['name']}")
            report.append(f"状态: {res['status']}")
            for detail in res["details"]:
                report.append(f"- {detail}")
            report.append("")

    report.append("## 建议修复方案")
    report.append("1. 对于所有涉及除法的计算，使用 safe_divide 并明确处理近零情况")
    report.append("2. 对于涉及标准差的计算，检查标准差是否接近0，避免产生无穷大的夏普比率")
    report.append("3. 对于涉及对数的计算，确保输入值大于极小值（如1e-15）")
    report.append("4. 在浮点数比较时，使用 np.isclose() 而不是 ==")
    report.append("5. 大值运算时考虑使用对数域计算避免溢出")
    report.append("6. 使用 np.errstate() 上下文管理数值警告")

    return "\n".join(report)


def main():
    print("开始数值稳定性与精度审计...")

    all_results = []

    # 1. 测试 safe_divide
    print("  测试 safe_divide...")
    all_results.append(test_safe_divide())

    # 2. 测试波动率相关计算
    print("  测试波动率相关计算...")
    all_results.append(test_volatility_functions())

    # 3. 测试夏普比率
    print("  测试夏普比率...")
    all_results.append(test_sharpe_ratio())

    # 4. 测试精度相关
    print("  测试精度相关...")
    all_results.append(test_precision())

    # 5. 测试对数计算
    print("  测试对数计算...")
    all_results.append(test_logarithm())

    # 6. 测试溢出/下溢
    print("  测试溢出/下溢...")
    all_results.append(test_overflow_underflow())

    # 生成报告
    print("  生成审计报告...")
    report = generate_audit_report(all_results)

    # 保存报告
    report_filename = f"numerical_audit_{datetime.now().strftime('%Y%m%d_%H%M')}.md"

    with open(report_filename, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"审计完成！报告已保存至 {report_filename}")
    print("\n审计报告预览:")
    print(report[:1000] + "..." if len(report) > 1000 else report)


if __name__ == "__main__":
    main()
