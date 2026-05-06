
"""
数值稳定性与精度审计脚本
测试因子计算中的数值稳定性问题
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Any
from analysis_v2.core.utils import safe_divide
from datetime import datetime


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
        if all(std.isna() | (std == 0.0)):
            results["details"].append("  ✓ 标准差为 0/NaN 符合预期")
        else:
            results["status"] = "fail"
            results["issues"].append("全相同值的标准差异常")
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
        hl_ratio = safe_divide(high, low).clip(lower=1e-10)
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


def test_eigenvalue_decomposition() -> Dict[str, Any]:
    """测试特征值分解的数值稳定性"""
    results = {
        "name": "eigenvalue_decomposition",
        "status": "pass",
        "issues": [],
        "details": []
    }

    from analysis_v2.factors.risk import eigenvalue_decomposition

    try:
        # 测试场景：奇异矩阵（全0）
        cov_zero = pd.DataFrame([[0.0, 0.0], [0.0, 0.0]], index=["A", "B"], columns=["A", "B"])
        eig_res_zero = eigenvalue_decomposition(cov_zero)
        results["details"].append(f"奇异矩阵特征值: {eig_res_zero['eigenvalues']}")
        if np.all(eig_res_zero['eigenvalues'] == 0.0):
            results["details"].append("  ✓ 奇异矩阵正确处理")
        else:
            results["status"] = "warn"
            results["issues"].append("奇异矩阵处理可能有问题")

        # 测试场景：条件数大的矩阵
        cov_ill = pd.DataFrame([[1.0, 0.999999], [0.999999, 1.0]], index=["A", "B"], columns=["A", "B"])
        eig_res_ill = eigenvalue_decomposition(cov_ill)
        results["details"].append(f"病态矩阵特征值: {eig_res_ill['eigenvalues']}")
    except Exception as e:
        results["status"] = "fail"
        results["issues"].append(f"测试抛出异常: {e}")

    return results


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
    report.append("3. 对于涉及对数的计算，确保输入值大于极小值（如1e-10）")
    report.append("4. 在使用 np.linalg 前，先检查矩阵是否为正定/满秩")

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

    # 4. 测试特征值分解
    print("  测试特征值分解...")
    all_results.append(test_eigenvalue_decomposition())

    # 生成报告
    print("  生成审计报告...")
    report = generate_audit_report(all_results)

    # 保存报告
    report_filename = f"/Users/fengzhi/Downloads/git2/analysis_v2/docs/numerical_audit_{datetime.now().strftime('%Y%m%d_%H%M')}.md"
    import os
    os.makedirs(os.path.dirname(report_filename), exist_ok=True)
    with open(report_filename, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"审计完成！报告已保存至 {report_filename}")
    print("\n审计报告预览:")
    print(report[:500] + "...")


if __name__ == "__main__":
    main()

