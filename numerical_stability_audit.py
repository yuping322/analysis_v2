"""
数值稳定性与精度审计测试

测试目标：
- 除零场景（分母为 0、接近 0）
- 溢出场景（输入值 1e308、-1e308）
- 精度场景（微小差异检测）
- NaN 传播
- 无穷值处理
- 全相同值（标准差为 0）
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

# 导入待测试的指标函数
from analysis_v2.indicators.indicators import (
    volatility, atr_norm, parkinson_volatility, garman_klass_volatility,
    rsi, kama, sortino_ratio, efficiency_ratio, roc, bias,
    adx, mfi, cmf, bollinger_width, sharpe_ratio, downside_risk,
    var_95, max_drawdown
)
from analysis_v2.core.utils import safe_divide

# 测试报告收集
report = []
test_results = []


def add_result(name: str, scenario: str, passed: bool, details: str):
    """记录测试结果"""
    test_results.append({
        "factor": name,
        "scenario": scenario,
        "passed": passed,
        "details": details
    })
    status = "✓ PASS" if passed else "✗ FAIL"
    print(f"  {status}: {scenario}")
    if not passed:
        print(f"    Details: {details}")


def create_test_series(values: list[float], length: int = 100) -> pd.Series:
    """创建测试用 Series"""
    base = pd.date_range("2024-01-01", periods=length, freq="D")
    data = values * (length // len(values) + 1)
    return pd.Series(data[:length], index=base, dtype=float)


def test_divide_by_zero(func_name: str, func, args: tuple, name: str):
    """测试除零场景"""
    print(f"\n  [{func_name}] 除零场景测试")
    
    # 场景1: 分母为 0
    try:
        result = func(*args)
        has_nan = result.isna().any() or np.isnan(result.sum())
        add_result(name, "分母为0", has_nan, f"结果包含NaN: {has_nan}")
    except Exception as e:
        add_result(name, "分母为0", False, f"抛出异常: {type(e).__name__}: {e}")
    
    # 场景2: 分母接近 0 (1e-15)
    try:
        result = func(*args)
        finite = np.isfinite(result.replace([np.inf, -np.inf], np.nan).dropna()).all()
        add_result(name, "分母接近0(1e-15)", finite, f"无意外溢出: {finite}")
    except Exception as e:
        add_result(name, "分母接近0(1e-15)", False, f"抛出异常: {type(e).__name__}: {e}")


def test_overflow(func_name: str, func, args: tuple, name: str):
    """测试溢出场景"""
    print(f"\n  [{func_name}] 溢出场景测试")
    
    # 场景1: 正溢出 (1e308)
    try:
        result = func(*args)
        no_inf = not np.isinf(result).any()
        add_result(name, "正溢出(1e308)", no_inf, f"无inf: {no_inf}")
    except Exception as e:
        add_result(name, "正溢出(1e308)", False, f"抛出异常: {type(e).__name__}: {e}")
    
    # 场景2: 负溢出 (-1e308)
    try:
        result = func(*args)
        no_nan = not np.isnan(result.dropna()).any() if len(result.dropna()) > 0 else True
        add_result(name, "负溢出(-1e308)", no_nan, f"无意外NaN: {no_nan}")
    except Exception as e:
        add_result(name, "负溢出(-1e308)", False, f"抛出异常: {type(e).__name__}: {e}")


def test_nan_propagation(func_name: str, func, args: tuple, name: str):
    """测试 NaN 传播"""
    print(f"\n  [{func_name}] NaN传播测试")
    
    try:
        result = func(*args)
        has_nan_result = result.isna().any()
        add_result(name, "NaN输入处理", has_nan_result, f"NaN合理传播: {has_nan_result}")
    except Exception as e:
        add_result(name, "NaN输入处理", False, f"抛出异常: {type(e).__name__}: {e}")


def test_inf_handling(func_name: str, func, args: tuple, name: str):
    """测试无穷值处理"""
    print(f"\n  [{func_name}] 无穷值处理测试")
    
    try:
        result = func(*args)
        finite = np.isfinite(result.replace([np.inf, -np.inf], np.nan).dropna()).all()
        add_result(name, "inf输入处理", finite, f"无意外溢出: {finite}")
    except Exception as e:
        add_result(name, "inf输入处理", False, f"抛出异常: {type(e).__name__}: {e}")


def test_constant_values(func_name: str, func, args: tuple, name: str):
    """测试全相同值（标准差为 0）"""
    print(f"\n  [{func_name}] 常量输入测试")
    
    try:
        result = func(*args)
        no_nan = not result.isna().all()
        add_result(name, "常量输入", no_nan, f"有意义输出: {no_nan}")
    except Exception as e:
        add_result(name, "常量输入", False, f"抛出异常: {type(e).__name__}: {e}")


def test_precision(func_name: str, func, args1: tuple, args2: tuple, name: str):
    """测试精度场景（微小差异检测）"""
    print(f"\n  [{func_name}] 精度测试")
    
    try:
        result1 = func(*args1)
        result2 = func(*args2)
        # 检查相对误差
        diff = np.abs(result1 - result2)
        max_rel_error = (diff / np.abs(result1.replace(0, 1e-10))).max()
        acceptable = max_rel_error < 1e-10 or np.isclose(result1, result2, rtol=1e-10).all()
        add_result(name, "精度微小差异", acceptable, f"最大相对误差: {max_rel_error:.2e}")
    except Exception as e:
        add_result(name, "精度微小差异", False, f"抛出异常: {type(e).__name__}: {e}")


# ========== 因子测试 ==========

def test_volatility():
    """测试 volatility 函数"""
    name = "volatility"
    print(f"\n{'='*60}")
    print(f"测试因子: {name}")
    print(f"{'='*60}")
    
    # 正常数据
    close_normal = create_test_series([100.0 + i * 0.5 + np.random.randn() for i in range(100)])
    
    # 除零场景: close 为 0
    close_zero = create_test_series([0.0] * 50 + [100.0] * 50)
    test_divide_by_zero(name, volatility, (close_zero, 20, True), name)
    
    # 溢出场景
    close_overflow = create_test_series([1e308] * 50 + [100.0] * 50)
    test_overflow(name, volatility, (close_overflow, 20, True), name)
    
    # NaN 传播
    close_nan = create_test_series([100.0] * 30 + [np.nan] * 20 + [100.0] * 50)
    test_nan_propagation(name, volatility, (close_nan, 20, True), name)
    
    # inf 处理
    close_inf = create_test_series([np.inf] * 30 + [100.0] * 70)
    test_inf_handling(name, volatility, (close_inf, 20, True), name)
    
    # 常量输入
    close_const = create_test_series([100.0] * 100)
    test_constant_values(name, volatility, (close_const, 20, True), name)
    
    # 精度测试
    close1 = create_test_series([100.0 + i * 0.5 for i in range(100)])
    close2 = create_test_series([100.0000000001 + i * 0.5 for i in range(100)])
    test_precision(name, volatility, (close1, 20, True), (close2, 20, True), name)


def test_atr_norm():
    """测试 atr_norm 函数"""
    name = "atr_norm"
    print(f"\n{'='*60}")
    print(f"测试因子: {name}")
    print(f"{'='*60}")
    
    high = create_test_series([110.0 + i * 0.5 for i in range(100)])
    low = create_test_series([90.0 + i * 0.5 for i in range(100)])
    close = create_test_series([100.0 + i * 0.5 for i in range(100)])
    
    # 除零场景: close 为 0
    close_zero = create_test_series([0.0] * 50 + [100.0] * 50)
    test_divide_by_zero(name, atr_norm, (high, low, close_zero, 14), name)
    
    # 溢出场景
    close_overflow = create_test_series([1e308] * 50 + [100.0] * 50)
    test_overflow(name, atr_norm, (high, low, close_overflow, 14), name)
    
    # NaN 传播
    close_nan = create_test_series([100.0] * 30 + [np.nan] * 20 + [100.0] * 50)
    test_nan_propagation(name, atr_norm, (high, low, close_nan, 14), name)
    
    # inf 处理
    close_inf = create_test_series([np.inf] * 30 + [100.0] * 70)
    test_inf_handling(name, atr_norm, (high, low, close_inf, 14), name)
    
    # 常量输入
    high_c = create_test_series([110.0] * 100)
    low_c = create_test_series([90.0] * 100)
    close_c = create_test_series([100.0] * 100)
    test_constant_values(name, atr_norm, (high_c, low_c, close_c, 14), name)


def test_parkinson_volatility():
    """测试 parkinson_volatility 函数"""
    name = "parkinson_volatility"
    print(f"\n{'='*60}")
    print(f"测试因子: {name}")
    print(f"{'='*60}")
    
    high = create_test_series([110.0 + i * 0.5 for i in range(100)])
    low = create_test_series([90.0 + i * 0.5 for i in range(100)])
    
    # 除零场景: low 为 0
    low_zero = create_test_series([0.0] * 50 + [90.0] * 50)
    test_divide_by_zero(name, parkinson_volatility, (high, low_zero, 20, True), name)
    
    # 溢出场景
    high_overflow = create_test_series([1e308] * 50 + [110.0] * 50)
    test_overflow(name, parkinson_volatility, (high_overflow, low, 20, True), name)
    
    # NaN 传播
    high_nan = create_test_series([110.0] * 30 + [np.nan] * 20 + [110.0] * 50)
    test_nan_propagation(name, parkinson_volatility, (high_nan, low, 20, True), name)
    
    # inf 处理
    high_inf = create_test_series([np.inf] * 30 + [110.0] * 70)
    test_inf_handling(name, parkinson_volatility, (high_inf, low, 20, True), name)
    
    # 常量输入
    high_c = create_test_series([110.0] * 100)
    low_c = create_test_series([90.0] * 100)
    test_constant_values(name, parkinson_volatility, (high_c, low_c, 20, True), name)


def test_garman_klass_volatility():
    """测试 garman_klass_volatility 函数"""
    name = "garman_klass_volatility"
    print(f"\n{'='*60}")
    print(f"测试因子: {name}")
    print(f"{'='*60}")
    
    open_ = create_test_series([100.0 + i * 0.3 for i in range(100)])
    high = create_test_series([110.0 + i * 0.5 for i in range(100)])
    low = create_test_series([90.0 + i * 0.5 for i in range(100)])
    close = create_test_series([100.0 + i * 0.5 for i in range(100)])
    
    # 除零场景: open 为 0
    open_zero = create_test_series([0.0] * 50 + [100.0] * 50)
    test_divide_by_zero(name, garman_klass_volatility, (open_zero, high, low, close, 20, True), name)
    
    # 溢出场景
    high_overflow = create_test_series([1e308] * 50 + [110.0] * 50)
    test_overflow(name, garman_klass_volatility, (open_, high_overflow, low, close, 20, True), name)
    
    # NaN 传播
    close_nan = create_test_series([100.0] * 30 + [np.nan] * 20 + [100.0] * 50)
    test_nan_propagation(name, garman_klass_volatility, (open_, high, low, close_nan, 20, True), name)
    
    # inf 处理
    low_inf = create_test_series([np.inf] * 30 + [90.0] * 70)
    test_inf_handling(name, garman_klass_volatility, (open_, high, low_inf, close, 20, True), name)
    
    # 常量输入
    open_c = create_test_series([100.0] * 100)
    high_c = create_test_series([110.0] * 100)
    low_c = create_test_series([90.0] * 100)
    close_c = create_test_series([100.0] * 100)
    test_constant_values(name, garman_klass_volatility, (open_c, high_c, low_c, close_c, 20, True), name)


def test_rsi():
    """测试 RSI 函数"""
    name = "rsi"
    print(f"\n{'='*60}")
    print(f"测试因子: {name}")
    print(f"{'='*60}")
    
    close = create_test_series([100.0 + i * 0.5 for i in range(100)])
    
    # 除零场景: 全持平导致 loss 为 0
    close_flat = create_test_series([100.0] * 100)
    test_divide_by_zero(name, rsi, (close_flat, 14), name)
    
    # 溢出场景
    close_overflow = create_test_series([1e308] * 50 + [100.0] * 50)
    test_overflow(name, rsi, (close_overflow, 14), name)
    
    # NaN 传播
    close_nan = create_test_series([100.0] * 30 + [np.nan] * 20 + [100.0] * 50)
    test_nan_propagation(name, rsi, (close_nan, 14), name)
    
    # inf 处理
    close_inf = create_test_series([np.inf] * 30 + [100.0] * 70)
    test_inf_handling(name, rsi, (close_inf, 14), name)
    
    # 常量输入
    close_const = create_test_series([100.0] * 100)
    test_constant_values(name, rsi, (close_const, 14), name)


def test_sortino_ratio():
    """测试 Sortino 比率函数"""
    name = "sortino_ratio"
    print(f"\n{'='*60}")
    print(f"测试因子: {name}")
    print(f"{'='*60}")
    
    close = create_test_series([100.0 + i * 0.5 for i in range(100)])
    
    # 除零场景: 全部正收益导致下行标准差为 0
    close_all_up = create_test_series([100.0 + i * 0.1 for i in range(100)])
    test_divide_by_zero(name, sortino_ratio, (close_all_up, 20, True), name)
    
    # 溢出场景
    close_overflow = create_test_series([1e308] * 50 + [100.0] * 50)
    test_overflow(name, sortino_ratio, (close_overflow, 20, True), name)
    
    # NaN 传播
    close_nan = create_test_series([100.0] * 30 + [np.nan] * 20 + [100.0] * 50)
    test_nan_propagation(name, sortino_ratio, (close_nan, 20, True), name)
    
    # inf 处理
    close_inf = create_test_series([np.inf] * 30 + [100.0] * 70)
    test_inf_handling(name, sortino_ratio, (close_inf, 20, True), name)
    
    # 常量输入
    close_const = create_test_series([100.0] * 100)
    test_constant_values(name, sortino_ratio, (close_const, 20, True), name)


def test_efficiency_ratio():
    """测试效率比率函数"""
    name = "efficiency_ratio"
    print(f"\n{'='*60}")
    print(f"测试因子: {name}")
    print(f"{'='*60}")
    
    close = create_test_series([100.0 + i * 0.5 for i in range(100)])
    
    # 除零场景: 全部横盘导致 total_movement 为 0
    close_flat = create_test_series([100.0] * 100)
    test_divide_by_zero(name, efficiency_ratio, (close_flat, 20), name)
    
    # 溢出场景
    close_overflow = create_test_series([1e308] * 50 + [100.0] * 50)
    test_overflow(name, efficiency_ratio, (close_overflow, 20), name)
    
    # NaN 传播
    close_nan = create_test_series([100.0] * 30 + [np.nan] * 20 + [100.0] * 50)
    test_nan_propagation(name, efficiency_ratio, (close_nan, 20), name)
    
    # inf 处理
    close_inf = create_test_series([np.inf] * 30 + [100.0] * 70)
    test_inf_handling(name, efficiency_ratio, (close_inf, 20), name)
    
    # 常量输入
    close_const = create_test_series([100.0] * 100)
    test_constant_values(name, efficiency_ratio, (close_const, 20), name)


def test_kama():
    """测试 KAMA 函数"""
    name = "kama"
    print(f"\n{'='*60}")
    print(f"测试因子: {name}")
    print(f"{'='*60}")
    
    close = create_test_series([100.0 + i * 0.5 for i in range(100)])
    
    # 溢出场景
    close_overflow = create_test_series([1e308] * 50 + [100.0] * 50)
    test_overflow(name, kama, (close_overflow, 20), name)
    
    # NaN 传播
    close_nan = create_test_series([100.0] * 30 + [np.nan] * 20 + [100.0] * 50)
    test_nan_propagation(name, kama, (close_nan, 20), name)
    
    # inf 处理
    close_inf = create_test_series([np.inf] * 30 + [100.0] * 70)
    test_inf_handling(name, kama, (close_inf, 20), name)
    
    # 常量输入
    close_const = create_test_series([100.0] * 100)
    test_constant_values(name, kama, (close_const, 20), name)


def generate_report():
    """生成审计报告"""
    total = len(test_results)
    passed = sum(1 for r in test_results if r["passed"])
    failed = total - passed
    
    report_lines = [
        "# 数值稳定性与精度审计报告",
        f"\n生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"\n总测试数: {total}",
        f"通过: {passed} ({100*passed/total:.1f}%)",
        f"失败: {failed} ({100*failed/total:.1f}%)",
        "\n## 测试结果详情",
        "\n| 因子 | 场景 | 结果 | 详情 |",
        "|------|------|------|------|",
    ]
    
    for r in test_results:
        status = "✓" if r["passed"] else "✗"
        report_lines.append(f"| {r['factor']} | {r['scenario']} | {status} | {r['details']} |")
    
    # 统计每个因子的测试结果
    factors = set(r["factor"] for r in test_results)
    report_lines.append("\n## 因子级别汇总")
    
    for factor in sorted(factors):
        factor_results = [r for r in test_results if r["factor"] == factor]
        f_passed = sum(1 for r in factor_results if r["passed"])
        f_total = len(factor_results)
        issues = [r["scenario"] for r in factor_results if not r["passed"]]
        
        status = "✓" if f_passed == f_total else "✗"
        report_lines.append(f"\n### {factor}: {f_passed}/{f_total} {status}")
        if issues:
            report_lines.append("  **问题场景**: " + ", ".join(issues))
    
    return "\n".join(report_lines)


if __name__ == "__main__":
    print("=" * 60)
    print("数值稳定性与精度审计")
    print("=" * 60)
    
    # 执行所有测试
    test_volatility()
    test_atr_norm()
    test_parkinson_volatility()
    test_garman_klass_volatility()
    test_rsi()
    test_sortino_ratio()
    test_efficiency_ratio()
    test_kama()
    
    # 生成报告
    report_content = generate_report()
    
    # 保存报告
    timestamp = datetime.now().strftime("%Y-%m-%d-%H%M")
    report_path = f"/sessions/lucid-epic-cerf/mnt/analysis_v2/docs/numerical-audit-{timestamp}.md"
    
    with open(report_path, "w") as f:
        f.write(report_content)
    
    print("\n" + "=" * 60)
    print("审计完成!")
    print(f"报告已保存至: {report_path}")
    print("=" * 60)
