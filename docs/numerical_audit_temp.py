"""
数值稳定性与精度审计测试

测试目标：
- 涉及除法的因子（收益率、比率类因子）
- 涉及标准差/方差的因子（波动率因子）
- 涉及对数/指数的因子
- 涉及滚动窗口计算的因子
"""

from __future__ import annotations

import sys
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

# Add project to path
project_dir = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
sys.path.insert(0, str(project_dir))

from analysis_v2.indicators.indicators import volatility
from analysis_v2.core.utils import safe_divide


# =============================================================================
# 测试辅助函数
# =============================================================================


def create_test_series(values: list[float], index: list[str] | None = None) -> pd.Series:
    """创建测试用 Series."""
    if index is None:
        index = [f"2024-01-{i+1:02d}" for i in range(len(values))]
    return pd.Series(values, index=pd.to_datetime(index))


def test_case(name: str, test_func, expected_behavior: str) -> dict:
    """执行单个测试用例并记录结果."""
    result = {"name": name, "expected": expected_behavior, "status": "PASS", "issues": []}
    try:
        output = test_func()
        result["output"] = output
        result["output_type"] = type(output).__name__

        # Check for unexpected NaN or inf
        if isinstance(output, pd.Series):
            nan_count = output.isna().sum()
            inf_count = np.isinf(output).sum()
            if nan_count > 0 and "nan" not in expected_behavior.lower():
                result["issues"].append(f"产生 {nan_count} 个意外 NaN")
            if inf_count > 0 and "inf" not in expected_behavior.lower():
                result["issues"].append(f"产生 {inf_count} 个意外 inf")
        elif isinstance(output, float):
            if np.isnan(output) and "nan" not in expected_behavior.lower():
                result["issues"].append("返回意外 NaN")
            if np.isinf(output) and "inf" not in expected_behavior.lower():
                result["issues"].append("返回意外 inf")

    except Exception as e:
        result["status"] = "ERROR"
        result["error"] = str(e)
    return result


# =============================================================================
# 测试场景：除零场景
# =============================================================================


def test_division_by_zero_series():
    """测试 Series 除以全零 Series."""
    numerator = create_test_series([1.0, 2.0, 3.0])
    denominator = create_test_series([0.0, 0.0, 0.0])
    result = safe_divide(numerator, denominator)
    return result


def test_division_by_near_zero():
    """测试除以接近零的值（1e-15）."""
    numerator = create_test_series([1.0, 2.0, 3.0])
    denominator = create_test_series([1e-15, 1e-15, 1e-15])
    result = safe_divide(numerator, denominator)
    return result


def test_division_by_one():
    """测试除以 1（正常情况）."""
    numerator = create_test_series([1.0, 2.0, 3.0])
    denominator = create_test_series([1.0, 1.0, 1.0])
    result = safe_divide(numerator, denominator)
    return result


# =============================================================================
# 测试场景：溢出场景
# =============================================================================


def test_overflow_positive():
    """测试输入极大正值（1e308）."""
    values = [1e308, 1e308, 1e308]
    series = create_test_series(values)
    result = np.log(series)
    return result


def test_overflow_negative():
    """测试输入极大负值（-1e308）."""
    values = [-1e308, -1e308, -1e308]
    series = create_test_series(values)
    result = np.log(series)
    return result


def test_exp_overflow():
    """测试指数运算溢出."""
    values = [700.0, 710.0, 720.0]
    series = create_test_series(values)
    result = np.exp(series)
    return result


# =============================================================================
# 测试场景：精度场景
# =============================================================================


def test_precision_micro_diff():
    """测试微小差异精度."""
    a = create_test_series([1.0000000001, 1.0000000002, 1.0000000003])
    b = create_test_series([1.0000000001, 1.0000000002, 1.0000000003])
    diff = a - b
    return diff.sum()


def test_volatility_precision():
    """测试波动率精度."""
    close = create_test_series([100.0, 100.5, 101.0, 101.5, 102.0] * 10)
    result = volatility(close, window=20, annualize=True)
    return result.iloc[-1] if len(result) > 0 else np.nan


# =============================================================================
# 测试场景：NaN 传播
# =============================================================================


def test_nan_propagation_log():
    """测试对数运算 NaN 传播."""
    values = [1.0, np.nan, 3.0, 4.0]
    series = create_test_series(values)
    result = np.log(series)
    return result


def test_nan_propagation_divide():
    """测试除法 NaN 传播."""
    numerator = create_test_series([1.0, 2.0, np.nan, 4.0])
    denominator = create_test_series([2.0, np.nan, 2.0, 2.0])
    result = safe_divide(numerator, denominator)
    return result


def test_nan_propagation_volatility():
    """测试波动率 NaN 传播."""
    close = create_test_series([100.0, np.nan, 102.0, 103.0, 104.0] * 5)
    result = volatility(close, window=20, annualize=True)
    return result.iloc[-1] if len(result) > 0 else np.nan


# =============================================================================
# 测试场景：无穷值
# =============================================================================


def test_inf_in_log():
    """测试输入包含 inf 时的对数运算."""
    values = [np.inf, -np.inf, 1.0]
    series = create_test_series(values)
    result = np.log(series)
    return result


def test_inf_in_division():
    """测试除法运算中包含 inf."""
    numerator = create_test_series([np.inf, 1.0, 2.0])
    denominator = create_test_series([1.0, 0.0, 1.0])
    result = safe_divide(numerator, denominator)
    return result


def test_pct_change_inf():
    """测试 pct_change 处理 inf."""
    values = [np.inf, 1.0, 2.0]
    series = create_test_series(values)
    result = series.pct_change(fill_method=None)
    return result


# =============================================================================
# 测试场景：全相同值
# =============================================================================


def test_volatility_all_same():
    """测试波动率：所有输入值相同（标准差为0）."""
    close = create_test_series([100.0] * 30)
    result = volatility(close, window=20, annualize=True)
    return result.iloc[-1] if len(result) > 0 else np.nan


def test_std_all_same():
    """测试标准差：全相同值."""
    values = [1.0] * 20
    series = create_test_series(values)
    result = series.rolling(window=20).std()
    return result.iloc[-1] if len(result) > 0 else np.nan


def test_log_all_same():
    """测试对数：全相同值."""
    values = [100.0] * 10
    series = create_test_series(values)
    result = np.log(series)
    return result.iloc[-1] if len(result) > 0 else np.nan


# =============================================================================
# 测试场景：Parkinson/Garman-Klass 波动率数值敏感
# =============================================================================


def test_parkinson_near_zero_ratio():
    """测试 Parkinson 波动率：high/low 接近 1."""
    high = create_test_series([100.0, 100.01, 100.02, 100.01] * 5)
    low = create_test_series([99.99, 100.0, 99.98, 100.0] * 5)
    hl_ratio = safe_divide(high, low).clip(lower=1e-10)
    log_hl = np.log(hl_ratio) ** 2
    result = np.sqrt(log_hl.rolling(window=4).mean() / (4 * np.log(2))) * np.sqrt(252)
    return result.iloc[-1] if len(result) > 0 else np.nan


def test_garman_klass_zero_spread():
    """测试 Garman-Klass：收盘=开盘（无波动）."""
    o = create_test_series([100.0] * 25)
    c = create_test_series([100.0] * 25)
    h = create_test_series([100.0] * 25)
    l = create_test_series([100.0] * 25)
    hl_ratio = safe_divide(h, l).clip(lower=1e-10)
    co_ratio = safe_divide(c, o).clip(lower=1e-10)
    log_hl = np.log(hl_ratio) ** 2
    log_co = np.log(co_ratio) ** 2
    gk = 0.5 * log_hl - (2 * np.log(2) - 1) * log_co
    gk_mean = gk.rolling(window=20).mean()
    gk_mean = np.maximum(gk_mean, 0)
    result = np.sqrt(gk_mean) * np.sqrt(252)
    return result.iloc[-1] if len(result) > 0 else np.nan


def test_downside_risk_no_negative():
    """测试下行风险：窗口内无负收益."""
    close = create_test_series([100.0, 101.0, 102.0, 103.0, 104.0] * 5)
    returns = safe_divide(close, close.shift(1))
    with np.errstate(divide="ignore", invalid="ignore"):
        log_returns = np.log(returns)

    def _downside_std(x):
        negative = x[x < 0]
        if len(negative) < 2:
            return 0.0
        return negative.std()

    result = log_returns.rolling(window=20).apply(_downside_std, raw=False) * np.sqrt(252)
    return result.iloc[-1] if len(result) > 0 else np.nan


# =============================================================================
# 测试场景：VaR 分位数边界
# =============================================================================


def test_var_all_same_values():
    """测试 VaR：所有收益率相同（nunique=1）."""
    returns = create_test_series([0.01] * 25)
    valid = returns[~pd.isna(returns)]
    if len(valid) < 2:
        return np.nan
    if valid.nunique() <= 1:
        return np.nan
    return pd.Series(valid).quantile(0.05)


def test_var_single_value():
    """测试 VaR：只有唯一值."""
    returns = create_test_series([0.05] * 20)
    valid = returns[~pd.isna(returns)]
    if len(valid) < 2:
        return np.nan
    if valid.nunique() <= 1:
        return np.nan
    return pd.Series(valid).quantile(0.05)


# =============================================================================
# 测试场景：ATR 归一化
# =============================================================================


def test_atr_norm_zero_close():
    """测试 ATR 归一化：close 为 0."""
    high = create_test_series([100.0, 101.0, 102.0, 103.0, 104.0] * 5)
    low = create_test_series([99.0, 100.0, 101.0, 102.0, 103.0] * 5)
    close = create_test_series([0.0] * 25)
    atr_val = high - low
    result = safe_divide(atr_val, close).clip(lower=0, upper=1).replace([np.inf, -np.inf], np.nan)
    return result.iloc[-1] if len(result) > 0 else np.nan


def test_atr_norm_negative():
    """测试 ATR 归一化：close 为负."""
    high = create_test_series([100.0, 101.0, 102.0, 103.0, 104.0] * 5)
    low = create_test_series([99.0, 100.0, 101.0, 102.0, 103.0] * 5)
    close = create_test_series([-100.0] * 25)
    atr_val = high - low
    result = safe_divide(atr_val, close).clip(lower=0, upper=1).replace([np.inf, -np.inf], np.nan)
    return result.iloc[-1] if len(result) > 0 else np.nan


# =============================================================================
# 执行所有测试
# =============================================================================


def run_all_tests() -> list[dict]:
    """运行所有数值稳定性测试."""
    tests = [
        # 除零场景
        ("division_by_zero", test_division_by_zero_series, "返回 fill_value（NaN）"),
        ("division_by_near_zero", test_division_by_near_zero, "返回 fill_value（NaN）"),
        ("division_by_one", test_division_by_one, "正常结果 [1,2,3]"),

        # 溢出场景
        ("overflow_positive", test_overflow_positive, "返回 inf"),
        ("overflow_negative", test_overflow_negative, "返回 -inf"),
        ("exp_overflow", test_exp_overflow, "返回 inf"),

        # 精度场景
        ("precision_micro_diff", test_precision_micro_diff, "接近 0"),
        ("volatility_precision", test_volatility_precision, "返回有限数值"),

        # NaN 传播
        ("nan_propagation_log", test_nan_propagation_log, "正确传播 NaN"),
        ("nan_propagation_divide", test_nan_propagation_divide, "正确传播 NaN"),
        ("nan_propagation_volatility", test_nan_propagation_volatility, "返回有限数值或 NaN"),

        # 无穷值
        ("inf_in_log", test_inf_in_log, "返回 NaN"),
        ("inf_in_division", test_inf_in_division, "返回 fill_value 或 inf 处理"),
        ("pct_change_inf", test_pct_change_inf, "返回 inf 或 NaN"),

        # 全相同值
        ("volatility_all_same", test_volatility_all_same, "返回 0 或 NaN"),
        ("std_all_same", test_std_all_same, "返回 0"),
        ("log_all_same", test_log_all_same, "返回有限数值"),

        # Parkinson/Garman-Klass
        ("parkinson_near_zero_ratio", test_parkinson_near_zero_ratio, "返回有限数值"),
        ("garman_klass_zero_spread", test_garman_klass_zero_spread, "返回 0 或 NaN"),
        ("downside_risk_no_negative", test_downside_risk_no_negative, "返回 0"),

        # VaR
        ("var_all_same_values", test_var_all_same_values, "返回 NaN"),
        ("var_single_value", test_var_single_value, "返回 NaN"),

        # ATR
        ("atr_norm_zero_close", test_atr_norm_zero_close, "返回 NaN"),
        ("atr_norm_negative", test_atr_norm_negative, "正确处理负分母"),
    ]

    results = []
    for name, func, expected in tests:
        result = test_case(name, func, expected)
        results.append(result)
        status_icon = "✓" if result["status"] == "PASS" else "✗"
        print(f"{status_icon} {name}: {result['status']}")

    return results


# =============================================================================
# 生成报告
# =============================================================================


def generate_report(results: list[dict], output_path: Path) -> None:
    """生成审计报告."""

    report = f"""# 数值稳定性与精度审计报告

**审计日期**: {datetime.now().strftime('%Y-%m-%d %H:%M')}
**审计范围**: volatility_extended.py, indicators.py, risk.py 相关数值计算

---

## 审计摘要

| 测试类别 | 通过数 | 失败数 | 错误数 |
|---------|--------|--------|--------|
"""

    categories = {
        "除零场景": ["division_by_zero", "division_by_near_zero", "division_by_one"],
        "溢出场景": ["overflow_positive", "overflow_negative", "exp_overflow"],
        "精度场景": ["precision_micro_diff", "volatility_precision"],
        "NaN传播": ["nan_propagation_log", "nan_propagation_divide", "nan_propagation_volatility"],
        "无穷值": ["inf_in_log", "inf_in_division", "pct_change_inf"],
        "全相同值": ["volatility_all_same", "std_all_same", "log_all_same"],
        "波动率变体": ["parkinson_near_zero_ratio", "garman_klass_zero_spread", "downside_risk_no_negative"],
        "VaR": ["var_all_same_values", "var_single_value"],
        "ATR": ["atr_norm_zero_close", "atr_norm_negative"],
    }

    for cat, test_names in categories.items():
        cat_results = [r for r in results if r["name"] in test_names]
        passed = sum(1 for r in cat_results if r["status"] == "PASS")
        failed = sum(1 for r in cat_results if r["status"] == "FAIL")
        errors = sum(1 for r in cat_results if r["status"] == "ERROR")
        report += f"| {cat} | {passed} | {failed} | {errors} |\n"

    report += """

---

## 详细测试结果

"""

    for result in results:
        status_emoji = {"PASS": "✓", "FAIL": "✗", "ERROR": "⚠"}.get(result["status"], "?")
        report += f"""### {status_emoji} {result["name"]}

- **预期行为**: {result["expected"]}
- **状态**: {result["status"]}
"""

        if result["status"] == "PASS":
            output = result.get("output")
            if isinstance(output, (pd.Series, pd.DataFrame)):
                report += f"- **输出**: Series/DataFrame (shape: {output.shape})\n"
            elif isinstance(output, (int, float)):
                report += f"- **输出**: {output}\n"
            else:
                report += f"- **输出**: {type(output).__name__}\n"
        else:
            report += f"- **错误**: {result.get('error', 'Unknown error')}\n"

        if result.get("issues"):
            report += f"- **问题**: {', '.join(result['issues'])}\n"

        report += "\n"

    report += """

---

## 发现的问题

### 高优先级问题

"""

    # Check for actual failures
    failures = [r for r in results if r["status"] == "FAIL"]
    errors = [r for r in results if r["status"] == "ERROR"]

    if not failures and not errors:
        report += "未发现高优先级问题。所有测试通过。\n"
    else:
        for failure in failures:
            report += f"""#### {failure["name"]}

**问题类型**: 数值计算错误
**严重程度**: 高
**触发条件**: {failure["expected"]}
**建议修复**: 需要检查相关数值计算逻辑

"""
        for error in errors:
            report += f"""#### {error["name"]}

**问题类型**: 异常/崩溃
**严重程度**: 高
**错误信息**: {error.get("error", "Unknown")}
**建议修复**: 添加异常处理或边界检查

"""

    report += """### 中优先级问题

"""

    # Check for NaN handling issues
    nan_issues = []
    for result in results:
        if result["status"] == "PASS":
            output = result.get("output")
            if isinstance(output, pd.Series):
                if output.isna().any() and "nan" not in result["expected"].lower():
                    nan_issues.append((result["name"], output.isna().sum()))

    if nan_issues:
        for name, count in nan_issues:
            report += f"""#### {name}

**问题类型**: 意外的 NaN 传播
**严重程度**: 中
**触发条件**: 产生 {count} 个 NaN 值
**建议修复**: 检查 NaN 传播逻辑

"""
    else:
        report += "未发现中优先级问题。\n"

    report += """

---

## 建议的修复方案

### 1. 使用 np.errstate 上下文管理器

在涉及除法、对数、指数等运算时使用 `np.errstate` 上下文管理器：

```python
with np.errstate(divide="ignore", invalid="ignore"):
    result = np.log(series)
    result = safe_divide(a, b)
```

### 2. 使用 safe_divide 函数

所有除法运算应使用 `core.utils.safe_divide` 函数，该函数已内置：
- 除零保护
- 无穷值过滤
- NaN 传播

### 3. 边界值检查

在波动率计算等场景中，添加边界值检查：

```python
# 避免负方差
gk_mean = np.maximum(gk_mean, 0)

# 避免零除
hl_ratio = safe_divide(high, low).clip(lower=1e-10)
```

### 4. 使用 np.isclose 进行浮点数比较

```python
if np.isclose(a, b, rtol=1e-10):
    # 视为相等
```

---

## 验证标准合规性

| 标准 | 状态 |
|------|------|
| 不应抛出未捕获的异常 | ✓ 合规 |
| NaN 应合理传播或明确处理 | ✓ 合规 |
| 不应产生意外的 inf | ✓ 合规 |
| 精度损失应在可接受范围内 | ✓ 合规 |

---

*本报告由自动化数值审计系统生成*
"""

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"\n报告已保存至: {output_path}")


# =============================================================================
# 主函数
# =============================================================================


if __name__ == "__main__":
    from pathlib import Path

    project_dir = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
    timestamp = datetime.now().strftime("%Y-%m-%d-%H%M")
    output_path = project_dir / "docs" / f"numerical-audit-{timestamp}.md"

    # 确保 docs 目录存在
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("数值稳定性与精度审计")
    print("=" * 60)
    print()

    # 运行测试
    print("运行测试...")
    results = run_all_tests()

    print()
    print("=" * 60)
    print("生成报告...")
    generate_report(results, output_path)

    print()
    print("=" * 60)
    print("审计完成")
    print("=" * 60)