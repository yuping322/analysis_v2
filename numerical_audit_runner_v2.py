"""
数值稳定性与精度审计 - V2

测试关键数值操作：除法、对数、标准差、方差等
"""

import numpy as np
import pandas as pd
from datetime import datetime

def run_numerical_audit():
    """执行数值稳定性审计"""
    results = []
    timestamp = datetime.now().strftime("%Y-%m-%d-%H%M")
    
    # ============== 测试场景 ==============
    test_scenarios = {
        "zero_denominator": {
            "description": "除数为零",
            "test_cases": [
                ("zero", np.array([10.0, 0.0, 10.0])),
                ("all_zero", np.array([0.0, 0.0, 0.0])),
                ("near_zero", np.array([10.0, 1e-15, 10.0])),
            ]
        },
        "overflow": {
            "description": "数值溢出",
            "test_cases": [
                ("max_float", np.array([1.0, 1e308, 1.0])),
                ("neg_max_float", np.array([1.0, -1e308, 1.0])),
                ("inf_input", np.array([1.0, np.inf, 1.0])),
                ("neg_inf_input", np.array([1.0, -np.inf, 1.0])),
            ]
        },
        "precision": {
            "description": "精度测试",
            "test_cases": [
                ("tiny_diff_1", np.array([1.0000000001, 1.0, 1.0000000001])),
                ("tiny_diff_2", np.array([1.0000000002, 1.0, 1.0000000002])),
                ("large_values", np.array([1e15, 1e15, 1e15])),
            ]
        },
        "nan_propagation": {
            "description": "NaN传播",
            "test_cases": [
                ("single_nan", np.array([1.0, np.nan, 1.0])),
                ("all_nan", np.array([np.nan, np.nan, np.nan])),
            ]
        },
        "constant_values": {
            "description": "常数输入（标准差=0）",
            "test_cases": [
                ("all_same", np.array([100.0, 100.0, 100.0])),
                ("two_same_one_diff", np.array([100.0, 100.0, 101.0])),
            ]
        },
    }
    
    # ============== 核心数值测试 ==============
    
    def test_safe_divide(numerator, denominator):
        """测试 safe_divide 逻辑"""
        with np.errstate(divide='ignore', invalid='ignore'):
            result = np.where(denominator == 0, np.nan, numerator / denominator)
        return result
    
    def test_log_ratio(high, low):
        """测试对数比值"""
        with np.errstate(divide='ignore', invalid='ignore'):
            ratio = np.where(low == 0, np.nan, high / low)
            ratio = np.clip(ratio, 1e-10, None)
            log_ratio = np.log(ratio)
        return log_ratio
    
    def test_std_calculation(values):
        """测试标准差计算"""
        valid = values[~np.isnan(values)]
        if len(valid) < 2:
            return np.nan
        return np.std(valid, ddof=1)
    
    def test_downside_std(values):
        """测试下行标准差"""
        negative = values[values < 0]
        if len(negative) < 2:
            return 0.0
        return negative.std()
    
    def test_garman_klass(open_prices, high, low, close):
        """测试Garman-Klass波动率"""
        with np.errstate(divide='ignore', invalid='ignore', log='ignore'):
            hl_ratio = np.where(low == 0, np.nan, high / low)
            co_ratio = np.where(open_prices == 0, np.nan, close / open_prices)
            hl_ratio = np.clip(hl_ratio, 1e-10, None)
            co_ratio = np.clip(co_ratio, 1e-10, None)
            log_hl = np.log(hl_ratio) ** 2
            log_co = np.log(co_ratio) ** 2
            gk = 0.5 * log_hl - (2 * np.log(2) - 1) * log_co
        return gk
    
    # ============== 执行测试 ==============
    
    for scenario_name, scenario_info in test_scenarios.items():
        for case_name, test_array in scenario_info["test_cases"]:
            test_id = f"{scenario_name}_{case_name}"
            
            # 测试1: 除法操作
            try:
                denom = np.array([1.0, 2.0, 3.0])
                if "zero" in case_name:
                    denom = np.array([1.0, 0.0, 3.0])
                result = test_safe_divide(test_array, denom)
                has_nan = np.any(np.isnan(result))
                has_inf = np.any(np.isinf(result))
                issues = []
                if has_inf and not np.isinf(result[1]):
                    issues.append("unexpected_inf")
                results.append({
                    "test_id": test_id,
                    "operation": "safe_divide",
                    "description": f"{scenario_info['description']}: {case_name}",
                    "input_sample": str(test_array[:3]),
                    "has_nan": has_nan,
                    "has_inf": has_inf,
                    "issues": "; ".join(issues) if issues else "none",
                })
            except Exception as e:
                results.append({
                    "test_id": test_id,
                    "operation": "safe_divide",
                    "description": f"{scenario_info['description']}: {case_name}",
                    "input_sample": str(test_array[:3]),
                    "has_nan": False,
                    "has_inf": False,
                    "issues": f"EXCEPTION: {str(e)}",
                })
            
            # 测试2: 对数运算
            try:
                high = test_array
                low = np.array([0.9, 1.0, 0.8])
                result = test_log_ratio(high, low)
                has_nan = np.any(np.isnan(result))
                has_inf = np.any(np.isinf(result))
                issues = []
                if has_inf:
                    issues.append("inf_in_log")
                results.append({
                    "test_id": test_id,
                    "operation": "log_ratio",
                    "description": f"{scenario_info['description']}: {case_name}",
                    "input_sample": str(test_array[:3]),
                    "has_nan": has_nan,
                    "has_inf": has_inf,
                    "issues": "; ".join(issues) if issues else "none",
                })
            except Exception as e:
                results.append({
                    "test_id": test_id,
                    "operation": "log_ratio",
                    "description": f"{scenario_info['description']}: {case_name}",
                    "input_sample": str(test_array[:3]),
                    "has_nan": False,
                    "has_inf": False,
                    "issues": f"EXCEPTION: {str(e)}",
                })
            
            # 测试3: 标准差计算
            try:
                result = test_std_calculation(test_array)
                has_nan = np.isnan(result)
                has_inf = np.isinf(result)
                issues = []
                if np.all(test_array == test_array[0]) and not has_nan and not has_inf:
                    issues.append("constant_input_should_yield_zero")
                results.append({
                    "test_id": test_id,
                    "operation": "std_calculation",
                    "description": f"{scenario_info['description']}: {case_name}",
                    "input_sample": str(test_array[:3]),
                    "has_nan": has_nan,
                    "has_inf": has_inf,
                    "issues": "; ".join(issues) if issues else "none",
                })
            except Exception as e:
                results.append({
                    "test_id": test_id,
                    "operation": "std_calculation",
                    "description": f"{scenario_info['description']}: {case_name}",
                    "input_sample": str(test_array[:3]),
                    "has_nan": False,
                    "has_inf": False,
                    "issues": f"EXCEPTION: {str(e)}",
                })
            
            # 测试4: 下行标准差
            try:
                returns = test_array - 100.0  # 转换为收益率形式
                result = test_downside_std(returns)
                has_nan = np.isnan(result)
                has_inf = np.isinf(result)
                issues = []
                results.append({
                    "test_id": test_id,
                    "operation": "downside_std",
                    "description": f"{scenario_info['description']}: {case_name}",
                    "input_sample": str(test_array[:3]),
                    "has_nan": has_nan,
                    "has_inf": has_inf,
                    "issues": "; ".join(issues) if issues else "none",
                })
            except Exception as e:
                results.append({
                    "test_id": test_id,
                    "operation": "downside_std",
                    "description": f"{scenario_info['description']}: {case_name}",
                    "input_sample": str(test_array[:3]),
                    "has_nan": False,
                    "has_inf": False,
                    "issues": f"EXCEPTION: {str(e)}",
                })
            
            # 测试5: Garman-Klass
            try:
                open_prices = np.array([100.0, 101.0, 99.0])
                high = test_array
                low = open_prices - 1.0
                close = open_prices + 1.0
                result = test_garman_klass(open_prices, high, low, close)
                has_nan = np.any(np.isnan(result))
                has_inf = np.any(np.isinf(result))
                issues = []
                if has_inf:
                    issues.append("inf_in_gk")
                results.append({
                    "test_id": test_id,
                    "operation": "garman_klass",
                    "description": f"{scenario_info['description']}: {case_name}",
                    "input_sample": str(test_array[:3]),
                    "has_nan": has_nan,
                    "has_inf": has_inf,
                    "issues": "; ".join(issues) if issues else "none",
                })
            except Exception as e:
                results.append({
                    "test_id": test_id,
                    "operation": "garman_klass",
                    "description": f"{scenario_info['description']}: {case_name}",
                    "input_sample": str(test_array[:3]),
                    "has_nan": False,
                    "has_inf": False,
                    "issues": f"EXCEPTION: {str(e)}",
                })
    
    # ============== 生成报告 ==============
    
    df_results = pd.DataFrame(results)
    
    # 统计问题
    issues_df = df_results[df_results["issues"] != "none"]
    nan_count = df_results[df_results["has_nan"] == True].shape[0]
    inf_count = df_results[df_results["has_inf"] == True].shape[0]
    exception_count = issues_df[issues_df["issues"].str.contains("EXCEPTION", na=False)].shape[0]
    
    report = f"""# 数值稳定性与精度审计报告

生成时间: {timestamp}

## 审计摘要

- 总测试数: {len(df_results)}
- NaN 产生数: {nan_count} ({nan_count/len(df_results)*100:.1f}%)
- Inf 产生数: {inf_count} ({inf_count/len(df_results)*100:.1f}%)
- 异常数: {exception_count}

## 数值问题分析

### 1. 除法操作 (safe_divide)
"""
    
    # 按操作分组分析
    for op in ["safe_divide", "log_ratio", "std_calculation", "downside_std", "garman_klass"]:
        op_results = df_results[df_results["operation"] == op]
        op_issues = op_results[op_results["issues"] != "none"]
        
        report += f"\n#### {op}\n"
        report += f"- 测试数: {len(op_results)}\n"
        report += f"- 问题数: {len(op_issues)}\n"
        
        if len(op_issues) > 0:
            report += "\n**发现问题:**\n"
            for _, row in op_issues.iterrows():
                report += f"- {row['test_id']}: {row['issues']}\n"
    
    report += f"""
## 已知数值风险

### 高风险操作

1. **对数运算**: 当输入接近0或为负数时，会产生NaN或Imaginary结果
   - 建议: 使用 `np.errstate(divide='ignore', invalid='ignore')` 包装
   - 建议: 输入值 clip 到最小阈值 (如 1e-10)

2. **除法运算**: 分母为0或接近0时产生inf
   - 建议: 使用 `safe_divide` 函数处理
   - 建议: 添加阈值判断 `np.where(denominator < eps, np.nan, ...)`

3. **标准差计算**: 常数序列产生0标准差
   - 风险: 后续除法操作可能产生inf
   - 建议: 零标准差时返回NaN而非0

4. **Garman-Klass波动率**: 涉及对数和幂运算，数值误差可能累积
   - 建议: 使用 `np.maximum(gk, 0)` 确保非负

### 中等风险操作

5. **Parkinson波动率**: log(H/L) 可能在极端值时数值不稳定
   - 建议: clip ratio 到 [1e-10, 1e10]

6. **下行标准差**: 当窗口内负收益少于2个时返回0
   - 风险: 与NaN处理不一致
   - 建议: 统一返回NaN

7. **Sharpe比率**: 除以接近0的标准差
   - 建议: 添加阈值判断 `where(std >= 1e-10, result, np.nan)`

## 建议修复方案

### 1. safe_divide 增强 (已实现于 core/utils.py)
```python
def safe_divide(a, b, fill_value=np.nan):
    with np.errstate(divide='ignore', invalid='ignore'):
        result = a / b
        result = np.where(np.abs(b) < 1e-10, fill_value, result)
    return result
```

### 2. 对数运算安全包装
```python
def safe_log(x, min_val=1e-10):
    x = np.clip(np.abs(x), min_val, None)
    return np.log(x)
```

### 3. 夏普比率防除零
```python
ann_std_safe = ann_std.replace(0, np.nan)
result = np.where(ann_std_safe >= 1e-10, (ann_mean - rf) / ann_std_safe, np.nan)
```

### 4. Garman-Klass负值保护
```python
gk_mean = np.maximum(gk_mean, 0)
result = np.sqrt(gk_mean) * np.sqrt(252)
```

## 测试详情

| Test ID | Operation | Description | Has NaN | Has Inf | Issues |
|---------|-----------|-------------|---------|---------|--------|
"""
    
    for _, row in df_results.iterrows():
        issues_str = row['issues'][:50] + "..." if len(str(row['issues'])) > 50 else row['issues']
        report += f"| {row['test_id']} | {row['operation']} | {row['description'][:30]} | {row['has_nan']} | {row['has_inf']} | {issues_str} |\n"
    
    return report, df_results

if __name__ == "__main__":
    report, df = run_numerical_audit()
    timestamp = datetime.now().strftime("%Y-%m-%d-%H%M")
    
    # 保存报告
    report_path = f"/sessions/sharp-tender-bohr/mnt/analysis_v2/docs/numerical-audit-{timestamp}.md"
    with open(report_path, "w") as f:
        f.write(report)
    
    # 保存CSV
    csv_path = f"/sessions/sharp-tender-bohr/mnt/analysis_v2/docs/numerical-audit-{timestamp}.csv"
    df.to_csv(csv_path, index=False)
    
    print(f"Report saved: {report_path}")
    print(report)
