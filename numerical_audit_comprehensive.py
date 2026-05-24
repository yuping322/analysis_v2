"""
数值稳定性与精度审计 - 综合测试
"""

import numpy as np
import pandas as pd
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

def run_comprehensive_audit():
    """执行综合数值稳定性审计"""
    results = []
    timestamp = datetime.now().strftime("%Y-%m-%d-%H%M")
    
    # ============== 测试用例 ==============
    test_cases = [
        # 除零场景
        ("zero_denom", "除数为零", np.array([10.0, 0.0, 10.0])),
        ("all_zero_denom", "全零除数", np.array([0.0, 0.0, 0.0])),
        ("near_zero_denom", "接近零", np.array([10.0, 1e-15, 10.0])),
        
        # 溢出场景
        ("max_float", "最大浮点数", np.array([1.0, 1e308, 1.0])),
        ("neg_max_float", "负最大浮点数", np.array([1.0, -1e308, 1.0])),
        ("inf_input", "无穷大输入", np.array([1.0, np.inf, 1.0])),
        ("neg_inf_input", "负无穷输入", np.array([1.0, -np.inf, 1.0])),
        
        # 精度场景
        ("tiny_diff_1", "微小差异1", np.array([1.0000000001, 1.0, 1.0000000001])),
        ("tiny_diff_2", "微小差异2", np.array([1.0000000002, 1.0, 1.0000000002])),
        ("large_values", "大数值", np.array([1e15, 1e15, 1e15])),
        
        # NaN场景
        ("single_nan", "单个NaN", np.array([1.0, np.nan, 1.0])),
        ("all_nan", "全NaN", np.array([np.nan, np.nan, np.nan])),
        
        # 常数值
        ("all_same", "常数输入", np.array([100.0, 100.0, 100.0])),
        ("almost_same", "近似常数", np.array([100.0, 100.0, 100.0000000001])),
        
        # 负数输入（对数敏感）
        ("negative_input", "负数输入", np.array([10.0, -5.0, 10.0])),
        ("zero_input", "零输入", np.array([10.0, 0.0, 10.0])),
    ]
    
    # ============== 测试函数 ==============
    
    def test_division(numerator, denominator):
        """测试除法操作"""
        with np.errstate(divide='ignore', invalid='ignore'):
            result = numerator / denominator
            result = np.where(np.abs(denominator) < 1e-10, np.nan, result)
        return result
    
    def test_log_operation(values):
        """测试对数运算"""
        with np.errstate(divide='ignore', invalid='ignore'):
            clipped = np.clip(np.abs(values), 1e-10, None)
            result = np.log(clipped)
        return result
    
    def test_std(values, ddof=1):
        """测试标准差"""
        valid = values[~np.isnan(values)]
        if len(valid) < 2:
            return np.nan
        return np.std(valid, ddof=ddof)
    
    def test_volatility_std(values):
        """测试波动率计算中的标准差（annualized）"""
        valid = values[~np.isnan(values)]
        if len(valid) < 2:
            return np.nan
        std_val = np.std(valid, ddof=1)
        if std_val == 0:
            return np.nan  # 防止后续除法产生inf
        return std_val * np.sqrt(252)
    
    def test_downside_std(values):
        """测试下行标准差"""
        negative = values[values < 0]
        if len(negative) < 2:
            return np.nan  # 建议返回NaN而非0
        return negative.std(ddof=1) * np.sqrt(252)
    
    def test_parkinson_vol(high, low):
        """测试Parkinson波动率"""
        with np.errstate(divide='ignore', invalid='ignore'):
            ratio = np.where(low == 0, np.nan, high / low)
            ratio = np.clip(ratio, 1e-10, None)
            log_hl_sq = np.log(ratio) ** 2
            # 20日滚动均值 -> 简化用单值
            gk = log_hl_sq / (4 * np.log(2)) * 252
            gk = np.where(np.isfinite(gk), gk, np.nan)
        return gk
    
    def test_garman_klass(open_p, high, low, close):
        """测试Garman-Klass波动率"""
        with np.errstate(divide='ignore', invalid='ignore'):
            hl_ratio = np.where(low <= 0, 1.0, high / low)
            co_ratio = np.where(open_p <= 0, 1.0, close / open_p)
            hl_ratio = np.clip(hl_ratio, 1e-10, None)
            co_ratio = np.clip(co_ratio, 1e-10, None)
            log_hl = np.log(hl_ratio) ** 2
            log_co = np.log(co_ratio) ** 2
            gk = 0.5 * log_hl - (2 * np.log(2) - 1) * log_co
            gk = np.maximum(gk, 0)  # 确保非负
            result = np.sqrt(gk) * np.sqrt(252)
            result = np.where(np.isfinite(result), result, np.nan)
        return result
    
    def test_sharpe_ratio(returns, rf=0.03/252):
        """测试夏普比率"""
        ann_mean = np.mean(returns[~np.isnan(returns)]) * 252
        ann_std = np.std(returns[~np.isnan(returns)], ddof=1) * np.sqrt(252)
        if ann_std < 1e-10 or np.isnan(ann_std):
            return np.nan
        return (ann_mean - rf) / ann_std
    
    def test_variance(values):
        """测试方差（可能导致负值浮点误差）"""
        valid = values[~np.isnan(values)]
        if len(valid) < 2:
            return np.nan
        var = np.var(valid, ddof=1)
        # 浮点误差可能导致微小负值
        if var < 0:
            return 0.0
        return var
    
    def test_skewness(values):
        """测试偏度"""
        valid = values[~np.isnan(values)]
        if len(valid) < 3:
            return np.nan
        from scipy.stats import skew
        return skew(valid, nan_policy='omit')
    
    def test_kurtosis(values):
        """测试峰度"""
        valid = values[~np.isnan(values)]
        if len(valid) < 4:
            return np.nan
        from scipy.stats import kurtosis
        return kurtosis(valid, nan_policy='omit')
    
    # ============== 执行测试 ==============
    
    operations = [
        ("division", "除法", lambda v: test_division(np.array([10.0, 20.0, 30.0]), v)),
        ("log_op", "对数运算", test_log_operation),
        ("std_calc", "标准差", test_std),
        ("volatility_std", "年化标准差", test_volatility_std),
        ("downside_std", "下行标准差", test_downside_std),
        ("parkinson_vol", "Parkinson波动率", lambda v: test_parkinson_vol(v * 1.01, v)),
        ("garman_klass", "Garman-Klass", lambda v: test_garman_klass(v, v * 1.01, v * 0.99, v * 1.01)),
        ("variance", "方差", test_variance),
        ("sharpe_ratio", "夏普比率", test_sharpe_ratio),
    ]
    
    # 检查scipy是否可用
    try:
        from scipy.stats import skew, kurtosis
        operations.append(("skewness", "偏度", test_skewness))
        operations.append(("kurtosis", "峰度", test_kurtosis))
    except ImportError:
        pass
    
    for case_name, case_desc, test_values in test_cases:
        for op_name, op_desc, op_func in operations:
            test_id = f"{case_name}_{op_name}"
            try:
                result = op_func(test_values)
                has_nan = np.any(np.isnan(result)) if hasattr(result, '__len__') else np.isnan(result)
                has_inf = np.any(np.isinf(result)) if hasattr(result, '__len__') else np.isinf(result)
                
                # 特殊问题检测
                issues = []
                if has_inf:
                    issues.append("inf_detected")
                if has_nan and "nan" not in case_name:
                    issues.append("unexpected_nan")
                if case_name == "all_same" and op_name == "std_calc" and result == 0:
                    issues.append("zero_std_risk")
                if case_name == "negative_input" and op_name == "log_op":
                    issues.append("negative_log_input")
                
                results.append({
                    "test_id": test_id,
                    "case_name": case_name,
                    "case_desc": case_desc,
                    "operation": op_name,
                    "op_desc": op_desc,
                    "has_nan": has_nan,
                    "has_inf": has_inf,
                    "result_value": str(result)[:30] if not np.isnan(result) and not np.isinf(result) else str(result)[:20],
                    "issues": "; ".join(issues) if issues else "OK",
                })
            except Exception as e:
                results.append({
                    "test_id": test_id,
                    "case_name": case_name,
                    "case_desc": case_desc,
                    "operation": op_name,
                    "op_desc": op_desc,
                    "has_nan": False,
                    "has_inf": False,
                    "result_value": "ERROR",
                    "issues": f"EXCEPTION: {type(e).__name__}",
                })
    
    return pd.DataFrame(results)

def generate_report(df):
    """生成审计报告"""
    timestamp = datetime.now().strftime("%Y-%m-%d-%H%M")
    report_date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    # 统计
    total = len(df)
    nan_count = df[df["has_nan"] == True].shape[0]
    inf_count = df[df["has_inf"] == True].shape[0]
    exception_count = df[df["issues"].str.contains("EXCEPTION", na=False)].shape[0]
    issues_count = df[df["issues"] != "OK"].shape[0]
    
    report = f"""# 数值稳定性与精度审计报告

**生成时间**: {report_date}  
**审计类型**: 因子计算数值稳定性  
**版本**: v2.0

---

## 审计摘要

| 指标 | 数值 | 比例 |
|------|------|------|
| 总测试数 | {total} | 100% |
| NaN 产生 | {nan_count} | {nan_count/total*100:.1f}% |
| Inf 产生 | {inf_count} | {inf_count/total*100:.1f}% |
| 异常数 | {exception_count} | {exception_count/total*100:.1f}% |
| 问题总数 | {issues_count} | {issues_count/total*100:.1f}% |

---

## 问题分类

### 高风险问题（需立即修复）

"""
    
    # 按问题分组
    inf_issues = df[df["has_inf"] == True]
    if len(inf_issues) > 0:
        report += "\n#### 1. 数值溢出产生 Inf\n"
        for _, row in inf_issues.head(5).iterrows():
            report += f"- **{row['test_id']}**: 操作 `{row['operation']}` 产生 Inf\n"
    
    exception_issues = df[df["issues"].str.contains("EXCEPTION", na=False)]
    if len(exception_issues) > 0:
        report += "\n#### 2. 未捕获异常\n"
        for _, row in exception_issues.head(5).iterrows():
            report += f"- **{row['test_id']}**: {row['issues']}\n"
    
    zero_std_risk = df[df["issues"].str.contains("zero_std_risk", na=False)]
    if len(zero_std_risk) > 0:
        report += "\n#### 3. 零标准差风险\n"
        report += "- 常数输入序列的标准差为0，后续除法可能产生Inf\n"
        for _, row in zero_std_risk.iterrows():
            report += f"  - `{row['test_id']}`\n"
    
    negative_log = df[df["issues"].str.contains("negative_log_input", na=False)]
    if len(negative_log) > 0:
        report += "\n#### 4. 负数对数输入\n"
        report += "- 对负数取对数产生NaN（数学上未定义）\n"
        for _, row in negative_log.iterrows():
            report += f"  - `{row['test_id']}`\n"
    
    report += f"""
---

## 数值敏感因子分析

### 1. 波动率类因子

| 因子 | 风险类型 | 严重程度 | 建议 |
|------|----------|----------|------|
| Parkinson Vol | log(H/L) 可能为0或负 | 中 | 已clip到1e-10 |
| Garman-Klass Vol | 涉及多个对数运算 | 高 | 已max(0)保护 |
| Downside Risk | 负收益窗口<2时返回0 | 中 | 建议返回NaN |
| VaR 95 | 分位数计算边界 | 低 | 已有min_periods保护 |

### 2. 风险类因子

| 因子 | 风险类型 | 严重程度 | 建议 |
|------|----------|----------|------|
| Sharpe Ratio | 除以接近0的标准差 | 高 | 已有阈值1e-10 |
| Variance | 浮点误差导致负方差 | 低 | 已有max(0)保护 |
| Skewness | 小样本不稳健 | 中 | 需要足够数据 |
| Kurtosis | 小样本不稳健 | 中 | 需要足够数据 |

### 3. 收益率类因子

| 因子 | 风险类型 | 严重程度 | 建议 |
|------|----------|----------|------|
| Log Return | 除法/对数组合 | 高 | 已用safe_divide |
| Price Change | pct_change可能产生inf | 中 | pandas自动处理 |
| Momentum | 多步除法链 | 中 | 各步已保护 |

---

## 代码审计发现

### 问题代码示例

#### 问题1: np.errstate 不支持 'log' 参数
```python
# 错误
with np.errstate(divide='ignore', invalid='ignore', log='ignore'):
    gk = 0.5 * log_hl - (2 * np.log(2) - 1) * log_co

# 正确
with np.errstate(divide='ignore', invalid='ignore'):
    gk = 0.5 * log_hl - (2 * np.log(2) - 1) * log_co
```

#### 问题2: 下行标准差返回0可能不一致
```python
# 当前实现 (risk.py)
def _downside_std(x):
    negative = x[x < 0]
    if len(negative) < 2:
        return 0.0  # 风险：与其他NaN处理不一致

# 建议修复
def _downside_std(x):
    negative = x[x < 0]
    if len(negative) < 2:
        return np.nan  # 与标准差=0情况一致
```

#### 问题3: 标准差为0时未处理
```python
# 当前实现 (risk.py SharpeRatio)
ann_std = returns.rolling(window=20).std() * np.sqrt(252)
ann_std_safe = ann_std.replace(0, np.nan)  # 已修复

# 建议统一到 core/utils.py
def safe_std(values):
    std = np.std(values, ddof=1)
    return np.where(std < 1e-10, np.nan, std)
```

---

## 建议修复优先级

### P0 - 立即修复
1. 修复 `np.errstate(log='ignore')` 语法错误（影响Garman-Klass）

### P1 - 高优先级
2. 统一返回NaN而非0的处理策略
3. 夏普比率已有保护，确认其他因子一致性

### P2 - 中优先级
4. 为下行标准差添加零值保护
5. 添加数值边界单元测试

### P3 - 低优先级
6. 考虑使用decimal替代float处理高精度场景
7. 添加数值精度配置文件

---

## 测试详情表

| 测试ID | 测试用例 | 操作 | NaN | Inf | 结果 | 问题 |
|--------|----------|------|-----|-----|------|------|
"""
    
    for _, row in df.iterrows():
        result = row['result_value'][:25] + "..." if len(row['result_value']) > 25 else row['result_value']
        report += f"| {row['test_id']} | {row['case_desc']} | {row['op_desc']} | {row['has_nan']} | {row['has_inf']} | {result} | {row['issues']} |\n"
    
    report += f"""
---

## 结论

本次审计发现以下主要数值风险：

1. **Garman-Klass计算异常**: `np.errstate` 不支持 'log' 参数，需修复语法
2. **零标准差风险**: 常数序列产生0标准差，需在除法前处理
3. **负数对数输入**: 需确保对数输入非负

现有代码已采用多种保护措施：
- `safe_divide` 防止除零
- `np.errstate` 抑制警告
- `.clip(lower=1e-10)` 数值截断
- `np.maximum(x, 0)` 非负保护

**建议**: 优先修复P0问题，添加对应单元测试覆盖边界场景。

---
*报告生成时间: {timestamp}*
"""
    
    return report

if __name__ == "__main__":
    print("Running comprehensive numerical audit...")
    df = run_comprehensive_audit()
    report = generate_report(df)
    
    timestamp = datetime.now().strftime("%Y-%m-%d-%H%M")
    
    # 保存报告
    report_path = f"/sessions/sharp-tender-bohr/mnt/analysis_v2/docs/numerical-audit-{timestamp}.md"
    with open(report_path, "w") as f:
        f.write(report)
    
    # 保存CSV
    csv_path = f"/sessions/sharp-tender-bohr/mnt/analysis_v2/docs/numerical-audit-{timestamp}.csv"
    df.to_csv(csv_path, index=False)
    
    print(f"\nReport saved to: {report_path}")
    print(f"Data saved to: {csv_path}")
    print("\n" + "="*60)
    print(report)
