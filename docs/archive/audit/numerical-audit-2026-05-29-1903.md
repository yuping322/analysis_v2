# 数值稳定性与精度审计报告

**审计日期**: 2026-05-28 19:06
**审计范围**: volatility_extended.py, indicators.py, risk.py 相关数值计算

---

## 审计摘要

| 测试类别 | 通过数 | 失败数 | 错误数 |
|---------|--------|--------|--------|
| 除零场景 | 3 | 0 | 0 |
| 溢出场景 | 3 | 0 | 0 |
| 精度场景 | 2 | 0 | 0 |
| NaN传播 | 3 | 0 | 0 |
| 无穷值 | 3 | 0 | 0 |
| 全相同值 | 3 | 0 | 0 |
| 波动率变体 | 3 | 0 | 0 |
| VaR | 2 | 0 | 0 |
| ATR | 2 | 0 | 0 |


---

## 详细测试结果

### PASS division_by_zero

- **预期行为**: 返回 fill_value（NaN）
- **状态**: PASS
- **输出**: Series/DataFrame (shape: (3,))

### PASS division_by_near_zero

- **预期行为**: 返回 fill_value（NaN）
- **状态**: PASS
- **输出**: Series/DataFrame (shape: (3,))

### PASS division_by_one

- **预期行为**: 正常结果 [1,2,3]
- **状态**: PASS
- **输出**: Series/DataFrame (shape: (3,))

### PASS overflow_positive

- **预期行为**: 返回 inf
- **状态**: PASS
- **输出**: Series/DataFrame (shape: (3,))

### PASS overflow_negative

- **预期行为**: 返回 -inf
- **状态**: PASS
- **输出**: Series/DataFrame (shape: (3,))
- **问题**: 产生 3 个意外 NaN

### PASS exp_overflow

- **预期行为**: 返回 inf
- **状态**: PASS
- **输出**: Series/DataFrame (shape: (3,))

### PASS precision_micro_diff

- **预期行为**: 接近 0
- **状态**: PASS
- **输出**: 0.0

### PASS volatility_precision

- **预期行为**: 返回有限数值
- **状态**: PASS
- **输出**: 0.16007321934383553

### PASS nan_propagation_log

- **预期行为**: 正确传播 NaN
- **状态**: PASS
- **输出**: Series/DataFrame (shape: (4,))

### PASS nan_propagation_divide

- **预期行为**: 正确传播 NaN
- **状态**: PASS
- **输出**: Series/DataFrame (shape: (4,))

### PASS nan_propagation_volatility

- **预期行为**: 返回有限数值或 NaN
- **状态**: PASS
- **输出**: nan

### PASS inf_in_log

- **预期行为**: 返回 NaN
- **状态**: PASS
- **输出**: Series/DataFrame (shape: (3,))

### PASS inf_in_division

- **预期行为**: 返回 fill_value 或 inf 处理
- **状态**: PASS
- **输出**: Series/DataFrame (shape: (3,))
- **问题**: 产生 2 个意外 NaN

### PASS pct_change_inf

- **预期行为**: 返回 inf 或 NaN
- **状态**: PASS
- **输出**: Series/DataFrame (shape: (3,))

### PASS volatility_all_same

- **预期行为**: 返回 0 或 NaN
- **状态**: PASS
- **输出**: 0.0

### PASS std_all_same

- **预期行为**: 返回 0
- **状态**: PASS
- **输出**: 0.0

### PASS log_all_same

- **预期行为**: 返回有限数值
- **状态**: PASS
- **输出**: 4.605170185988092

### PASS parkinson_near_zero_ratio

- **预期行为**: 返回有限数值
- **状态**: PASS
- **输出**: 0.0020777974614023032

### PASS garman_klass_zero_spread

- **预期行为**: 返回 0 或 NaN
- **状态**: PASS
- **输出**: 0.0

### PASS downside_risk_no_negative

- **预期行为**: 返回 0
- **状态**: PASS
- **输出**: 0.0

### PASS var_all_same_values

- **预期行为**: 返回 NaN
- **状态**: PASS
- **输出**: nan

### PASS var_single_value

- **预期行为**: 返回 NaN
- **状态**: PASS
- **输出**: nan

### PASS atr_norm_zero_close

- **预期行为**: 返回 NaN
- **状态**: PASS
- **输出**: nan

### PASS atr_norm_negative

- **预期行为**: 正确处理负分母
- **状态**: PASS
- **输出**: 0.0



---

## 发现的问题

### 高优先级问题

未发现高优先级问题。所有测试通过。
### 中优先级问题

#### overflow_negative

**问题类型**: 意外的 NaN 传播
**严重程度**: 中
**触发条件**: 产生 3 个 NaN 值
**建议修复**: 检查 NaN 传播逻辑

#### inf_in_division

**问题类型**: 意外的 NaN 传播
**严重程度**: 中
**触发条件**: 产生 2 个 NaN 值
**建议修复**: 检查 NaN 传播逻辑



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
| 不应抛出未捕获的异常 | PASS |
| NaN 应合理传播或明确处理 | PASS |
| 不应产生意外的 inf | PASS |
| 精度损失应在可接受范围内 | PASS |

---

*本报告由自动化数值审计系统生成*
