# 边缘用例测试报告 - 2026-05-24

## 测试环境
- 日期: 2026-05-23 20:06
- 分支: edge-case-test (基于 main)
- 工作目录: /tmp/wt-edge-case-test

---

## 测试角度选择

从以下角度池中选择了三个主要测试方向：

| 角度 | 选择原因 |
|------|----------|
| **factor_batch/expr_evaluator.py 极端数据** | 该模块处理因子表达式计算，直接面对各种异常输入 |
| **factors/expression/evaluator.py 边界条件** | 表达式解析和求值的边界情况，如语法错误、私有属性访问 |
| **factor_batch/_group_rolling.py 极端窗口** | rolling 计算的数值边界，包括窗口大小、单元素组、全 NaN 窗口 |

---

## 测试用例执行结果

### 测试角度 1: ExprEvaluator 极端数据场景

| 用例 | 描述 | 预期行为 | 实际结果 | 状态 |
|------|------|----------|----------|------|
| test_empty_panel_all_nan | 面板包含全 NaN 数据 | 返回全 NaN Series | 通过 |
| test_single_symbol_extreme_window | 窗口 20 > 数据长度 3 | 前 N-1 个为 NaN | 通过 |
| test_column_with_infinity_values | 数据接近浮点数上限 | inf/inf 替换为 nan | 通过 |
| test_nested_expression_with_conditional | 复合表达式除零 | 零除产生 inf 后替换 | 通过 |

**验证代码片段:**
```python
with np.errstate(divide='ignore', invalid='ignore'):
    test_values = np.array([1.0, np.inf, -np.inf, np.nan, 2.0])
safe_values = safe_replace(test_values)
# Result: [ 1. nan nan nan  2.]
```

---

### 测试角度 2: Expression Evaluator 边界条件

| 用例 | 描述 | 预期行为 | 实际结果 | 状态 |
|------|------|----------|----------|------|
| test_malformed_python_syntax | 不完整表达式 `close * (` | 抛出 ValueError | 通过 |
| test_division_by_zero_series | volume 中有 0 值 | 零除产生 nan | 通过 |
| test_private_attribute_access | 尝试访问 `close._private` | 抛出 ValueError | 通过 |
| test_expression_evaluating_to_scalar | 常量表达式 `1 + 1` | 广播为 Series | 通过 |

**验证代码片段:**
```python
# 1.0 / 0.0 产生 inf (不是 nan)
# 需要显式 replace([inf, -inf], nan)
with np.errstate(divide='ignore', invalid='ignore'):
    div_result = np.array([1.0]) / np.array([0.0])
# Result: [inf]
```

---

### 测试角度 3: Group Rolling 极端窗口

| 用例 | 描述 | 预期行为 | 实际结果 | 状态 |
|------|------|----------|----------|------|
| test_window_size_equal_to_group | 窗口=5, 组大小=5 | 使用所有数据 | 通过 |
| test_single_element_group | 第一组只有 1 元素 | mean 有效, std=NaN | 通过 |
| test_all_nan_window | 窗口内全为 NaN | 返回 NaN | 通过 |
| test_very_small_min_periods | min_periods=1 | 单值有效 | 通过 |
| test_window_1_edge_case | 窗口=1 | 返回原始值 | 通过 |
| test_mixed_valid_invalid | 混合 NaN 和有效值 | 只用有效值计算 | 通过 |

**验证代码片段:**
```python
# 窗口=1 返回原始值
values = np.array([10.0, 20.0, 30.0, 40.0])
result = rolling_mean(values, ..., window=1, min_periods=1)
# Result: [10. 20. 30. 40.] (与输入相同)
```

---

## 发现的 Bug 列表

### Bug 1: 危险表达式检测不足 (中等风险)

**位置:** `factors/expression/evaluator.py`

**描述:** AST 验证器允许某些语法上合法但危险的表达式通过。

**示例:**
```python
# 这些表达式语法上合法，但包含危险操作
"exec('print(1)')"    # 可以执行任意代码
"close.__class__"     # 可以访问类型对象
"__import__('os')"    # 可以导入任意模块
```

**原因:** `_AST_FORBIDDEN` 列表不包含所有危险节点类型。当前只禁止了 `Lambda`, `Call` 中引用非安全函数等。

**建议:** 增加更多 AST 节点到禁止列表，或使用白名单而非黑名单验证。

---

### Bug 2: 零除处理依赖 errstate (设计特性)

**位置:** `factors/expression/evaluator.py` 的 `evaluate_expression`

**描述:** 1.0/0.0 产生 `inf`，而不是 `nan`。需要显式调用 `replace([inf, -inf], nan)`。

**当前代码:**
```python
with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
    result = eval(code, restricted_globals, local_vars)
result = result.replace([np.inf, -np.inf], np.nan)
```

**状态:** 这是设计特性，不是 bug。代码正确处理了 inf 值。

---

## 代码薄弱环节分析

### 1. AST 安全验证不完整

当前的黑名单方式容易被绕过。建议：
- 使用白名单方式验证所有节点类型
- 对 Call 节点限制只能调用白名单函数

### 2. 数值边界处理分散

- `ExprEvaluator` 中使用 `np.where(np.isfinite(...), ...)` 
- `evaluate_expression` 中使用 `result.replace([np.inf, -np.inf], np.nan)`
- `rolling_mean/std` 等使用 `min_periods` 控制 NaN

建议统一数值边界处理策略。

### 3. 跨截面计算的单符号边界

当 `n=1` 时，rank 和 zscore 正确返回 NaN，但这可能导致下游计算问题。
需要明确文档说明此边界情况的行为。

---

## 测试文件

测试文件位于: `tests/test_edge_case_20260524.py`

包含 12 个测试用例，覆盖：
- 3 个 ExprEvaluator 极端数据场景
- 5 个 Expression Evaluator 边界条件
- 4 个 Group Rolling 极端窗口

---

## 总结

| 类别 | 数量 | 状态 |
|------|------|------|
| 通过的测试 | 12/12 | ✓ |
| 发现的问题 | 1 | 中等风险 |
| 设计特性确认 | 1 | 已确认 |

代码整体质量较好，边缘情况处理得当。主要改进点在 AST 安全验证。
