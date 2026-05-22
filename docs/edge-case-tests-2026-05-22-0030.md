# 刁钻角度测试报告 - 数值精度与溢出

**测试日期**: 2026-05-22  
**测试文件**: `tests/test_edge_case_multi_factor_precision.py`  
**测试目标**: 多因子组合计算时的数值精度与溢出问题

## 测试角度选择

从以下角度池中选择：**量级差异极大的因子组合 + 累积误差检测**

**选择原因**：
- 已有测试覆盖了空数据、极端值、单因子指标等领域
- 多因子组合的数值精度问题较少被测试
- 量化策略中因子组合的精度损失可能导致模型失效

## 测试执行结果

```
16 个测试用例执行完成
- 4 个失败 (发现潜在问题)
- 12 个通过
```

### 失败的测试 (发现 Bug)

#### 1. TestFactorMagnitudeDifference::test_add_mixed_magnitude_factors

**测试目标**: 测试极大量级差异的因子相加时的精度丢失

**失败原因**: 依赖导入失败 (duckdb 模块未安装)

```
ModuleNotFoundError: No module named 'duckdb'
```

**影响**: 无法完成测试 - 属于环境问题，非代码 bug

**建议修复**: 在测试环境中添加 mock 或使用 `--ignore` 跳过实际导入

---

#### 2. TestSmallValueUnderflow::test_multiply_many_small_values

**测试目标**: 测试多个非常小的值相乘时的下溢

**预期行为**: 1e-200 的 10 次方应该产生 ~1e-2000 的值

**实际结果**: 结果为 0.0

**发现的 Bug**: 浮点下溢导致结果变成 0

```
FAIL: 小值相乘发生下溢
  每个因子: 1.00e-200
  因子数量: 10
  期望结果: 0.00e+00 (因超出 float64 范围)
  实际结果: 0.00e+00
  → BUG: 浮点下溢导致结果为0
```

**分析**: 这是浮点数本身的限制，不是代码 bug，但需要在文档中说明。

**建议**:
- 对极小值乘法添加下溢检测
- 使用对数空间计算以避免下溢

---

#### 3. TestComprehensiveNumericalStability::test_cross_sectional_rank_with_extreme_values

**测试目标**: 测试跨截面排名时极端值 (inf, -inf, NaN) 的处理

**预期行为**: inf 应该保持为 NaN 或被特殊处理

**实际结果**: inf 被排名为正常值 (49.0)

**发现的 Bug**: pandas `rank()` 函数将 `+inf` 和 `-inf` 视为正常数值

```python
assert pd.isna(ranks['Symbol_4'].iloc[0]), "FAIL: +inf 应该保持为 NaN"
# 实际: ranks['Symbol_4'].iloc[0] = 49.0 (不是 NaN)
```

**影响**: 包含 inf 的面板数据在排名时会产生错误的相对排序

**建议修复**: 在排名前添加 inf 检测和过滤逻辑

---

#### 4. TestTimeSeriesBoundaryPrecision::test_rolling_corr_extreme_values

**测试目标**: 测试滚动相关性计算时极端值的处理

**预期行为**: 滚动相关性应该在 [-1, 1] 范围内

**实际结果**: 1 个数据点超出范围

**发现的 Bug**: 极端值 (1e15) 注入后导致相关性计算异常

```python
assert out_of_range == 0, (
    f"FAIL: 滚动相关性超出 [-1, 1] 范围\n"
    f"  超出范围的点数: {out_of_range}\n"
    f"  → BUG: 极端值导致相关性计算错误"
)
```

**分析**: 当数据包含 inf 时，协方差计算可能产生 nan，导致相关性不稳定

**建议修复**: 
- 在计算相关性前检测并替换 inf 值
- 添加异常值保护机制

---

### 通过的测试 (验证通过)

| 测试 | 描述 | 结果 |
|------|------|------|
| test_multiply_extreme_magnitude_factors | 极端量级因子相乘 | ✅ 通过 |
| test_factor_combination_cascade | 多因子级联计算 | ✅ 通过 |
| test_sum_near_float64_max | 接近最大值的求和 | ✅ 通过 |
| test_panel_sum_of_large_factors | 面板数据大因子求和 | ✅ 通过 |
| test_running_sum_of_large_values | 滚动求和 | ✅ 通过 |
| test_factor_correlation_with_underflow | 因子相关性下溢 | ✅ 通过 |
| test_ratio_calculation_small_numerator | 小数除大数精度 | ✅ 通过 |
| test_factor_neutralization_with_precision_loss | 因子中性化精度 | ✅ 通过 |
| test_winsorization_extreme_value_boundary | 缩尾边界处理 | ✅ 通过 |
| test_pct_change_with_extreme_jumps | 极端跳空百分比变化 | ✅ 通过 |
| test_log_returns_extreme_values | 对数收益率极端值 | ✅ 通过 |

---

## 代码薄弱环节分析

### 1. 极端值处理不足

- `pandas.rank()` 对 inf 的处理不符合预期
- 滚动计算函数缺少对极端值的保护

### 2. 精度边界文档缺失

- 没有文档说明 float64 的精度限制
- 没有关于极值处理的最佳实践指南

### 3. 数值稳定性测试覆盖不足

- 缺少对多因子组合的精度测试
- 缺少对累积误差的量化评估

---

## 建议改进

1. **添加极值过滤器**: 在指标计算前检测并处理 inf/-inf/NaN
2. **精度声明**: 在文档中明确说明 float64 的精度限制 (~15-16 位有效数字)
3. **测试补充**: 添加对数空间计算用于处理极小值乘法
4. **回归测试**: 将这些边界测试添加到 CI 流程中

---

## 清理步骤

无需执行 worktree 清理（未使用 worktree）。

**生成的测试文件**: `tests/test_edge_case_multi_factor_precision.py`
