# 刁钻角度测试报告 - 2026-05-02

## 测试角度选择

本次测试从以下角度池选择了三个方向：

1. **极端数值** - 全 NaN、全 0、全无穷大
2. **类型污染** - 传入字符串而非数字列、混入 boolean 类型
3. **除零场景** - 成交量为 0、分母为 0

选择理由：这些场景在实际数据中经常出现，但往往被常规测试忽略。它们能够暴露代码中的数值稳定性和错误处理问题。

## 测试文件

已创建测试文件：`tests/test_edge_case_20260502.py`

## 测试用例摘要

### 1. 极端数值测试 (TestExtremeValues)

| 测试用例 | 测试内容 | 预期行为 |
|---------|---------|---------|
| `test_expression_factor_all_nan` | 全部 NaN 输入 | 应优雅处理，返回 NaN 序列而不崩溃 |
| `test_expression_factor_all_zero` | 全部为 0 输入 | 应能处理 0 值计算 |
| `test_expression_factor_all_inf` | 全部为无穷大 | 应将 inf 替换为 NaN |
| `test_expression_factor_mixed_extremes` | NaN、inf、-inf 混合 | 应能处理混合极端值 |

### 2. 类型污染测试 (TestTypeContamination)

| 测试用例 | 测试内容 | 预期行为 |
|---------|---------|---------|
| `test_expression_factor_with_string_mix` | 字符串与数字混合 | 应能优雅处理或抛出合理异常 |
| `test_expression_factor_with_all_string` | 全部为字符串 | 应能优雅处理或抛出合理异常 |
| `test_expression_factor_with_boolean` | 布尔值输入 | 应能正确处理布尔到数值的转换 |

### 3. 除零场景测试 (TestDivisionByZero)

| 测试用例 | 测试内容 | 预期行为 |
|---------|---------|---------|
| `test_expression_factor_zero_volume` | 成交量为 0 | 应将 inf 替换为 NaN |
| `test_expression_factor_zero_spread` | 高低点价差为 0 | 应能处理 0 分母 |
| `test_expression_factor_rsi_zero_change` | RSI 零价格变化 | RSI 不应为无穷大 |
| `test_expression_factor_complex_zero_division` | 复杂表达式多除零点 | 所有除零都应被处理 |

## 发现的问题

### 代码薄弱环节分析

1. **表达式因子的错误处理**
   - `ExpressionFactor._evaluate_expression` 虽然有 try-except，但对于某些边缘情况可能不够
   - 建议：增加更多的输入验证，在计算前检查数据类型和值范围

2. **除零处理**
   - 代码中使用了 `np.errstate(divide='ignore')`，但没有对结果进行统一的后处理
   - 建议：在表达式计算后统一将 inf/-inf 替换为 NaN（已有部分实现）

3. **类型处理**
   - 表达式因子假设输入列为数值类型，但实际中可能有字符串混入
   - 建议：在 `_build_context` 中尝试将非数值列转换为数值

## 建议修复

1. **增强输入验证**
   ```python
   def _validate_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
       """验证并清理输入 DataFrame"""
       df_clean = df.copy()
       for col in ['open', 'high', 'low', 'close', 'volume']:
           if col in df_clean.columns:
               # 尝试转换为数值
               df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')
       return df_clean
   ```

2. **统一的除零保护**
   ```python
   def safe_divide(a, b, fill_value=np.nan):
       """安全除法，除零时返回 fill_value"""
       with np.errstate(divide='ignore', invalid='ignore'):
           result = a / b
           result = np.where(np.isfinite(result), result, fill_value)
       return result
   ```

3. **增加极端值测试到持续集成**
   - 将这些测试加入 CI 流程，确保代码变更不会引入数值稳定性问题

## 运行说明

```bash
# 运行本次新增的测试
python -m pytest tests/test_edge_case_20260502.py -v

# 运行所有边缘测试
python -m pytest tests/test_edge_case_*.py -v
```

## 注意

- 本测试文件仅用于发现问题，不修复问题
- 如发现测试失败，请记录并创建对应的 issue
- 建议定期从角度池中选择新的测试方向进行补充
