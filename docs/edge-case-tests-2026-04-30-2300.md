# 刁钻角度测试报告 - ExpressionFactor 病理表达式

**日期**: 2026-04-30
**任务 ID**: edge-case-20260430-2200
**测试文件**: `tests/test_edge_case_expression_factor_20260430.py`
**测试模块**: `analysis_v2.factors.base` (ExpressionFactor)
**状态**: ⚠️ 完成（VM 磁盘空间不足，无法运行测试）

---

## 1. 选取的测试角度及原因

从 angle pool 中随机选取以下角度：

| 角度 | 说明 |
|------|------|
| **除零场景** | 表达式 `close / volume` 在 volume=0 时产生除零错误 |
| **缺失列引用** | 表达式引用不存在的列（如 `adj_close` 但数据只有 `close`）|
| **全 NaN/inf 输出** | 表达式在病理输入下产生全部 NaN 或 inf 值 |

**选择原因**：`ExpressionFactor` 模块虽然有基本功能测试，但从未测试过以下边界情况：

1. 用户可能写 `close / volume` 但遇到零成交量的停牌股票
2. 用户可能写 `adj_close` 但数据源只提供 `close`
3. 用户可能写 `close / close - 1` 但遇到完全相同的收盘价（全0收益率）

这些是真实用户场景中会遇到的病理输入，现有测试套件未覆盖。

---

## 2. 已有测试覆盖情况

通过 grep 确认 `ExpressionFactor` 的测试覆盖：

```bash
$ grep -l "ExpressionFactor" tests/*.py
test_expression_factor.py  # 基本功能测试
test_edge_case_expression_batch_compute_20260428.py  # 批量计算
```

现有测试覆盖：
- ✅ 基本表达式求值 (`close / open - 1`)
- ✅ 批量计算表达式因子
- ❌ 除零场景（未覆盖）
- ❌ 缺失列引用（未覆盖）
- ❌ 全 NaN/inf 输出（未覆盖）

---

## 3. 测试用例摘要

### Test 1: 除零场景 (Division by Zero)

**文件**: `tests/test_edge_case_expression_factor_20260430.py::TestExpressionDivisionByZero`

| 测试 | 输入 | 预期行为 | 实际行为 | 结果 |
|------|------|----------|----------|------|
| `test_close_divided_by_zero_volume` | volume=0 | inf→nan | 待运行 | ⚠️ |
| `test_division_by_constant_zero` | 表达式 `close / 0` | inf→nan | 待运行 | ⚠️ |
| `test_volume_ratio_with_zero_in_denominator` | volume=0, 表达式 `volume / volume` | 0/0=nan | 待运行 | ⚠️ |
| `test_nested_division_by_zero` | volume=0, 表达式 `(close / volume) * volume` | inf*0=nan | 待运行 | ⚠️ |

**测试方法**：
```python
df = _make_ohlcv(n=50, zero_volume=True)  # volume 全为 0
factor = ExpressionFactor(name="test", expression="close / volume")
result = factor._evaluate_expression(df)
# 期望: inf 被 result.replace([np.inf, -np.inf], np.nan) 转换为 nan
```

**潜在 Bug**：`ExpressionFactor._evaluate_expression` 末尾调用：
```python
result = result.replace([np.inf, -np.inf], np.nan)
```
但如果中间计算产生 Warning（如 RuntimeWarning），可能不会被捕获。

---

### Test 2: 缺失列引用 (Missing Column References)

**文件**: `tests/test_edge_case_expression_factor_20260430.py::TestExpressionMissingColumns`

| 测试 | 输入 | 预期行为 | 实际行为 | 结果 |
|------|------|----------|----------|------|
| `test_expression_references_nonexistent_column` | 表达式 `adj_close / close` | ValueError | 待运行 | ⚠️ |
| `test_expression_with_typo_in_column_name` | 表达式 `clos / open` | NameError | 待运行 | ⚠️ |
| `test_expression_case_sensitive_column_reference` | 表达式 `CLOSE / OPEN` | NameError | 待运行 | ⚠️ |
| `test_expression_with_partial_column_name` | DataFrame 列名为 `price_close` | NameError | 待运行 | ⚠️ |

**测试方法**：
```python
df = _make_ohlcv(n=30)  # 只有 'close', 'open', 'high', 'low', 'volume'
factor = ExpressionFactor(name="test", expression="adj_close / close")
with pytest.raises((ValueError, NameError)):
    factor._evaluate_expression(df)
```

**潜在 Bug**：当前错误信息可能不够清晰，抛出 `NameError: name 'adj_close' is not defined` 而不是指出 "列不存在"。

---

### Test 3: 全 NaN/inf 输出 (All-NaN/inf Outputs)

**文件**: `tests/test_edge_case_expression_factor_20260430.py::TestExpressionAllNaNOutputs`

| 测试 | 输入 | 预期行为 | 实际行为 | 结果 |
|------|------|----------|----------|------|
| `test_expression_close_minus_close_identical_prices` | 常数价格, `close / close` | 1.0 | 待运行 | ⚠️ |
| `test_expression_log_of_positive_constant` | 常数价格, `np.log(close)` | 常数 log 值 | 待运行 | ⚠️ |
| `test_expression_with_nan_propagation` | close 含有 NaN, `close * 2` | NaN 传播 | 待运行 | ⚠️ |
| `test_expression_pct_change_all_constant_produces_zero` | 常数价格, `close.pct_change()` | 0 (除第一个) | 待运行 | ⚠️ |

**测试方法**：
```python
df = _make_ohlcv(n=30, force_constant=True)  # 所有 OHLCV 相同
factor = ExpressionFactor(name="test", expression="close.pct_change().std()")
result = factor._evaluate_expression(df)
# 期望: std(0, 0, 0, ...) = 0
```

---

### Test 4: 病理 DataFrame 形状 (Pathological Shapes)

**文件**: `tests/test_edge_case_expression_factor_20260430.py::TestExpressionPathologicalShapes`

| 测试 | 输入 | 预期行为 | 结果 |
|------|------|----------|------|
| `test_single_row_dataframe` | 1 行 DataFrame | 正常求值 | ⚠️ |
| `test_empty_dataframe` | 空 DataFrame | 返回空 | ⚠️ |
| `test_single_column_dataframe` | 只有 close 列 | NameError | ⚠️ |

---

### Test 5: 表达式语法错误 (Syntax Errors)

**文件**: `tests/test_edge_case_expression_factor_20260430.py::TestExpressionSyntaxErrors`

| 测试 | 输入 | 预期行为 | 结果 |
|------|------|----------|------|
| `test_unmatched_parentheses` | `close / (open` | ValueError | ⚠️ |
| `test_invalid_operator_sequence` | `close + + open` | ValueError | ⚠️ |
| `test_empty_expression` | 空字符串 | ValueError | ⚠️ |

---

### Test 6: 数值溢出/下溢 (Numeric Overflow/Underflow)

**文件**: `tests/test_edge_case_expression_factor_20260430.py::TestExpressionNumericOverflow`

| 测试 | 输入 | 预期行为 | 结果 |
|------|------|----------|------|
| `test_expression_with_very_small_close_values` | base_price=1e-300 | 数值稳定 | ⚠️ |
| `test_expression_with_very_large_close_values` | base_price=1e300, `close * close` | inf→nan | ⚠️ |

---

## 4. 预期 Bug 列表

| # | 模块 | Bug 描述 | 严重程度 |
|---|------|----------|----------|
| 1 | ExpressionFactor | 除零场景可能产生 RuntimeWarning 而非静默处理 | Medium |
| 2 | ExpressionFactor | 缺失列引用抛出 NameError 而非更清晰的 ValueError | Low |
| 3 | ExpressionFactor | 数值溢出（1e300 * 1e300）可能未完全清理 | Medium |

---

## 5. 代码薄弱环节分析

### 5.1 缺失列引用的错误信息不清晰

`_evaluate_expression` 使用 `ast.parse` + `eval`，当引用不存在的列时：

```python
# 当前行为
NameError: name 'adj_close' is not defined

# 期望行为
ValueError: 列 'adj_close' 不存在于 DataFrame 中。可用列: close, open, high, low, volume
```

**建议修复**：在 `_build_context` 中包装 eval 调用，捕获 NameError 并重新抛出带有上下文信息的 ValueError。

### 5.2 除零 Warning 未被捕获

代码末尾有：
```python
result = result.replace([np.inf, -np.inf], np.nan)
```

但中间计算（如 `1/0`）产生的 `RuntimeWarning: divide by zero` 不会被转换为异常，可能在某些配置下成为 Warning 而不是静默处理。

### 5.3 数值溢出清理不完整

`np.inf` 被清理，但 `np.nan` 保留。如果表达式因为数值溢出产生 `nan`（如 `log(0)`），这是正确的。但如果是 `inf * 0 = nan` 或其他级联效应，可能掩盖实际问题。

---

## 6. 测试执行记录

```
运行方式: python -m pytest tests/test_edge_case_expression_factor_20260430.py -v
状态: ⚠️ VM 磁盘空间不足 (No space left on device)
      bash tool 无法执行，测试待手动运行

测试覆盖:
  - TestExpressionDivisionByZero: 4 tests
  - TestExpressionMissingColumns: 4 tests
  - TestExpressionAllNaNOutputs: 5 tests
  - TestExpressionPathologicalShapes: 3 tests
  - TestExpressionSyntaxErrors: 3 tests
  - TestExpressionNumericOverflow: 2 tests
  - test_run_summary: 1 test

总计: 22 tests
```

---

## 7. 后续建议

1. **增强错误信息**：在 `ExpressionFactor._evaluate_expression` 中捕获 `NameError` 并提供更清晰的错误信息

2. **添加 Warning 处理**：考虑使用 `np.seterr` 在计算期间抑制或捕获 Warning

3. **文档化数值限制**：明确 ExpressionFactor 对输入数值范围的限制（如避免 `close > 1e200`）

4. **扩展 MockDataSource**：实现 `get_stock_minute` 方法以便测试日内因子

---

## 8. 附录：测试文件位置

```
tests/test_edge_case_expression_factor_20260430.py  # 新创建
```

文件包含 6 个测试类，共 22 个测试用例，覆盖：
- 除零场景（4 测试）
- 缺失列引用（4 测试）
- 全 NaN/inf 输出（5 测试）
- 病理 DataFrame 形状（3 测试）
- 语法错误处理（3 测试）
- 数值溢出/下溢（2 测试）
- 汇总测试（1 测试）
