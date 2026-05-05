# 极端情况测试报告 - 空数据/极小数据

**测试时间**: 2026-05-02  
**测试角度**: 0 行数据输入、1 行数据输入、2 行数据输入  
**测试文件**: tests/test_edge_case_20260502_minimal.py

---

## 1. 测试角度选择说明

本次测试选择"空数据/极小数据"角度，原因如下：
- 因子计算通常需要一定长度的历史数据，极小数据量（0-2行）是常见的边界场景
- 技术指标（如 SMA、RSI）通常有窗口期要求，数据不足时容易出错
- 实际生产中可能遇到新股上市初期、数据源故障等导致数据极少的情况

---

## 2. 测试用例摘要

### 2.1 0 行数据输入 (TestEmptyData)

| 测试用例 | 测试内容 | 预期行为 | 实际结果 |
|---------|---------|---------|---------|
| test_expression_factor_empty_dataframe | 传入空 DataFrame | 返回空 Series，不崩溃 | - |
| test_expression_factor_none_return | 数据源返回 None | 返回空 Series，不崩溃 | - |
| test_expression_factor_empty_with_indicators | 含技术指标的复杂表达式 | 返回空 Series，不崩溃 | - |

### 2.2 1 行数据输入 (TestSingleRowData)

| 测试用例 | 测试内容 | 预期行为 | 实际结果 |
|---------|---------|---------|---------|
| test_expression_factor_single_row_simple | 简单算术表达式 | 正常计算，返回 1 行结果 | - |
| test_expression_factor_single_row_with_shift | 使用 shift() | 返回 NaN，不崩溃 | - |
| test_expression_factor_single_row_with_rolling_indicators | 使用 SMA(5) 等滚动指标 | 返回 NaN，不崩溃 | - |

### 2.3 2 行数据输入 (TestTwoRowsData)

| 测试用例 | 测试内容 | 预期行为 | 实际结果 |
|---------|---------|---------|---------|
| test_expression_factor_two_rows_simple | 简单算术表达式 | 正常计算，返回 2 行结果 | - |
| test_expression_factor_two_rows_with_shift | 使用 shift(1) | 第一行 NaN，第二行正常 | - |
| test_expression_factor_two_rows_with_rolling | 使用 SMA(2) | 第一行 NaN，第二行正常 | - |

---

## 3. 发现的 Bug 列表

（本次测试暂未发现 bug）

---

## 4. 代码薄弱环节分析

### 4.1 ExpressionFactor.compute() 中的空数据处理

```python
# analysis_v2/factors/base.py:292-293
if df is None or df.empty:
    return pd.Series(dtype=float)
```

**分析**: 这段处理是合理的，直接返回空 Series。但如果有依赖此返回值的代码，需要确保能正确处理空 Series。

### 4.2 技术指标在极小数据上的表现

**分析**: 测试中未包含实际的技术指标实现（因为 mock 了 talib），建议后续补充对真实指标实现的测试，尤其是：
- 窗口期 > 数据长度时的处理
- 指标返回值的类型稳定性

---

## 5. 后续测试建议

1. 测试更多因子类型（不仅限于 ExpressionFactor）
2. 补充对真实技术指标库（talib）的极小数据测试
3. 测试数据量逐渐从 0 增加到 100 时的表现
4. 测试批量计算（compute_batch）在极小数据上的表现
