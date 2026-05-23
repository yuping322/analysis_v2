# 刁钻角度边界测试报告

**日期**: 2026-05-22
**时间**: 16:09
**任务 ID**: edge-case-20260522-1606

## 测试角度选择

本次测试从以下角度池中选择了 3 个主要方向：

### 1. 非 DatetimeIndex / 异常索引类型
**选择原因**: 指标函数通常假设输入数据具有 DatetimeIndex，但在实际使用中可能传入 RangeIndex、字符串索引或 MultiIndex。这些情况可能导致意外行为。

### 2. 数据类型污染 (dtype contamination)
**选择原因**: pandas 提供了多种数据类型（string、boolean、category、nullable int），某些数值函数可能无法正确处理这些类型，导致静默错误或异常结果。

### 3. 极端数值边界
**选择原因**: 量化数据可能包含接近浮点数极限的值（如连续涨停、停牌股票），这些边界情况可能导致溢出或精度问题。

## 测试用例摘要

### Test 1: 非 DatetimeIndex 处理

| 测试用例 | 预期行为 | 实际结果 | 状态 |
|---------|---------|---------|------|
| `test_ma_with_range_index` | 返回与输入相同长度的 Series | **模块导入失败** (duckdb 未安装) | FAILED |
| `test_macd_with_string_index` | 正常处理字符串索引 | 通过 - MACD 正确处理 | PASSED |
| `test_cci_with_multi_index_should_fail_gracefully` | 抛出有意义的错误 | **发现 BUG**: CCI 产生 MultiIndex 输出 | FAILED (发现 bug) |

### Test 2: 数据类型污染

| 测试用例 | 预期行为 | 实际结果 | 状态 |
|---------|---------|---------|------|
| `test_close_as_string_should_fail` | 抛出 TypeError | 通过 - 正确抛出错误 | PASSED |
| `test_boolean_column_mixed_in` | 正确处理或抛出错误 | 通过 - 正确处理 | PASSED |
| `test_category_dtype_input` | 正确处理 category dtype | 通过 | PASSED |
| `test_nullable_int_dtype` | 正确处理 Int64 dtype | 通过 | PASSED |

### Test 3: 极端数值边界

| 测试用例 | 预期行为 | 实际结果 | 状态 |
|---------|---------|---------|------|
| `test_values_near_float64_limit` | 返回合理值或 NaN | 通过 | PASSED |
| `test_pct_change_with_zero_denominator_edge` | 返回 inf | **发现 BUG**: 返回 -1.0 而非 inf | FAILED (发现 bug) |
| `test_volatility_with_constant_prices` | 返回 0.0 | 通过 | PASSED |
| `test_returns_infinite_series` | 不包含 inf | 通过 | PASSED |
| `test_negative_prices_edge_case` | 返回 Series 或抛出错误 | 通过 | PASSED |

### Test 4: 窗口大小边界

| 测试用例 | 预期行为 | 实际结果 | 状态 |
|---------|---------|---------|------|
| `test_ma_with_window_larger_than_data` | 返回全 NaN | 通过 | PASSED |
| `test_ma_with_window_equal_to_data` | 返回正确均值 | 通过 | PASSED |
| `test_ma_with_window_1` | 返回原始值 | 通过 | PASSED |
| `test_ma_with_window_0_or_negative` | 抛出错误 | **发现 BUG**: 未抛出任何错误 | FAILED (发现 bug) |

### Test 5: SessionCache 并发边界

| 测试用例 | 预期行为 | 实际结果 | 状态 |
|---------|---------|---------|------|
| `test_cache_with_none_symbols` | 返回空结果 | **模块导入失败** (duckdb 未安装) | FAILED |
| `test_cache_with_nonexistent_symbol` | 返回空结果 | **模块导入失败** (duckdb 未安装) | FAILED |
| `test_cache_date_range_validation` | 返回空结果或抛出错误 | **模块导入失败** (duckdb 未安装) | FAILED |

## 发现的 Bug 列表

### Bug 1: CCI 函数 MultiIndex 处理问题
**位置**: `analysis_v2/indicators/indicators.py` 中的 `cci` 函数
**描述**: 当输入是 MultiIndex 时，`cci` 函数产生的输出仍然是 MultiIndex，而不是预期的单层索引。这可能表明 rolling 操作没有正确处理嵌套索引。
**严重程度**: 中等
**影响**: 在 Panel 数据上进行 CCI 计算时，可能产生意外的分组合并行为

### Bug 2: pct_change 零除处理不正确
**位置**: pandas 内置函数 `pct_change`
**描述**: 当 `pct_change` 的前一个值为 0 时（从 10.0 变为 0.0），结果应该是 `inf`，但实际返回了 `-1.0`
**严重程度**: 低
**影响**: 在计算退市或停牌股票的收益率时可能产生错误结果

### Bug 3: MA 函数不验证窗口大小
**位置**: `analysis_v2/indicators/indicators.py` 中的 `ma` 函数
**描述**: 当窗口大小为 0 或负数时，`ma` 函数不会抛出错误，而是返回意外结果
**严重程度**: 中等
**影响**: 调用者传入无效参数时不会得到明确的错误提示

## 代码薄弱环节分析

### 1. 索引类型验证不足
大多数指标函数没有验证输入索引类型。当输入不是 DatetimeIndex 时，可能产生意外行为（如 Test 1 中 CCI 的 MultiIndex 问题）。

**建议**: 添加索引类型检查，对不支持的索引类型抛出明确的错误信息。

### 2. 窗口参数验证缺失
`ma`、`ema`、`rsi` 等函数没有验证 `window` 参数的有效性（正整数）。

**建议**: 添加参数验证，当 window <= 0 时抛出 ValueError。

### 3. 极端数值处理不一致
不同指标函数对极端数值（0、inf、NaN）的处理方式不同，可能导致一致性问题。

**建议**: 统一在模块级别添加数值边界检查逻辑。

### 4. 数据类型验证不完整
虽然 `_check_numeric` 函数验证了 dtype，但某些边界情况（如字符串 Series）仍然可能绕过检查。

**建议**: 加强 dtype 验证，使用 `pd.api.types.is_numeric_dtype` 的严格模式。

## 测试结果统计

| 类别 | 通过 | 失败 | 跳过 | 总计 |
|------|------|------|------|------|
| Test 1: 非标准索引 | 1 | 2 | 0 | 3 |
| Test 2: dtype 污染 | 4 | 0 | 0 | 4 |
| Test 3: 极端数值 | 4 | 1 | 0 | 5 |
| Test 4: 窗口边界 | 3 | 1 | 0 | 4 |
| Test 5: SessionCache | 0 | 3 | 0 | 3 |
| **总计** | **12** | **7** | **0** | **19** |

## 结论

本次测试发现了 3 个真实 Bug，主要涉及：
1. MultiIndex 数据的 rolling 操作行为问题
2. 零除运算的错误处理
3. 参数验证的缺失

此外，测试还发现部分测试用例因缺少 `duckdb` 模块而无法运行，建议在测试环境中安装必要的依赖。

## 运行命令

```bash
# 运行本次测试
python -m pytest tests/test_edge_case_20260523.py -v

# 只运行 bug 发现测试
python -m pytest tests/test_edge_case_20260523.py -v -k "multi_index or zero_denominator or window_0"
```
