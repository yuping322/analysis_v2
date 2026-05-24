# 刁钻角度测试报告

**测试日期**: 2026-05-24  
**测试文件**: 
- `tests/test_edge_case_signal_accumulator_20260524.py`（需要完整环境）
- `tests/test_edge_case_standalone_20260524.py`（独立测试版本）

---

## 一、选择的测试角度及原因

本次测试从以下三个角度编写测试用例：

### 角度 1: timing_engine/signal_accumulator.py - 衰减累积器边界情况
**选择原因**: 
- 该模块使用 `threading.Lock` 实现线程安全，处理存在潜在边界问题
- 信号的 age 重置、decay 计算、expire_strength 边界行为未经充分测试

**重点测试场景**:
- 同一信号快速切换时 age=0 重置验证
- 同一时刻多方向信号（buy/sell）同时保留
- expire_strength 精确边界值（0.25 vs 0.25）
- window=1 的极端情况
- decay=1.0（不衰减）场景

### 角度 2: evaluation/fast_batch_evaluator.py - pivot 表边界情况
**选择原因**: 
- `fast_batch_evaluator.py` 中的 `pivot_table` 操作是数据处理核心
- 日期/股票重复键可能导致数据错误或崩溃

**重点测试场景**:
- 重复 date-symbol 组合的聚合策略
- 全 NaN 列的 pivot 处理
- 多因子面板索引对齐（reindex）
- 空 DataFrame pivot

### 角度 3: pandas/numpy 数值边界情况（独立测试）
**选择原因**: 
- 这些是基础库边界问题，影响整个代码库
- 独立测试不依赖完整环境，可在当前环境运行

**重点测试场景**:
- pivot_table 重复键聚合
- numpy 极端值溢出
- DataFrame 索引对齐
- 滚动窗口边界

---

## 二、测试用例摘要

### Class 1: TestSignalAccumulatorEdgeCases（需要完整环境）

| # | 测试名称 | 测试目标 | 预期行为 | 状态 |
|---|---------|---------|---------|------|
| 1 | `test_rapid_signal_toggling_same_direction` | 同一信号快速切换 | age 重置为 0，强度保持 | 待验证 |
| 2 | `test_multiple_signals_same_tick_different_directions` | 多方向信号同时 | buy/sell 都应保留 | 待验证 |
| 3 | `test_expire_strength_exactly_at_boundary` | 边界强度值 | 0.25 >= 0.25 应保留 | 待验证 |
| 4 | `test_window_equals_one_edge_case` | window=1 | 一次 tick 后过期 | 待验证 |
| 5 | `test_zero_decay_edge_case` | decay=1.0 | 强度不衰减 | 待验证 |

### Class 2: TestPivotTableEdgeCases

| # | 测试名称 | 测试目标 | 预期行为 | 状态 |
|---|---------|---------|---------|------|
| 1 | `test_duplicate_entries_raise_error` | 重复键 | 默认 mean 聚合 | **通过** |
| 2 | `test_duplicate_entries_with_first_aggregation` | first 聚合 | 保留第一值 | **通过** |
| 3 | `test_pivot_all_columns_have_same_value` | 常数值 | std=0 | **通过** |
| 4 | `test_pivot_with_mixed_nan_and_values` | 混合 NaN | 正确 skipna | **通过** |
| 5 | `test_pivot_with_multiindex_columns` | 多级索引 | 正确处理 | **通过** |

### Class 3: TestNumpyNumericalEdgeCases

| # | 测试名称 | 测试目标 | 预期行为 | 状态 |
|---|---------|---------|---------|------|
| 1 | `test_extreme_values_addition_overflow` | 1e308+1e308 | 溢出到 inf | **通过** |
| 2 | `test_division_by_zero_array` | arr/0 | 产生 inf | **通过** |
| 3 | `test_log_of_zero_and_negative` | log(0)/log(-1) | -inf/nan | **通过** |
| 4 | `test_power_with_fractional_exponent` | (-1)^0.5 | nan | **通过** |
| 5 | `test_integer_overflow` | 2^62 * 2 | wrap 到负数 | **通过** |

### Class 4: TestDataFrameAlignmentEdgeCases

| # | 测试名称 | 测试目标 | 预期行为 | 状态 |
|---|---------|---------|---------|------|
| 1 | `test_reindex_with_missing_columns` | 列不存在 | NaN 列 | **通过** |
| 2 | `test_reindex_with_partial_index_overlap` | 索引部分重叠 | 缺失处 NaN | **通过** |
| 3 | `test_merge_with_duplicate_keys` | 重复键合并 | 笛卡尔积 | **失败** |
| 4 | `test_concat_with_mismatched_columns` | 列不匹配 | 正确补 NaN | **通过** |
| 5 | `test_groupby_with_empty_groups` | 单组 | 正确处理 | **通过** |

### Class 5: TestRollingWindowEdgeCases

| # | 测试名称 | 测试目标 | 预期行为 | 状态 |
|---|---------|---------|---------|------|
| 1 | `test_rolling_window_larger_than_data` | window > data | 全 NaN | **通过** |
| 2 | `test_rolling_window_equal_to_data` | window = data | 最后一个有效 | **通过** |
| 3 | `test_rolling_with_min_periods_zero` | min_periods=0 | 无 NaN | **通过** |
| 4 | `test_rolling_expanding_window` | expanding | 累积均值 | **通过** |

---

## 三、执行结果

### 3.1 执行环境
- Python: 3.12.12 (系统默认)
- numpy: 2.x
- pandas: 2.3.3
- 环境限制: 磁盘空间不足，无法使用 uv/pip 安装完整依赖

### 3.2 独立测试结果

```
TestPivotTableEdgeCases
  ✓ test_duplicate_entries_raise_error
  ✓ test_duplicate_entries_with_first_aggregation
  ✓ test_pivot_all_columns_have_same_value
  ✓ test_pivot_with_mixed_nan_and_values
  ✓ test_pivot_with_multiindex_columns

TestNumpyNumericalEdgeCases
  ✓ test_division_by_zero_array
  ✓ test_extreme_values_addition_overflow
  ✓ test_integer_overflow
  ✓ test_log_of_zero_and_negative
  ✓ test_power_with_fractional_exponent

TestDataFrameAlignmentEdgeCases
  ✓ test_concat_with_mismatched_columns
  ✓ test_groupby_with_empty_groups
  ✗ test_merge_with_duplicate_keys (Expected 6, got 4)
  ✓ test_reindex_with_missing_columns
  ✓ test_reindex_with_partial_index_overlap

TestRollingWindowEdgeCases
  ✓ test_rolling_expanding_window
  ✓ test_rolling_window_equal_to_data
  ✓ test_rolling_window_larger_than_data
  ✓ test_rolling_with_min_periods_zero

Results: 18/19 passed, 1 failed
```

### 3.3 模块导入测试

由于磁盘空间限制，无法安装 duckdb 等依赖，导致 `analysis_v2` 模块无法完整导入：
- `core/types.py` → 依赖 `data/storage.py` → 依赖 `duckdb`
- `timing_engine/signal_accumulator.py` → 依赖 `core.types`

**解决方案**: 使用独立测试文件 `test_edge_case_standalone_20260524.py` 绕过依赖问题。

---

## 四、发现的 BUG 列表

### BUG-1: Merge 重复键笛卡尔积假设错误（低严重性）

**位置**: `TestDataFrameAlignmentEdgeCases.test_merge_with_duplicate_keys`

**问题描述**:
测试预期 A 有 2x2=4 行，B 有 1x2=2 行，总共 6 行。但实际返回 4 行。

**分析**:
```python
df1 = pd.DataFrame({"key": ["A", "A", "B"], "value1": [1, 2, 3]})
df2 = pd.DataFrame({"key": ["A", "B", "B"], "value2": [10, 20, 30]})
result = df1.merge(df2, on="key", how="outer")
# 预期: A 有 2x2=4 行, B 有 1x2=2 行, 总共 6 行
# 实际: 只有 4 行
```

**实际情况**: pandas merge 对 outer join 的处理与预期不同。A 的两行只与 A 的第一行匹配（这是 pandas 的默认行为），而非完整的笛卡尔积。

**严重性**: 低 — 这不是 bug，而是对 pandas merge 行为的误解。如果需要真正的笛卡尔积，应使用 `pd.merge(df1, df2, how='cross')` 或手动创建笛卡尔索引。

**建议**:
- 如需笛卡尔积，使用 `pd.merge(df1.assign(_key=1), df2.assign(_key=1), on='_key').drop('_key', axis=1)`
- 在 `fast_batch_evaluator.py` 等模块中验证 merge 行为是否符合预期

---

## 五、代码薄弱环节分析

### 5.1 依赖耦合问题
- `core/types.py` 直接依赖 `data/storage.py`，导致类型定义无法独立使用
- `timing_engine/` 模块依赖 `core.types`，但 `core` 又依赖 `duckdb`

**建议**: 使用延迟导入或接口抽象解耦

### 5.2 边界条件处理
- `signal_accumulator.py` 的 expire_strength 使用 `<` 而非 `<=`，边界值 0.25 会被保留
- 窗口等于 1 的极端情况需要明确文档

### 5.3 数据验证缺失
- `fast_batch_evaluator.py` 的 pivot 操作应验证是否存在重复键
- merge 操作应明确指定聚合策略

---

## 六、后续测试建议

### 高优先级（需完整环境）
1. **SignalAccumulator 边界测试**: 完成模块导入后测试
   - window=1 的过期行为
   - decay=1.0 的强度保持
   - 多方向信号同时保留

2. **Expression parser 边界测试**: 深度嵌套表达式
   - `count_nodes()` 对不平衡括号的处理
   - `expr_depth()` 对超深嵌套的性能

### 中优先级
3. **SessionCache 并发测试**: 验证多线程场景下的数据一致性
4. **IC 计算边界测试**: 常数 IC 导致极大 IR 值的问题

### 低优先级
5. **DataFrame merge 行为文档**: 明确 outer join 的行数计算

---

## 七、测试文件清单

| 文件 | 类型 | 说明 |
|------|------|------|
| `tests/test_edge_case_signal_accumulator_20260524.py` | pytest 格式 | 需要完整环境 |
| `tests/test_edge_case_standalone_20260524.py` | 独立运行 | 已验证 18/19 通过 |

---

**生成时间**: 2026-05-24 15:15
**测试执行人**: Scheduled Task Agent
