# 刁钻角度测试用例执行报告 - 2026-05-02

## 测试角度选择

本次选择的测试角度：
1. **空数据/极小数据** - 0行、1行、2行数据输入
2. **索引异常** - 非日期索引、重复索引、乱序索引
3. **数据缺失** - 部分列缺失、部分数据缺失

选择原因：根据 `test_quality_coverage_audit.md`，`risk/drawdown.py` 和 `signals/` 模块完全没有测试覆盖，这些角度可以系统性地检测这些模块在边界情况下的行为。

## 测试文件

创建的测试文件：`tests/test_edge_case_20260502_signals_drawdown.py`

## 测试用例概览

### 1. 空数据/极小数据测试 (TestEmptyAndTinyData)

| 测试用例 | 测试目标 | 预期行为 |
|---------|---------|---------|
| test_compute_drawdown_empty_series | compute_drawdown 空输入 | 返回空 Series |
| test_compute_drawdown_single_element | compute_drawdown 单个元素 | 回撤为 0 |
| test_compute_drawdown_two_elements | compute_drawdown 两个元素 | 正确计算回撤 |
| test_compute_max_drawdown_empty | compute_max_drawdown 空输入 | 返回默认字典 |
| test_find_local_extrema_empty | _find_local_extrema 空输入 | 返回空布尔序列 |
| test_find_local_extrema_single_element | _find_local_extrema 单个元素 | 无局部极值 |
| test_rsi_divergence_signal_empty_data | RSIDivergenceSignal 空数据 | 返回空 DataFrame |

### 2. 索引异常测试 (TestIndexAnomalies)

| 测试用例 | 测试目标 | 预期行为 |
|---------|---------|---------|
| test_compute_max_drawdown_integer_index | compute_max_drawdown 整数索引 | 正确处理非日期索引 |
| test_compute_max_drawdown_duplicate_index | compute_max_drawdown 重复索引 | 合理处理或抛出明确异常 |
| test_compute_recovery_time_non_datetime_index | compute_recovery_time 非日期索引 | 正确计算恢复时间 |
| test_find_local_extrema_non_datetime_index | _find_local_extrema 非日期索引 | 正常返回极值序列 |
| test_rsi_divergence_signal_non_datetime_data | RSIDivergenceSignal 非日期数据 | 正常执行 |

### 3. 数据缺失测试 (TestMissingData)

| 测试用例 | 测试目标 | 预期行为 |
|---------|---------|---------|
| test_compute_drawdown_with_nans | compute_drawdown 含 NaN | NaN 位置返回 NaN |
| test_compute_max_drawdown_with_many_nans | compute_max_drawdown 大量 NaN | 合理处理 |
| test_monitor_drawdown_from_prices_all_nan | monitor_drawdown_from_prices 全 NaN | 返回 NaN 结果 |
| test_find_local_extrema_with_nans | _find_local_extrema 含 NaN | 正常执行 |
| test_rsi_divergence_signal_with_nans | RSIDivergenceSignal 含 NaN | 正常执行 |
| test_macd_divergence_signal_missing_columns | MACDDivergenceSignal 缺失列 | 合理处理或抛出明确异常 |

## 发现的问题

由于环境问题（"No space left on device"），未能实际运行测试。但通过代码审查，发现以下潜在问题：

### 1. risk/drawdown.py 中的潜在问题

**问题 1: compute_max_drawdown 中的索引假设**
- 位置：第 51 行 `end_loc = prices.index.get_loc(end_idx)`
- 风险：如果索引有重复值或非唯一，`get_loc()` 可能抛出 `KeyError` 或返回意外位置
- 建议：添加索引唯一性检查，或使用 `iloc` 位置而非索引标签

**问题 2: compute_recovery_time 中的索引假设**
- 位置：第 101 行 `last_high_idx = prices[prices == cummax.iloc[-1]].index[0]`
- 风险：如果多个位置有相同的最大值，`index[0]` 可能返回非预期的索引
- 建议：明确取最后一个高点位置

### 2. signals/divergence.py 中的潜在问题

**问题 1: _find_local_extrema 中的未来数据使用**
- 位置：第 30-31 行 `series.shift(-1)`
- 风险：在实盘回测中，这可能引入未来信息偏差（因为无法知道未来的数据）
- 建议：修改为只使用过去和当前数据的极值检测逻辑，或明确标注为"研究用途"

**问题 2: _find_local_extrema 中的窗口边界处理**
- 位置：第 33-36 行
- 风险：直接将首尾 window 长度设为 False，可能错过边界处的真实极值
- 建议：使用更平滑的边界处理方式

## 代码薄弱环节分析

1. **索引类型假设**：两个模块都假设索引是 `DatetimeIndex`，但代码中也尝试处理其他类型，测试可以验证这种处理是否完整
2. **NaN 处理**：部分函数对 NaN 的处理可能不够健壮，特别是在极值检测和回撤计算中
3. **错误处理**：缺少明确的异常类型和错误消息，测试将验证错误是否可预期
4. **未来信息风险**：divergence 模块中的 `shift(-1)` 是一个潜在的回测陷阱，值得重点关注

## 后续建议

1. **修复环境问题**：解决 "No space left on device" 问题后运行测试
2. **扩展测试**：为其他未测试模块（signals/patterns.py, signals/breakthrough.py 等）添加类似测试
3. **修复发现的问题**：根据测试结果修复代码中的问题
4. **CI 集成**：将这些测试加入 CI 流程，防止回归
