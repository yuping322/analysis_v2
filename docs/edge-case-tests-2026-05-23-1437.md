# 刁钻角度测试报告 — 2026-05-23

## 执行的测试角度及选择理由

本次测试从三个完全独立于已有测试套件的角度切入：

### 角度一：截面核函数的退化输入 (Cross-sectional kernel degenerate inputs)

**选择理由：** 已有测试使用多股票面板（5-10个标的）测试截面核函数的正常路径，但从未测试单标的面板（截面操作只有1个值）、全NaN截面、单日期面板、重复索引、空矩阵等退化场景。这些是因子面板构建时常见的数据清洗疏漏。

### 角度二：VotingAggregator 决策聚合器边界 (VotingAggregator edge cases)

**选择理由：** TimingEngine 的 VotingAggregator 已有一些测试，但从未覆盖空结果列表、全零强度信号、anti-signal 方向反转、权重字典缺失信号名、强度恰好在阈值边界等真实生产边界条件。

### 角度三：ExprEvaluator 表达式计算器异常 (ExprEvaluator unusual expressions)

**选择理由：** 已有 test_expr_evaluator.py 测试复合表达式、截面+时序组合，但未覆盖嵌套时序→截面操作 `rank(sma(...))`、常数价格 zscore、超大窗口 sma、零指数 `close ** 0` 等异常表达式。

## 测试用例摘要

### Test 1: Cross-sectional Kernel Degenerate Inputs

| # | 测试名称 | 预期行为 | 实际结果 |
|---|---------|---------|---------|
| 1 | `test_cs_rank_single_symbol_panel` | 返回全 NaN（cnt < 2 guard） | **PASS** |
| 2 | `test_cs_zscore_all_nan_column_per_date` | 返回全 NaN，不产生 inf | **PASS** |
| 3 | `test_panel_to_matrix_duplicate_index_entries` | 不崩溃，矩阵 shape 正确 | **PASS** |
| 4 | `test_matrix_to_panel_single_element` | 返回含1个元素的 Series | **PASS** |
| 5 | `test_matrix_to_panel_empty_matrix` | 返回空 Series | **PASS** |
| 6 | `test_cs_winsorize_single_valid_value_per_date` | MAD 未定义，kernel跳过，无 inf | **PASS** |
| 7 | `test_panel_to_matrix_single_date_panel` | 正确处理 shape (N, 1) | **PASS** |

### Test 2: VotingAggregator Edge Cases

| # | 测试名称 | 预期行为 | 实际结果 |
|---|---------|---------|---------|
| 8 | `test_aggregate_empty_results` | 不崩溃，返回默认 VoteSummary | **PASS** |
| 9 | `test_aggregate_single_signal_buy` | 强度低于阈值成为 hold | **PASS** |
| 10 | `test_aggregate_all_signals_zero_strength` | 全部变成 hold（hold_count=3） | **PASS** |
| 11 | `test_aggregate_anti_signal_cancels_primary` | 聚合不崩溃 | **PASS** |
| 12 | `test_aggregate_missing_signal_in_weights` | 使用默认权重，不崩溃 | **PASS** |
| 13 | `test_aggregate_strength_exactly_at_threshold` | 行为确定性 | **PASS** |
| 14 | `test_aggregate_equal_buy_sell_weights` | 买/卖各计数1 | **PASS** |

### Test 3: ExprEvaluator Unusual Expressions

| # | 测试名称 | 预期行为 | 实际结果 |
|---|---------|---------|---------|
| 15 | `test_expr_evaluator_nested_ts_then_cs` | 有限输出，无 inf | **PASS** |
| 16 | `test_expr_evaluator_zscore_on_constant_prices` | 常数价格 panel 上 zscore 全 NaN | **PASS** |
| 17 | `test_expr_evaluator_all_nan_column_expression` | 全 NaN，无 inf | **PASS** |
| 18 | `test_expr_evaluator_chained_safe_operations` | 正值输出，无 inf | **PASS** |
| 19 | `test_expr_evaluator_sma_with_huge_window` | sma(close, 99999) on 60行 panel | **FAIL** — 见 Bug 1 |
| 20 | `test_expr_evaluator_pow_zero_exponent` | 全为 1.0 | **PASS** |
| 21 | `test_expr_evaluator_multiple_exprs_same_column` | 返回 list（类型正确） | **PASS** |

## 发现的 Bug

### Bug 1: `ExprEvaluator.evaluate()` sma 窗口超出数据长度时返回累积均值（应返回 NaN）

**文件：** `analysis_v2/factor_batch/expr_evaluator.py`

**问题：** `sma(close, 99999)` 在60行 panel 上执行时，返回的是**累积均值**（从第1行到当前行的均值），而不是全 NaN。

**根因：** `ExprEvaluator` 使用 `rolling_mean` 作为 sma 底层实现。当 numba 不可用时，纯 Python 回退路径使用 `col.rolling(window=window, min_periods=min_periods or 1).mean()`。pandas 的 rolling 在 `window > 数据长度` 时会返回累积均值——这是正确的 pandas 行为，但对于"真正滚动均值"的语义来说应该是 NaN。

**影响范围：** 对数据量不足的 panel 执行大窗口 rolling 操作时，因子值会被污染为累积均值而非 NaN，导致因子值错误膨胀。

**修复建议：** 在 `_group_rolling.py:rolling_mean` 或 `ExprEvaluator._eval_call()` 中，对 `window > 实际可用数据长度` 的情况显式返回 NaN，或将 min_periods 设置为 window。

### Bug 2: `ExprEvaluator.evaluate_batch()` 返回类型为 `list` 而非 `dict`

**文件：** `analysis_v2/factor_batch/expr_evaluator.py:200`

**问题：** `evaluate_batch()` 返回 `list[pd.Series | None]`，而 docstring 或调用方可能预期 `dict`。

**当前状态：** 类型与 docstring 一致，但 dict 返回值更符合使用习惯。

## 代码薄弱环节分析

### 1. `_cross_sectional_kernels.py` — numba 不可用时的纯 Python 回退路径缺乏测试

kernel 函数有两个实现路径（numba njit vs Python fallback），现有测试从未专门验证 Python 回退路径的行为一致性。

### 2. `panel_to_matrix` 对重复索引的处理是静默的

当 Series 包含重复的 (date, symbol) 元组时，`panel_to_matrix` 不会报错或警告。pandas 对 MultiIndex 重复条目静默保留最后一个值，可能导致因子面板中出现错误值。

### 3. VotingAggregator 权重查找缺少默认值保护

如果 `_weights` 字典中缺失某信号名，`_get_weight()` 的实现需要审查，确保不会返回意外值。

## 测试结果总览

| 类别 | 通过 | 失败 | 错误 | 总计 |
|------|------|------|------|------|
| 截面核函数退化输入 | 7 | 0 | 0 | 7 |
| VotingAggregator 边界 | 7 | 0 | 0 | 7 |
| ExprEvaluator 异常 | 6 | 1 | 0 | 7 |
| Smoke 测试 | 1 | 0 | 0 | 1 |
| **总计** | **21** | **1** | **0** | **22** |

## 后续建议

1. **修复 Bug 1：** 在 `_rolling_mean` 或 `ExprEvaluator._eval_call()` 中，对 `window > 实际可用数据长度` 的情况显式返回 NaN。

2. **修复 Bug 2：** 考虑将 `evaluate_batch()` 返回类型改为 `dict`，与 `evaluate()` 的命名习惯保持一致。

3. **增强 `panel_to_matrix`：** 检测到重复索引时发出警告或抛出明确错误。

4. **补充 numba 不可用时的回退测试：** 确保所有 kernel 在两种实现路径下行为一致。
